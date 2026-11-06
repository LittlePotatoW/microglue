# -*- coding: utf-8 -*-


from typing import Any, Callable, cast
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from microglue import config
from microglue.train import layer_tracker


def _matcher(model: torch.nn.Module) -> torch.nn.Module:
    """Return the trainable matcher from the combined model."""
    return getattr(model, "matcher", model)


def _matcher_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return the matcher state dictionary."""
    return _matcher(model).state_dict()


def _load_matcher_state_dict(model: torch.nn.Module,
                             state: dict[str, torch.Tensor]) -> None:
    """Load matcher weights from current or legacy checkpoint formats."""
    if any(key.startswith("matcher.") for key in state):
        state = {key[len("matcher."):]: value for key, value in state.items()
                 if key.startswith("matcher.")}
    _matcher(model).load_state_dict(state)


def _named_loaders(loaders: DataLoader | dict[str, DataLoader] | None
                   ) -> dict[str, DataLoader]:
    """Normalize a loader or loader mapping for RNG serialization."""
    if loaders is None:
        return {}
    if isinstance(loaders, DataLoader):
        return {"train": loaders}
    return loaders


def _capture_rng_state(
    loaders: DataLoader | dict[str, DataLoader] | None = None,
) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch, and loader random states."""
    np_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": (np_state[0], torch.from_numpy(np_state[1].copy()),
                  np_state[2], np_state[3], np_state[4]),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() else [],
        "loaders": {},
    }
    for name, loader in _named_loaders(loaders).items():
        loader_state: dict[str, torch.Tensor] = {}
        generator = getattr(loader, "generator", None)
        if generator is not None:
            loader_state["loader_generator"] = generator.get_state()
        sampler_generator = getattr(getattr(loader, "sampler", None),
                                    "generator", None)
        if sampler_generator is not None:
            loader_state["sampler_generator"] = sampler_generator.get_state()
        state["loaders"][name] = loader_state
    return state


def _restore_rng_state(state: dict[str, Any] | None,
                       loaders: DataLoader | dict[str, DataLoader] | None = None,
                       legacy_torch_state: torch.Tensor | None = None) -> None:
    """Restore captured random states and support legacy CPU-only checkpoints."""
    if not state:
        if legacy_torch_state is not None:
            torch.set_rng_state(legacy_torch_state.cpu())
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np_state = state["numpy"]
        np.random.set_state((np_state[0], np_state[1].cpu().numpy(),
                             np_state[2], np_state[3], np_state[4]))
    cpu_state = state.get("torch_cpu", legacy_torch_state)
    if cpu_state is not None:
        torch.set_rng_state(cpu_state.cpu())
    cuda_states = state.get("torch_cuda") or []
    if torch.cuda.is_available() and cuda_states:
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([rng.cpu() for rng in cuda_states])
        else:
            print("[resume] CUDA device count changed; CUDA RNG state was not restored")
    if loaders is not None:
        # Accept the early single-loader key for checkpoints made during migration.
        saved_loaders = state.get("loaders")
        if saved_loaders is None:
            saved_loaders = {"train": state.get("loader", {})}
        for name, loader in _named_loaders(loaders).items():
            loader_state = saved_loaders.get(name, {})
            generator = getattr(loader, "generator", None)
            if generator is not None and "loader_generator" in loader_state:
                generator.set_state(loader_state["loader_generator"].cpu())
            sampler_generator = getattr(getattr(loader, "sampler", None),
                                        "generator", None)
            if sampler_generator is not None and "sampler_generator" in loader_state:
                sampler_generator.set_state(loader_state["sampler_generator"].cpu())


def _to_device(batch: Any, device: str) -> Any:
    """Move nested batch values to the requested device."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: _to_device(v, device) for k, v in batch.items()}
    return batch


def _forward_loss(model: torch.nn.Module, batch: dict) -> torch.Tensor:
    """Run the model and return its loss tensor."""
    pred = model(batch)
    losses, _ = model.loss(pred, batch)
    return losses["total"].mean()


def _lr_for_epoch(epoch: int, base_lr: float,
                  start_epoch: int | None = None, period: int | None = None,
                  factor: float | None = None) -> float:
    """Calculate the learning rate for an epoch."""
    if start_epoch is None:
        start_epoch = config.LR_DECAY_START_EPOCH
    if period is None:
        period = config.LR_DECAY_PERIOD
    if factor is None:
        factor = config.LR_DECAY_FACTOR
    if epoch <= start_epoch or period <= 0:
        return float(base_lr)
    steps = (epoch - start_epoch - 1) // period + 1
    return float(base_lr) / (factor ** steps)


def _build_optimizer(model: torch.nn.Module, lr: float) -> torch.optim.Optimizer:
    """Create an optimizer for trainable matcher parameters."""
    params = [p for p in _matcher(model).parameters() if p.requires_grad]
    if not params:
        raise ValueError("No LightGlue parameters are trainable; check unfreeze_patterns")
    return torch.optim.AdamW(
        params,
        lr=float(lr), weight_decay=config.WEIGHT_DECAY,
    )


def _resume_or_init(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    scaler: torch.amp.GradScaler, device: str, epochs: int,
                    resume: bool,
                    loaders: dict[str, DataLoader] | None = None
                    ) -> tuple[int, int, list[dict], list[dict], float, int, Any]:
    """Load a resume checkpoint or initialize training state."""
    rpath = resume_path()
    start_epoch, step = 1, 0
    epoch_records: list[dict] = []
    step_records: list[dict] = []
    best_prec, best_epoch = -1.0, 0
    tracker = None
    if resume and rpath.exists():
        ckpt = torch.load(rpath, map_location=device)
        _load_matcher_state_dict(model, ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        step = int(ckpt["step"])
        epoch_records = list(ckpt["epoch_records"])
        step_records = list(ckpt["step_records"])
        best_prec = float(ckpt.get("best_prec", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        tracker = layer_tracker.LayerChangeTracker(_matcher(model)) \
            if config.TRACK_LAYER_CHANGES else None
        if tracker is not None:
            data = ckpt.get("layer_tracker")
            if data:
                tracker.load_state(data)
            else:
                tracker.snapshot(_matcher(model))
        _restore_rng_state(ckpt.get("rng_state"), loaders,
                           legacy_torch_state=ckpt.get("torch_rng"))
        print(f"[resume] Continuing from epoch {start_epoch} ({len(epoch_records)} epochs recorded, step {step})")
        if start_epoch > epochs:
            print("[resume] Checkpoint is already at the final epoch; nothing to resume")
    else:
        if config.TRACK_LAYER_CHANGES:
            tracker = layer_tracker.LayerChangeTracker(_matcher(model))
            tracker.snapshot(_matcher(model))
        print("[train] Starting a new run")
    return (start_epoch, step, epoch_records, step_records,
            best_prec, best_epoch, tracker)


def _apply_lr(optimizer: torch.optim.Optimizer, epoch: int,
              current_lr: float | None, base_lr: float,
              lr_decay_start_epoch: int | None = None,
              lr_decay_period: int | None = None,
              lr_decay_factor: float | None = None) -> float:
    """Set the optimizer learning rate for the current epoch."""
    epoch_lr = _lr_for_epoch(epoch, base_lr, lr_decay_start_epoch,
                             lr_decay_period, lr_decay_factor)
    if current_lr is None or epoch_lr != current_lr:
        for g in optimizer.param_groups:
            g["lr"] = epoch_lr
        print(f"[lr] epoch {epoch} -> lr {epoch_lr:.3g}")
        return float(epoch_lr)
    return current_lr


def _eval_and_best(model: torch.nn.Module, val_loader: DataLoader | None,
                   device: str, epoch: int, best_prec: float,
                   best_epoch: int) -> tuple[str, float | None, float | None, float, int]:
    """Evaluate validation data and update the best checkpoint."""
    if val_loader is None:
        return "", None, None, best_prec, best_epoch
    vloss, vprec = evaluate(model, val_loader, device, config.USE_AMP)
    if vprec > best_prec:
        best_prec, best_epoch = vprec, epoch
        save_best(model)
    return f" | val_loss {vloss:.4f} val_prec {vprec:.4f}", vloss, vprec, best_prec, best_epoch


def _save_epoch_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                           scaler: torch.amp.GradScaler, epoch: int, step: int, epoch_records: list[dict],
                           step_records: list[dict], best_prec: float,
                           best_epoch: int, tracker: Any | None = None,
                           loaders: dict[str, DataLoader] | None = None,
                           save_epochs: tuple[int, ...] = ()) -> None:
    """Save matcher weights and optimizer state for an epoch."""
    if epoch % config.SAVE_EVERY == 0:
        save_resume(model, optimizer, scaler, epoch, step,
                    epoch_records, step_records, best_prec, best_epoch,
                    tracker=tracker, loaders=loaders)
    if config.SAVE_EPOCH_SNAPSHOTS or epoch in save_epochs:
        snap_dir = Path(config.OUTPUT_DIR) / config.LAYER_TRACKING_DIR / "epoch_snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        torch.save(_matcher_state_dict(model), snap_dir / f"epoch_{epoch}.pth")


def _write_outputs(model: torch.nn.Module, epoch_records: list[dict],
                   step_records: list[dict], tracker: Any | None = None) -> None:
    """Write training records and layer-tracking artifacts."""
    save_checkpoint(model)
    save_logs(epoch_records, step_records)
    save_loss_plot(epoch_records)
    if tracker is not None:
        tracker.save()


def train_step(model: torch.nn.Module, batch: dict,
               optimizer: torch.optim.Optimizer, device: str,
               scaler: torch.amp.GradScaler) -> float:
    """Run one optimization step and return loss metrics."""
    model.train()
    if scaler.is_enabled():
        with torch.autocast(device_type=device, dtype=torch.float16):
            loss = _forward_loss(model, batch)
    else:
        loss = _forward_loss(model, batch)
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    if config.GRAD_CLIP_NORM is not None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(_matcher(model).parameters(), config.GRAD_CLIP_NORM)
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


@torch.no_grad()
def evaluate(model: torch.nn.Module, val_loader: DataLoader,
             device: str | None = None,
             use_amp: bool | None = None) -> tuple[float, float]:
    """Compute average validation loss and matching accuracy."""
    if device is None:
        device = config.DEVICE
    if use_amp is None:
        use_amp = config.USE_AMP
    model.eval()
    use_amp = use_amp and device == "cuda"

    losses, precs = [], []
    for batch in val_loader:
        batch = _to_device(batch, device)
        if use_amp:
            with torch.autocast(device_type=device, dtype=torch.float16):
                pred = model(batch)
                loss_fn = cast(Callable, model.loss)
                losses_out, metrics = loss_fn(pred, batch)
        else:
            pred = model(batch)
            loss_fn = cast(Callable, model.loss)
            losses_out, metrics = loss_fn(pred, batch)
        losses.append(losses_out["total"].mean().item())
        precs.append(metrics["match_precision"].mean().item())
    return sum(losses) / len(losses), sum(precs) / len(precs)


def weights_path() -> Path:
    """Return the configured final-weight path."""
    return Path(config.OUTPUT_DIR) / config.WEIGHTS_NAME


def resume_path() -> Path:
    """Return the configured resume-checkpoint path."""
    return Path(config.OUTPUT_DIR) / config.CHECKPOINT_FILE


def save_resume(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                scaler: torch.amp.GradScaler, epoch: int, step: int,
                epoch_records: list[dict],
                step_records: list[dict],
                best_prec: float = -1.0, best_epoch: int = 0,
                tracker: Any | None = None,
                loaders: dict[str, DataLoader] | None = None) -> Path:
    """Save matcher, optimizer, and training progress for resuming."""
    path = resume_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": _matcher_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler.is_enabled() else None,
        "epoch": epoch,
        "step": step,
        "epoch_records": epoch_records,
        "step_records": step_records,
        "torch_rng": torch.get_rng_state(),
        "rng_state": _capture_rng_state(loaders),
        "best_prec": best_prec,
        "best_epoch": best_epoch,
    }
    if tracker is not None:
        ckpt["layer_tracker"] = tracker.state()
    tmp = path.parent / (path.name + ".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)
    print(f"[resume] Saved checkpoint at epoch {epoch} -> {path}")
    return path


def save_best(model: torch.nn.Module,
              path: Path | str | None = None) -> Path:
    """Save matcher weights when validation improves."""
    path = Path(path) if path is not None else Path(config.OUTPUT_DIR) / config.BEST_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_matcher_state_dict(model), path)
    print(f"[best] Validation accuracy improved; saved best weights -> {path}")
    return path


def save_checkpoint(model: torch.nn.Module,
                    path: Path | str | None = None) -> Path:
    """Save the final LightGlue matcher weights."""
    matcher = getattr(model, "matcher", model)
    lg_path = Path(path) if path is not None else weights_path()
    lg_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(matcher.state_dict(), lg_path)
    print(f"[save] Saved LightGlue weights to {lg_path}")
    return lg_path


def save_logs(epoch_records: list[dict],
              step_records: list[dict]) -> tuple[Path, Path]:
    """Write epoch and step records to output files."""
    import csv
    out = Path(config.OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    epoch_path = out / config.LOG_FILE
    with open(epoch_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "val_loss", "val_prec"])
        w.writeheader()
        w.writerows(epoch_records)

    step_path = out / config.STEP_LOG_FILE
    with open(step_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "epoch", "loss"])
        w.writeheader()
        w.writerows(step_records)

    print(f"[log] Saved {epoch_path}")
    print(f"[log] Saved {step_path}")
    return epoch_path, step_path


def save_loss_plot(epoch_records: list[dict]) -> Path:
    """Plot and save training and validation losses."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [r["epoch"] for r in epoch_records]
    train = [r["train_loss"] for r in epoch_records]
    val = [r["val_loss"] for r in epoch_records]
    has_val = any(v is not None for v in val)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train, marker="o", label="train_loss")
    if has_val:
        plt.plot(epochs, val, marker="s", label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True)

    path = Path(config.OUTPUT_DIR) / config.PLOT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[log] Saved loss plot to {path}")
    return path


def train(model: torch.nn.Module, train_loader: DataLoader,
          val_loader: DataLoader | None = None,
          epochs: int | None = None, lr: float | None = None,
          device: str | None = None,
          lr_decay_start_epoch: int | None = None,
          lr_decay_period: int | None = None,
          lr_decay_factor: float | None = None,
          on_epoch_end: Callable[[torch.nn.Module, int], None] | None = None,
          resume: bool | None = None,
          save_epochs: tuple[int, ...] | None = None) -> torch.nn.Module:
    """Run the configured training and validation loop."""
    if epochs is None:
        epochs = config.EPOCHS
    if lr is None:
        lr = config.LR
    if device is None:
        device = config.DEVICE
    if resume is None:
        resume = config.RESUME
    if save_epochs is None:
        save_epochs = config.SAVE_EPOCHS

    model.to(device)

    lg = _matcher(model)
    n_train = sum(p.numel() for p in lg.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in lg.parameters())
    print(f"[train] device={device} trainable parameters {n_train / 1e6:.2f}M"
          f" / total parameters {n_total / 1e6:.2f}M")

    optimizer = _build_optimizer(model, lr)
    use_amp = config.USE_AMP and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    (start_epoch, step, epoch_records, step_records,
     best_prec, best_epoch, tracker) = _resume_or_init(
        model, optimizer, scaler, device, epochs, bool(resume),
        loaders={"train": train_loader, **({"val": val_loader} if val_loader else {})})
    current_lr = None
    base_lr = float(lr)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        current_lr = _apply_lr(optimizer, epoch, current_lr, base_lr,
                               lr_decay_start_epoch, lr_decay_period, lr_decay_factor)

        running = 0.0
        for i, batch in enumerate(train_loader):
            batch = _to_device(batch, device)
            loss = train_step(model, batch, optimizer, device, scaler)
            running += loss
            step += 1
            if tracker is not None:
                tracker.record_step_grad(_matcher(model))
            if step % config.LOG_EVERY == 0:
                print(f"[E{epoch} step {step}] loss {loss:.4f}")
                step_records.append({"step": step, "epoch": epoch, "loss": loss})

        avg = running / max(len(train_loader), 1)
        msg = f"[Epoch {epoch}/{epochs}] train_loss {avg:.4f}"
        record = {"epoch": epoch, "train_loss": avg,
                  "val_loss": None, "val_prec": None}

        vmsg, vloss, vprec, best_prec, best_epoch = _eval_and_best(
            model, val_loader, device, epoch, best_prec, best_epoch)
        if vloss is not None:
            record["val_loss"] = vloss
            record["val_prec"] = vprec
        msg += vmsg

        epoch_records.append(record)
        print(msg)
        if tracker is not None:
            tracker.record_epoch(_matcher(model), epoch)

        if on_epoch_end is not None:
            on_epoch_end(model, epoch)

        _save_epoch_checkpoint(model, optimizer, scaler, epoch, step,
                               epoch_records, step_records,
                               best_prec, best_epoch, tracker=tracker,
                               loaders={"train": train_loader,
                                        **({"val": val_loader} if val_loader else {})},
                               save_epochs=save_epochs)

    _write_outputs(model, epoch_records, step_records, tracker)
    return model
