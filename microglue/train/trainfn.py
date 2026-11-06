# -*- coding: utf-8 -*-


import sys
import datetime
import random
from pathlib import Path
from numbers import Integral
from typing import Any

import torch
import numpy as np

from microglue import config, models, dataset_format
from microglue.train import dataset, trainer, infer_eval
from microglue.train.pipeline import TrainModel


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_save_epochs(save_epochs, epochs: int) -> tuple[int, ...]:
    """Validate and normalize selected epoch snapshot points."""
    if isinstance(save_epochs, (str, bytes)):
        raise ValueError("save_epochs must be a sequence of unique epoch numbers")
    try:
        values = tuple(save_epochs)
    except TypeError as exc:
        raise ValueError("save_epochs must be a sequence of unique epoch numbers") from exc
    if any(isinstance(value, bool) or not isinstance(value, Integral)
           for value in values):
        raise ValueError("save_epochs must contain only integer epoch numbers")
    normalized = tuple(sorted(int(value) for value in values))
    if (len(set(normalized)) != len(normalized)
            or any(value < 1 or value > epochs for value in normalized)):
        raise ValueError("save_epochs must contain unique epochs between 1 and epochs")
    return normalized


class _Tee:
    """Write the same output to multiple streams."""

    def __init__(self, *streams: Any) -> None:
        """Store the output streams."""
        self.streams = streams

    def write(self, text: str) -> int:
        """Write text to every stream and return its length."""
        for s in self.streams:
            try:
                s.write(text)
                s.flush()
            except Exception:
                pass
        return len(text)

    def flush(self) -> None:
        """Flush every output stream."""
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def _params_block(**params: Any) -> str:
    """Format effective training parameters for the run log."""
    lines = ["==================== Training started ====================",
             f"Time: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"]
    for k, v in params.items():
        lines.append(f"{k}: {v}")
    lines.append("=================================================")
    return "\n".join(lines) + "\n"


def train_fn(
    dataset_folder: str | Path | list[str | Path] | None = None,
    features: str | None = None,
    lg_weights_path: str | Path | None = None,
    head_weights_path: str | Path | None = None,
    lg_unfreeze_patterns: list[str] | None = None,
    lr: float | None = None,
    lr_decay: bool | None = None,
    lr_decay_start_epoch: int | None = None,
    lr_decay_period: int | None = None,
    lr_decay_factor: float | None = None,
    epochs: int | None = None,
    output_dir: str | Path | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    resume: bool | None = None,
    track_layer_changes: bool | None = None,
    save_epochs: list[int] | tuple[int, ...] | None = None,
    epoch_size: int | None = None,
    enable_test: bool | None = None,
    test_images: list[str | Path] | None = None,
    test_max_edge: int | None = None,
) -> torch.nn.Module:
    """Run the complete LightGlue fine-tuning workflow and return the model."""
    seed = int(getattr(config, "SEED", getattr(config, "DATASET_SEED", 0)))
    _seed_everything(seed)
    name = config.resolve_features(features)

    if lr is None:
        lr = config.LR
    if lr_decay is None:
        lr_decay = config.LR_DECAY
    if lr_decay_start_epoch is None:
        lr_decay_start_epoch = config.LR_DECAY_START_EPOCH
    if lr_decay_period is None:
        lr_decay_period = config.LR_DECAY_PERIOD
    if lr_decay_factor is None:
        lr_decay_factor = config.LR_DECAY_FACTOR
    if epochs is None:
        epochs = config.EPOCHS
    if output_dir is None:
        output_dir = config.OUTPUT_DIR
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    if epoch_size is None:
        epoch_size = config.EPOCH_SIZE
    if device is None:
        device = config.DEVICE
    if resume is None:
        resume = config.RESUME
    if track_layer_changes is None:
        track_layer_changes = config.TRACK_LAYER_CHANGES
    if save_epochs is None:
        save_epochs = config.SAVE_EPOCHS
    save_epochs = _normalize_save_epochs(save_epochs, int(epochs))
    if enable_test is None:
        enable_test = config.ENABLE_TEST
    if test_max_edge is None:
        test_max_edge = config.TEST_MAX_EDGE
    if not lr_decay:
        lr_decay_period = 0
    # Ignore blank image paths before constructing Path objects.


    # Use test images only when two valid paths remain.
    if isinstance(test_images, (str, Path)):
        test_images = [test_images]
    if test_images:
        test_images = [str(p) for p in test_images if str(p).strip()]
    if not test_images or len(test_images) < 2:
        test_images = None
    if lg_weights_path is None:
        lg_weights_path = config.lg_weights_path(name)
    if head_weights_path is None:
        head_weights_path = config.head_weights_path(name)
    config.OUTPUT_DIR = str(output_dir)
    config.TRACK_LAYER_CHANGES = bool(track_layer_changes)

    # Keep the feature extractor frozen.
    extractor = models.build_extractor(name, head_weights_path)
    extractor = models.freeze_all(extractor)
    assert not models.has_trainable_params(extractor), \
        "The feature extractor must be frozen and have no trainable parameters"

    # Train only the LightGlue matcher.
    matcher = models.build_lightglue(features=name, weights_path=lg_weights_path)
    matcher = models.freeze_by_patterns(matcher, lg_unfreeze_patterns)

    model = TrainModel(extractor, matcher, features=name)
    print(f"[train] features={name}  "
          f"extractor_trainable={models.has_trainable_params(extractor)}  "
          f"lightglue_trainable={models.has_trainable_params(matcher)}")
    print(f"[train] LightGlue trainable parameters "
          f"{models.count_trainable(matcher) / 1e6:.2f}M / "
          f"total parameters {models.count_total(matcher) / 1e6:.2f}M")

    train_loader, val_loader, test_loader = dataset.make_loaders(
        extractor, dataset_folder, batch_size=batch_size,
        epoch_size=epoch_size, features=name)
    n_train = len(train_loader)
    n_val = len(val_loader.dataset) if val_loader is not None else 0
    n_test = len(test_loader.dataset) if test_loader is not None else 0
    print(f"[data] features={name} train={n_train} val={n_val} test={n_test}")

    val_pairs: list[tuple[Path, Path, np.ndarray]] = []
    if isinstance(dataset_folder, (list, tuple)):
        folders = [Path(f) for f in dataset_folder]
    else:
        folders = [Path(dataset_folder)]
    for folder in folders:
        if dataset_format.val_pairs_path(folder).exists():
            val_pairs += dataset_format.load_pairs(
                folder, dataset_format.VAL_PAIRS_FILE)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _on_epoch_end(model_: torch.nn.Module, epoch: int) -> None:
        """Record an epoch and optionally save validation visualizations."""
        infer_dir = out_dir / "infer_epoch" / f"epoch_{epoch:04d}"
        infer_dir.mkdir(parents=True, exist_ok=True)
        if test_images and len(test_images) >= 2:
            img0_path, img1_path = Path(test_images[0]), Path(test_images[1])
        elif val_pairs:
            rng = np.random.default_rng(seed)
            idx = int(rng.integers(0, len(val_pairs)))
            img0_path, img1_path, _ = val_pairs[idx]
        else:
            print(f"[infer] epoch {epoch} skipped: no test_images or validation pairs are available")
            return
        try:
            res = infer_eval.run_pair(
                model_.extractor, model_.matcher, img0_path, img1_path,
                infer_dir, max_edge=test_max_edge)
            print(f"[infer] epoch {epoch} matches={res['matches']} "
                  f"translation={res['translation']} -> {infer_dir}")
        except Exception as e:
            print(f"[infer] epoch {epoch} failed: {e}")
            return

    log_path = out_dir / "train_log.txt"
    log_fh = open(log_path, "a", encoding="utf-8")
    saved_stdout, saved_stderr = sys.stdout, sys.stderr
    sys.stdout = _Tee(saved_stdout, log_fh)
    sys.stderr = _Tee(saved_stderr, log_fh)
    try:
        print(_params_block(
            dataset_folder=dataset_folder, features=name,
            lg_weights_path=lg_weights_path,
            head_weights_path=head_weights_path,
            lg_unfreeze_patterns=lg_unfreeze_patterns,
            lr=lr, lr_decay=lr_decay,
            lr_decay_start_epoch=lr_decay_start_epoch,
            lr_decay_period=lr_decay_period, lr_decay_factor=lr_decay_factor,
            epochs=epochs, epoch_size=epoch_size,
            output_dir=output_dir, batch_size=batch_size,
            device=device, resume=resume, track_layer_changes=track_layer_changes,
            save_epochs=save_epochs,
            enable_test=enable_test, test_images=test_images, seed=seed,
            test_max_edge=test_max_edge,
        ))
        trainer.train(model, train_loader, val_loader,
                      epochs=epochs, lr=lr, device=device,
                      resume=resume,
                      lr_decay_start_epoch=lr_decay_start_epoch,
                      lr_decay_period=lr_decay_period,
                      lr_decay_factor=lr_decay_factor,
                      on_epoch_end=_on_epoch_end if enable_test else None,
                      save_epochs=save_epochs)
    finally:
        sys.stdout, sys.stderr = saved_stdout, saved_stderr
        log_fh.close()

    return model
