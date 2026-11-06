# -*- coding: utf-8 -*-


import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from microglue import config

# Map parameter prefixes to layer groups.
_MODULE_PREFIXES = {"transformers", "log_assignment", "token_confidence"}
# Strip wrapper prefixes before grouping model components.
_COMPONENT_PREFIXES = ("extractor.", "matcher.")


def group_of(name: str) -> str:
    """Return the layer group associated with a parameter name."""
    for prefix in _COMPONENT_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    parts = name.split(".")
    if len(parts) >= 2 and parts[0] in _MODULE_PREFIXES:
        return f"{parts[0]}.{parts[1]}"
    return parts[0]


class LayerChangeTracker:
    """Track parameter and gradient changes by model layer."""

    def __init__(self, model: torch.nn.Module) -> None:
        """Initialize layer groups and tracking records."""
        self.modules: list[str] = []
        self.group_params: dict[str, list[torch.nn.Parameter]] = {}
        self.group_numel: dict[str, int] = {}
        self.baseline: dict[str, torch.Tensor] = {}
        self.records: list[dict[str, Any]] = []
        self._grad_sq: dict[str, float] = {}
        self._grad_has: dict[str, bool] = {}
        self._steps: int = 0
        self._collect(model)

    def _collect(self, model: torch.nn.Module) -> None:
        """Collect trainable parameters by layer group."""
        for name, p in model.named_parameters():
            g = group_of(name)
            if g not in self.group_params:
                self.group_params[g] = []
                self.group_numel[g] = 0
                self.modules.append(g)
            self.group_params[g].append(p)
            self.group_numel[g] += p.numel()

    def _vec(self, params: list[torch.nn.Parameter]) -> torch.Tensor:
        """Flatten and concatenate a list of parameters."""
        parts = [p.detach().float().reshape(-1) for p in params if p is not None]
        if not parts:
            return torch.zeros(0)
        return torch.cat(parts)

    def has_baseline(self) -> bool:
        """Return whether a baseline snapshot exists."""
        return bool(self.baseline)

    def snapshot(self, model: torch.nn.Module | None = None) -> None:
        """Record a baseline or current parameter snapshot."""
        if model is not None:
            self._collect(model)
        for g, ps in self.group_params.items():
            self.baseline[g] = self._vec(ps).detach().to("cpu")

    def record_step_grad(self, model: torch.nn.Module) -> None:
        """Record gradient statistics for the current step."""
        for g, ps in self.group_params.items():
            tot = 0.0
            has = False
            for p in ps:
                if p.grad is not None:
                    tot += float(p.grad.detach().float().pow(2).sum())
                    has = True
            self._grad_sq[g] = self._grad_sq.get(g, 0.0) + tot
            self._grad_has[g] = self._grad_has.get(g, False) or has
        self._steps += 1

    def record_epoch(self, model: torch.nn.Module, epoch: int) -> None:
        """Record parameter changes at the end of an epoch."""
        for g in self.modules:
            ps = self.group_params[g]
            w0 = self.baseline.get(g)
            if w0 is None or w0.numel() == 0:
                continue
            w_now = self._vec(ps)
            w0 = w0.to(w_now.device)
            denom = float(w0.norm())
            rel_change = float((w_now - w0).norm()) / (denom + 1e-12)
            cos = float(torch.nn.functional.cosine_similarity(
                w0.view(1, -1), w_now.view(1, -1)))
            grad_norm = float("nan")
            grad_rel = float("nan")
            if self._grad_has.get(g, False) and self._steps > 0:
                grad_norm = math.sqrt(self._grad_sq.get(g, 0.0) / self._steps)
                wnorm = float(w_now.norm())
                grad_rel = grad_norm / (wnorm + 1e-12)
            frozen = not any(p.requires_grad for p in ps)
            self.records.append({
                "epoch": epoch, "module": g, "numel": self.group_numel[g],
                "rel_change": rel_change, "cosine": cos,
                "grad_norm": grad_norm, "grad_rel": grad_rel,
                "frozen": frozen,
            })
        self._grad_sq = {}
        self._grad_has = {}
        self._steps = 0

    def state(self) -> dict[str, Any]:
        """Return the serializable tracker state."""
        return {"baseline": self.baseline, "records": self.records}

    def load_state(self, data: dict[str, Any]) -> None:
        """Restore tracker data from a saved state."""
        valid_modules = set(self.modules)
        self.baseline = {
            key: value for key, value in data.get("baseline", {}).items()
            if key in valid_modules
        }
        self.records = [
            record for record in data.get("records", [])
            if record.get("module") in valid_modules
        ]

    def save(self, out_dir: str | Path | None = None) -> Path:
        """Write tracking records and plots to the output directory."""
        if out_dir is None:
            out_dir = Path(config.OUTPUT_DIR) / config.LAYER_TRACKING_DIR
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self._write_csv(out_dir / "layer_changes.csv")
        png_path = self._write_heatmap(out_dir / "heatmaps.png")
        print(f"[layer-track] Saved {csv_path}")
        print(f"[layer-track] Saved {png_path}")
        return csv_path

    def _write_csv(self, path: Path) -> Path:
        """Write layer tracking records to a CSV file."""
        import csv
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "epoch", "module", "numel", "rel_change", "cosine",
                "grad_norm", "grad_rel", "frozen"])
            w.writeheader()
            w.writerows(self.records)
        return path

    def _write_heatmap(self, path: Path) -> Path:
        """Write a heatmap of layer changes."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = sorted({r["epoch"] for r in self.records})
        mods = self.modules
        if not epochs or not mods:
            return path
        eidx = {e: i for i, e in enumerate(epochs)}
        midx = {m: i for i, m in enumerate(mods)}

        def matrix(key: str) -> np.ndarray:
            """Convert recorded values into a layer-by-epoch matrix."""
            mat = np.full((len(mods), len(epochs)), np.nan)
            for r in self.records:
                mat[midx[r["module"]], eidx[r["epoch"]]] = r[key]
            return mat

        rel, cos, grd = matrix("rel_change"), matrix("cosine"), matrix("grad_norm")
        titles = ["rel_change", "cosine", "grad_norm"]

        fig, axes = plt.subplots(
            1, 3, figsize=(len(epochs) * 0.8 + 4, len(mods) * 0.35 + 2))
        for ax, mat, title in zip(axes, [rel, cos, grd], titles):
            img = ax.imshow(mat, aspect="auto", cmap="viridis")
            img.cmap.set_bad(color="gray")
            ax.set_yticks(range(len(mods)))
            ax.set_yticklabels(mods, fontsize=7)
            ax.set_xticks(range(len(epochs)))
            ax.set_xticklabels([str(e) for e in epochs], fontsize=7)
            ax.set_title(title, fontsize=9)
            fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
