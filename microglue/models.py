# -*- coding: utf-8 -*-


import importlib
import sys
from pathlib import Path
from typing import Any

# Add the repository root so bundled GlueFactory modules can be imported.
_GLUE_FACTORY = Path(__file__).resolve().parents[1]
if str(_GLUE_FACTORY) not in sys.path:
    sys.path.insert(0, str(_GLUE_FACTORY))

import numpy as np
import torch

from microglue import config


# Map feature names to extractor implementations.
_EXTRACTOR_SPECS: dict[str, tuple[str, str]] = {
    "superpoint": ("lightglue.superpoint", "SuperPoint"),
    "disk": ("gluefactory.models.extractors.disk", "DISK"),
    "aliked": ("gluefactory.models.extractors.aliked", "ALIKED"),
    "sift": ("gluefactory.models.extractors.sift", "SIFT"),
}


def build_extractor(features: str | None = None,
                    weights_path: str | Path | None = None) -> torch.nn.Module:
    """Create the selected feature extractor without changing its device or trainability."""
    name = config.resolve_features(features)
    if name not in _EXTRACTOR_SPECS:
        raise ValueError(
            f"Feature extractor {name!r} is not implemented; available extractors: "
            f"{sorted(_EXTRACTOR_SPECS)}")

    conf = dict(config.HEAD_CONFS[name])
    resolved = weights_path if weights_path is not None else config.head_weights_path(name)
    conf["weights"] = str(resolved) if resolved is not None else None

    if name == "superpoint":
        from microglue.external_superpoint import build_superpoint
        return build_superpoint(**conf)

    module_name, class_name = _EXTRACTOR_SPECS[name]
    module = importlib.import_module(module_name)
    return getattr(module, class_name)(**conf)


def build_lightglue(*, features: str | None = None,
                    weights_path: str | Path | None = None,
                    filter_threshold: float | None = None,
                    flash: bool | None = None,
                    checkpointed: bool | None = None) -> torch.nn.Module:
    """Create a LightGlue matcher for the selected features and weights."""
    name = config.resolve_features(features)
    if weights_path is None:
        weights_path = config.lg_weights_path(name)
    if filter_threshold is None:
        filter_threshold = config.LG_FILTER_THRESHOLD
    if flash is None:
        flash = config.LG_FLASH
    if checkpointed is None:
        checkpointed = config.LG_CHECKPOINTED

    from gluefactory.models.matchers.lightglue import (
        LightGlue,
        add_scale_ori_for,
        input_dim_for,
    )
    return LightGlue({
        "input_dim": input_dim_for(name),
        "add_scale_ori": add_scale_ori_for(name),
        "filter_threshold": filter_threshold,
        "flash": flash,
        "checkpointed": checkpointed,
        "weights": str(weights_path),
    })


class PairMatcher:
    """Extract features and match image pairs with configured models."""

    def __init__(self, extractor: torch.nn.Module, matcher: torch.nn.Module,
                 *, features: str,
                 lg_weights_path: str | Path | None = None,
                 head_weights_path: str | Path | None = None,
                 device: str | None = None) -> None:
        """Store the feature extractor and LightGlue matcher."""
        self.extractor = extractor
        self.matcher = matcher
        self.features = str(features)
        self.name = f"{self.features}+lightglue"
        self.lg_weights_path = str(lg_weights_path) if lg_weights_path else None
        self.head_weights_path = str(head_weights_path) if head_weights_path else None
        self.device = device or config.DEVICE
        self.extractor.eval()
        self.matcher.eval()
        # OpenCV SIFT has no parameters and remains on the CPU.
        self.extractor.to(self.device)
        self.matcher.to(self.device)

    def describe(self) -> dict:
        """Return model identifiers for evaluation reports."""
        return {
            "name": self.name,
            "features": self.features,
            "lg_weights": self.lg_weights_path,
            "head_weights": self.head_weights_path,
            "device": self.device,
        }

    @torch.no_grad()
    def __call__(self, img0: np.ndarray, img1: np.ndarray,
                 *, feature_cache: Any | None = None) -> dict:
        """Extract and match two images and return matched point coordinates."""
        # Import lazily to avoid a module import cycle.
        from microglue.infer import matching

        size0 = torch.tensor([img0.shape[1], img0.shape[0]], dtype=torch.float32)
        size1 = torch.tensor([img1.shape[1], img1.shape[0]], dtype=torch.float32)
        if feature_cache is None:
            feats0 = matching.extract_features(self.extractor, img0, size0)
            feats1 = matching.extract_features(self.extractor, img1, size1)
        else:
            feats0 = feature_cache.get_or_extract(self.extractor, img0, size0)
            feats1 = feature_cache.get_or_extract(self.extractor, img1, size1)
        pred = matching.match_pair(self.matcher, feats0, feats1)
        pts0, pts1, n_matches = matching.get_matches(feats0, feats1, pred)

        scores = None
        if "matching_scores0" in pred:
            m0 = pred["matches0"][0]
            valid = m0 > -1
            scores = pred["matching_scores0"][0][valid].cpu().numpy()

        return {
            "matches0": pts0,
            "matches1": pts1,
            "keypoints0": feats0["keypoints"][0].cpu().numpy(),
            "keypoints1": feats1["keypoints"][0].cpu().numpy(),
            "scores": scores,
            "n_matches": n_matches,
        }


def build_matcher(lg_weights_path: str | Path | None = None,
                  features: str | None = None,
                  head_weights_path: str | Path | None = None,
                  *,
                  filter_threshold: float | None = None,
                  flash: bool | None = None,
                  checkpointed: bool | None = None,
                  device: str | None = None) -> PairMatcher:
    """Build a callable feature extractor and matcher pair."""
    name = config.resolve_features(features)
    if lg_weights_path is None:
        lg_weights_path = config.lg_weights_path(name)
    if head_weights_path is None:
        head_weights_path = config.head_weights_path(name)

    extractor = build_extractor(name, head_weights_path)
    matcher = build_lightglue(
        features=name,
        weights_path=lg_weights_path,
        filter_threshold=filter_threshold,
        flash=flash,
        checkpointed=checkpointed,
    )
    return PairMatcher(
        extractor, matcher, features=name,
        lg_weights_path=lg_weights_path, head_weights_path=head_weights_path,
        device=device,
    )


def freeze_by_patterns(model: torch.nn.Module,
                       patterns: list[str] | None = None) -> torch.nn.Module:
    """Set parameter trainability from name patterns."""
    if patterns is None:
        patterns = config.LG_UNFREEZE_PATTERNS
    unfreeze_all = "*" in patterns
    for name, p in model.named_parameters():
        if unfreeze_all:
            p.requires_grad = True
        else:
            p.requires_grad = any(pat in name for pat in patterns)
    return model


def freeze_all(model: torch.nn.Module) -> torch.nn.Module:
    """Disable gradients for every model parameter."""
    return freeze_by_patterns(model, [])


def has_trainable_params(model: torch.nn.Module) -> bool:
    """Return whether any model parameter is trainable."""
    return any(p.requires_grad for p in model.parameters())


def count_trainable(model: torch.nn.Module) -> int:
    """Count trainable model parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total(model: torch.nn.Module) -> int:
    """Count all model parameters."""
    return sum(p.numel() for p in model.parameters())
