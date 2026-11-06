# -*- coding: utf-8 -*-


import sys
from pathlib import Path

from torch import nn

_GLUE_FACTORY = Path(__file__).resolve().parents[2]
if str(_GLUE_FACTORY) not in sys.path:
    sys.path.insert(0, str(_GLUE_FACTORY))

from microglue import config


class TrainModel(nn.Module):
    """Combine a frozen feature extractor with a trainable LightGlue matcher."""

    def __init__(self, extractor: nn.Module, matcher: nn.Module,
                 features: str | None = None) -> None:
        """Initialize the extractor and matcher components."""
        super().__init__()
        self.extractor = extractor
        self.extractor.requires_grad_(False)
        self.extractor.eval()
        self.matcher = matcher
        self.features = config.resolve_features(features)

    def train(self, mode: bool = True):
        """Set training mode while keeping the extractor in evaluation mode."""
        super().train(mode)
        self.extractor.eval()
        return self

    def forward(self, data: dict) -> dict:
        """Run the matcher on precomputed pair features."""
        return self.matcher(data)

    def loss(self, pred: dict, data: dict | None = None) -> tuple[dict, dict]:
        """Compute LightGlue losses and metrics for a prediction."""
        return self.matcher.loss(pred, data)
