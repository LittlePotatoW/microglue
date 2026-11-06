# -*- coding: utf-8 -*-
# Adapted for this project: local checkpoints and caller-managed image resizing.
# See third_party_licenses/MODIFICATIONS.md.
# ============================================================
# DISK feature extractor adapted for GlueFactory.
# Resizing is handled by the caller. Checkpoints are loaded from local paths.
# ============================================================

from pathlib import Path

import kornia
import torch

from .utils import Extractor

# Checkpoint URLs shown in missing-file errors.
DISK_WEIGHT_URLS = {
    "depth": "https://raw.githubusercontent.com/cvlab-epfl/disk/master/depth-save.pth",
    "epipolar": "https://raw.githubusercontent.com/cvlab-epfl/disk/master/epipolar-save.pth",
}


class DISK(Extractor):
    default_conf = {
        "weights": "depth",
        "max_num_keypoints": None,
        "desc_dim": 128,
        "nms_window_size": 5,
        "detection_threshold": 0.0,
        "pad_if_not_divisible": True,
    }

    preprocess_conf = {
        "resize": None,  # Resizing is handled by the caller.
        "grayscale": False,
    }

    required_data_keys = ["image"]

    def __init__(self, **conf) -> None:
        super().__init__(**conf)  # Update with default configuration.
        weights = self.conf.weights
        if isinstance(weights, (str, Path)) and Path(weights).exists():
            state_dict = torch.load(Path(weights), map_location="cpu")
            if isinstance(state_dict, dict) and "extractor" in state_dict:
                state_dict = state_dict["extractor"]
            model = kornia.feature.DISK()
            model.load_state_dict(state_dict)
            self.model = model
        else:
            raise FileNotFoundError(
                f"DISK checkpoint not found: {weights}\n"
                f"Download the depth checkpoint from: {DISK_WEIGHT_URLS['depth']}\n"
                f"Epipolar checkpoint: {DISK_WEIGHT_URLS['epipolar']}"
            )

    def forward(self, data: dict) -> dict:
        """Compute keypoints, scores, descriptors for image"""
        for key in self.required_data_keys:
            assert key in data, f"Missing key {key} in data"
        image = data["image"]
        if image.shape[1] == 1:
            image = kornia.color.grayscale_to_rgb(image)
        features = self.model(
            image,
            n=self.conf.max_num_keypoints,
            window_size=self.conf.nms_window_size,
            score_threshold=self.conf.detection_threshold,
            pad_if_not_divisible=self.conf.pad_if_not_divisible,
        )
        keypoints = [f.keypoints for f in features]
        scores = [f.detection_scores for f in features]
        descriptors = [f.descriptors for f in features]
        del features

        keypoints = torch.stack(keypoints, 0)
        scores = torch.stack(scores, 0)
        descriptors = torch.stack(descriptors, 0)

        return {
            "keypoints": keypoints.to(image).contiguous(),
            "keypoint_scores": scores.to(image).contiguous(),
            "descriptors": descriptors.to(image).contiguous(),
        }
