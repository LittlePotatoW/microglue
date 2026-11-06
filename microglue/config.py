# -*- coding: utf-8 -*-


from pathlib import Path
from typing import Any

import torch
import yaml

_CONFIG_DIR = Path(__file__).resolve().parent
_YAML_PATH = _CONFIG_DIR / "config.yaml"


DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "paths": {
        "weights_dir": "wight",
    },
    "model": {
        "features": "superpoint",
        "heads": {
            "superpoint": {
                "weights": "superpoint.pth",
                "max_num_keypoints": 512,
                "nms_radius": 4,
                "detection_threshold": -1,
            },
            "disk": {
                "weights": "depth-save.pth",
                "max_num_keypoints": 512,
                "nms_window_size": 5,
                "detection_threshold": 0.0,
                "pad_if_not_divisible": True,
            },
            "aliked": {
                "weights": "aliked-n16.pth",
                "model_name": "aliked-n16",
                "max_num_keypoints": 512,
                "detection_threshold": 0.2,
                "nms_radius": 2,
            },
            "sift": {
                "weights": None,
                "backend": "opencv",
                "rootsift": True,
                "max_num_keypoints": 512,
                "detection_threshold": 0.0066667,
                "edge_threshold": 10,
                "num_octaves": 4,
                "nms_radius": 0,
            },
        },
        "lightglue": {
            "weights": {
                "superpoint": "superpoint_lightglue.pth",
                "disk": "disk_lightglue.pth",
                "aliked": "aliked_lightglue.pth",
                "sift": "sift_lightglue.pth",
            },
            "filter_threshold": 0.1,
            "flash": False,
            "checkpointed": False,
            "unfreeze_patterns": [
                "input_proj.", "posenc.",
                "transformers.0.", "transformers.1.", "transformers.2.", "transformers.3.",
                "transformers.4.", "transformers.5.", "transformers.6.", "transformers.7.",
                "transformers.8.",
                "log_assignment.0.", "log_assignment.1.", "log_assignment.2.", "log_assignment.3.",
                "log_assignment.4.", "log_assignment.5.", "log_assignment.6.", "log_assignment.7.",
                "log_assignment.8.",
                "token_confidence.0.", "token_confidence.1.", "token_confidence.2.", "token_confidence.3.",
                "token_confidence.4.", "token_confidence.5.", "token_confidence.6.", "token_confidence.7.",
            ],
        },
    },
    "data": {
        "dataset_folder": "my_lightglue_dataset",
        "pos_th": 3, "neg_th": 6, "batch_size": 16, "num_workers": 0,
        "shuffle": True, "use_feature_cache": True,
        "epoch_size": None,
    },
    "dataset": {
        "input_folders": [], "output_folder": "my_lightglue_dataset",
        "pair_mode": "translation", "pairs_per_image": 1, "num_images": None,
        "source_max_edge": 1024, "train_ratio": 0.6, "val_ratio": 0.2,
        "test_ratio": 0.0,
        "postprocess_max_edge": None,
        "random_rotation": True,
        "direction": "random",
        "min_overlap_ratio": 0.15, "max_overlap_ratio": 0.45,
        "min_v_shift_ratio": 0.10, "max_v_shift_ratio": 0.20,
        "min_crop": 512, "save_ext": ".png",
        "homography": {
            "patch_shape": [640, 480], "difficulty": 0.8, "max_angle": 60,
            "translation": 1.0, "n_angles": 10,
        },
        "postprocess": {
            "augmentations": ["dark", "micro"],
            "dark_probability": 1.0,
            "micro": {
                "p": 1.0, "center_offset": 0.10, "center_drift": 0.01,
                "strength_range": [0.60, 0.65], "radius_range": [0.68, 0.72],
                "shape_range": [4.0, 5.0], "ellipticity_range": [1.0, 1.0],
                "photon_count_range": [5000.0, 20000.0],
                "read_noise_std_range": [0.5, 1.5],
                "noise_mode": "poisson_gaussian", "channel_noise": "auto",
            },
        },
    },
    "train": {
        "epochs": 20, "lr": 1e-4, "lr_decay": True,
        "lr_decay_start_epoch": 20, "lr_decay_period": 10, "lr_decay_factor": 10,
        "weight_decay": 0.01, "grad_clip_norm": 1.0, "log_every": 20,
        "use_amp": True, "resume": True, "checkpoint_file": "checkpoint_last.pth",
        "save_every": 1, "best_file": "best_val.pth",
        "output_dir": "training_output",
        "weights_name": "lightglue_finetuned.pth",
        "log_file": "training_log.csv",
        "step_log_file": "step_loss.csv", "plot_file": "loss_curve.png",
        "track_layer_changes": True,
        "layer_tracking_dir": "layer_tracking",
        "save_epoch_snapshots": False,
        "save_epochs": [],
        "enable_test": False,
        "test_max_edge": 1024,
    },
    "eval": {
        "max_edge": 1024, "trans_tol": 8.0, "bin_size": 5.0,
        "success_thresholds": [8.0, 13.0],
        "superpoint_cache": False,
        "min_matches": 3, "translation_method": "binning",
        "consensus_radius": 5.0, "min_inliers": 3,
        "max_refinement_iterations": 20,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge nested mappings with override values taking precedence."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            out[k] = _deep_merge(base[k], v)
        else:
            out[k] = v
    return out


def _load() -> dict:
    """Load the YAML configuration and merge it with defaults."""
    raw: dict = {}
    if _YAML_PATH.exists():
        raw = yaml.safe_load(_YAML_PATH.read_text(encoding="utf-8")) or {}
    return _deep_merge(DEFAULTS, raw)


_C = _load()

_MODEL = _C["model"]
_HEADS = _MODEL["heads"]
_LG = _MODEL["lightglue"]
_DATA = _C["data"]
_DS = _C["dataset"]
_DS_HOMOG = _DS["homography"]
_DS_POST = _DS["postprocess"]
_EVAL = _C["eval"]

SEED = int(_C["seed"])


WEIGHTS_DIR = (_CONFIG_DIR / _C["paths"]["weights_dir"]).resolve()


HEAD_CONFS: dict[str, dict[str, Any]] = {
    str(name): dict(conf) for name, conf in _HEADS.items()
}

FEATURES: tuple[str, ...] = tuple(HEAD_CONFS)

DEFAULT_FEATURES: str = str(_MODEL["features"])


def resolve_features(features: str | None = None) -> str:
    """Resolve a feature name or validate the configured default."""
    name = DEFAULT_FEATURES if features is None else str(features)
    name = name.strip().lower()
    if name not in HEAD_CONFS:
        raise ValueError(
            f"Unknown feature extractor {features!r}; choose from {list(FEATURES)}")
    return name


def head_weights_path(features: str | None = None) -> str | None:
    """Return the configured weight path for a feature extractor."""
    name = resolve_features(features)
    weights = HEAD_CONFS[name].get("weights")
    if not weights:
        return None
    return str(WEIGHTS_DIR / str(weights))


def lg_weights_path(features: str | None = None) -> str:
    """Return the configured LightGlue weight path."""
    name = resolve_features(features)
    return str(WEIGHTS_DIR / str(LG_WEIGHTS_NAMES[name]))


LG_WEIGHTS_NAMES: dict[str, str] = {
    str(k): str(v) for k, v in _LG["weights"].items()
}
LG_FILTER_THRESHOLD = float(_LG["filter_threshold"])
LG_FLASH = bool(_LG["flash"])
LG_CHECKPOINTED = bool(_LG["checkpointed"])
LG_UNFREEZE_PATTERNS = list(_LG["unfreeze_patterns"])


DATASET_FOLDER = _DATA["dataset_folder"]
POS_TH = float(_DATA["pos_th"])
NEG_TH = float(_DATA["neg_th"])
BATCH_SIZE = int(_DATA["batch_size"])
NUM_WORKERS = int(_DATA["num_workers"])
SHUFFLE = bool(_DATA["shuffle"])
USE_FEATURE_CACHE = bool(_DATA["use_feature_cache"])
EPOCH_SIZE = _DATA["epoch_size"]


EPOCHS = int(_C["train"]["epochs"])
LR = float(_C["train"]["lr"])
LR_DECAY = bool(_C["train"]["lr_decay"])
LR_DECAY_START_EPOCH = int(_C["train"]["lr_decay_start_epoch"])
LR_DECAY_PERIOD = int(_C["train"]["lr_decay_period"]) if LR_DECAY else 0
LR_DECAY_FACTOR = float(_C["train"]["lr_decay_factor"])
WEIGHT_DECAY = float(_C["train"]["weight_decay"])
GRAD_CLIP_NORM = _C["train"]["grad_clip_norm"]
LOG_EVERY = int(_C["train"]["log_every"])
USE_AMP = bool(_C["train"]["use_amp"])
RESUME = bool(_C["train"]["resume"])
CHECKPOINT_FILE = str(_C["train"]["checkpoint_file"])
SAVE_EVERY = int(_C["train"]["save_every"])
BEST_FILE = str(_C["train"]["best_file"])
OUTPUT_DIR = str(_C["train"]["output_dir"])
WEIGHTS_NAME = str(_C["train"]["weights_name"])
LOG_FILE = str(_C["train"]["log_file"])
STEP_LOG_FILE = str(_C["train"]["step_log_file"])
PLOT_FILE = str(_C["train"]["plot_file"])
TRACK_LAYER_CHANGES = bool(_C["train"]["track_layer_changes"])
LAYER_TRACKING_DIR = str(_C["train"]["layer_tracking_dir"])
SAVE_EPOCH_SNAPSHOTS = bool(_C["train"]["save_epoch_snapshots"])
SAVE_EPOCHS = tuple(_C["train"]["save_epochs"])
ENABLE_TEST = bool(_C["train"]["enable_test"])
TEST_MAX_EDGE = _C["train"]["test_max_edge"]
if TEST_MAX_EDGE is not None:
    TEST_MAX_EDGE = int(TEST_MAX_EDGE)


DATASET_INPUT_FOLDERS = list(_DS["input_folders"])
DATASET_OUTPUT_FOLDER = str(_DS["output_folder"])
DATASET_PAIR_MODE = str(_DS["pair_mode"])
DATASET_PAIRS_PER_IMAGE = int(_DS["pairs_per_image"])
DATASET_NUM_IMAGES = _DS["num_images"]
DATASET_RANDOM_ROTATION = _DS["random_rotation"]
DATASET_SOURCE_MAX_EDGE = _DS["source_max_edge"]
if DATASET_SOURCE_MAX_EDGE is not None:
    DATASET_SOURCE_MAX_EDGE = int(DATASET_SOURCE_MAX_EDGE)
DATASET_POSTPROCESS_MAX_EDGE = _DS["postprocess_max_edge"]
if DATASET_POSTPROCESS_MAX_EDGE is not None:
    DATASET_POSTPROCESS_MAX_EDGE = int(DATASET_POSTPROCESS_MAX_EDGE)
DATASET_TRAIN_RATIO = float(_DS["train_ratio"])
DATASET_VAL_RATIO = float(_DS["val_ratio"])
DATASET_TEST_RATIO = float(_DS["test_ratio"])
# Backward-compatible alias; all project randomness uses the shared seed.
DATASET_SEED = SEED
DATASET_DIRECTION = str(_DS["direction"])
DATASET_MIN_OVERLAP_RATIO = float(_DS["min_overlap_ratio"])
DATASET_MAX_OVERLAP_RATIO = float(_DS["max_overlap_ratio"])
DATASET_MIN_V_SHIFT_RATIO = float(_DS["min_v_shift_ratio"])
DATASET_MAX_V_SHIFT_RATIO = float(_DS["max_v_shift_ratio"])
DATASET_MIN_CROP = int(_DS["min_crop"])
DATASET_SAVE_EXT = str(_DS["save_ext"])
DATASET_HOMOG_PATCH_SHAPE = tuple(_DS_HOMOG["patch_shape"])
DATASET_HOMOG_DIFFICULTY = float(_DS_HOMOG["difficulty"])
DATASET_HOMOG_MAX_ANGLE = float(_DS_HOMOG["max_angle"])
DATASET_HOMOG_TRANSLATION = float(_DS_HOMOG["translation"])
DATASET_HOMOG_N_ANGLES = int(_DS_HOMOG["n_angles"])

POSTPROCESS_AUGMENTATIONS = list(_DS_POST["augmentations"])
POSTPROCESS_DARK_PROBABILITY = float(_DS_POST["dark_probability"])
POSTPROCESS_MICRO = dict(_DS_POST["micro"])


EVAL_MAX_EDGE = _EVAL["max_edge"]
if EVAL_MAX_EDGE is not None:
    EVAL_MAX_EDGE = int(EVAL_MAX_EDGE)
EVAL_TRANS_TOL = float(_EVAL["trans_tol"])
EVAL_SUCCESS_THRESHOLDS = tuple(float(value) for value in _EVAL["success_thresholds"])
EVAL_SUPERPOINT_CACHE = _EVAL["superpoint_cache"]
EVAL_BIN_SIZE = float(_EVAL["bin_size"])
EVAL_MIN_MATCHES = int(_EVAL["min_matches"])
EVAL_TRANSLATION_METHOD = str(_EVAL["translation_method"])
EVAL_CONSENSUS_RADIUS = float(_EVAL["consensus_radius"])
EVAL_MIN_INLIERS = int(_EVAL["min_inliers"])
EVAL_MAX_REFINEMENT_ITERATIONS = int(_EVAL["max_refinement_iterations"])


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
