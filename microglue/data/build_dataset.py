# -*- coding: utf-8 -*-


import json
import math
import sys
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

# Add the repository root so bundled GlueFactory modules can be imported.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from microglue import config, dataset_format, io as _io
from microglue.data import preprocess, postprocess
from microglue.data.micro_augmentation import (
    DARK_RNG_MARKER,
    MICRO_VERSION,
    dark_pair_rng,
    pair_rng,
)


PAIR_MODE_TRANSLATION = "translation"
PAIR_MODE_HOMOGRAPHY = "homography"


def _validate_ratios(min_overlap_ratio: float, max_overlap_ratio: float,
                     min_v_shift_ratio: float, max_v_shift_ratio: float) -> None:
    """Validate overlap and shift ratio bounds."""
    if not (0.0 < min_overlap_ratio <= max_overlap_ratio < 1.0):
        raise ValueError(
            "overlap_ratio must satisfy 0 < min_overlap_ratio <= max_overlap_ratio < 1; "
            f"got {min_overlap_ratio} / {max_overlap_ratio}")
    if not (0.0 <= min_v_shift_ratio <= max_v_shift_ratio < 1.0):
        raise ValueError(
            "v_shift_ratio must satisfy 0 <= min_v_shift_ratio <= max_v_shift_ratio < 1; "
            f"got {min_v_shift_ratio} / {max_v_shift_ratio}")


def _translation_window(
    h: int, w: int, rng: np.random.Generator,
    direction: str, min_overlap_ratio: float, max_overlap_ratio: float,
    min_v_shift_ratio: float, max_v_shift_ratio: float, min_crop: int,
) -> tuple[int, int, int, int, int, int] | None:
    """Sample crop geometry for a translated image pair."""
    _validate_ratios(min_overlap_ratio, max_overlap_ratio,
                     min_v_shift_ratio, max_v_shift_ratio)

    if direction == "random":
        direction = "horizontal" if rng.random() < 0.5 else "vertical"

    ratio = float(rng.uniform(min_overlap_ratio, max_overlap_ratio))
    v_mag = float(rng.uniform(min_v_shift_ratio, max_v_shift_ratio))
    v_ratio = v_mag if rng.random() < 0.5 else -v_mag

    main_len = w if direction == "horizontal" else h
    other_len = h if direction == "horizontal" else w
    main_max = int(main_len / (2.0 - ratio))
    other_max = int(other_len / (1.0 + v_mag))
    if main_max <= 1 or other_max <= 1:
        return None
    main_lo = min(min_crop, main_max)
    other_lo = min(min_crop, other_max)

    main_size = int(rng.integers(main_lo, main_max + 1))
    other_size = int(rng.integers(other_lo, other_max + 1))

    overlap = int(round(ratio * main_size))
    overlap = max(1, min(overlap, main_size - 1))
    main_shift = main_size - overlap
    if rng.random() < 0.5:
        main_shift = -main_shift

    small = int(round(v_ratio * other_size))
    limit = other_len - other_size
    small = max(-limit, min(limit, small))

    if direction == "horizontal":
        pw, ph = main_size, other_size
        dx, dy = main_shift, small
    else:
        pw, ph = other_size, main_size
        dx, dy = small, main_shift

    x_lo = max(0, -dx)
    x_hi = min(w - pw, (w - pw) - dx)
    y_lo = max(0, -dy)
    y_hi = min(h - ph, (h - ph) - dy)
    if x_hi < x_lo or y_hi < y_lo:
        return None
    x0 = int(rng.integers(x_lo, x_hi + 1))
    y0 = int(rng.integers(y_lo, y_hi + 1))
    return x0, y0, pw, ph, dx, dy


def make_pair_translation(
    img0: np.ndarray, rng: np.random.Generator,
    direction: str | None = None,
    min_overlap_ratio: float | None = None,
    max_overlap_ratio: float | None = None,
    min_v_shift_ratio: float | None = None,
    max_v_shift_ratio: float | None = None,
    min_crop: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Create overlapping image crops and their relative translation."""
    if direction is None:
        direction = config.DATASET_DIRECTION
    if min_overlap_ratio is None:
        min_overlap_ratio = config.DATASET_MIN_OVERLAP_RATIO
    if max_overlap_ratio is None:
        max_overlap_ratio = config.DATASET_MAX_OVERLAP_RATIO
    if min_v_shift_ratio is None:
        min_v_shift_ratio = config.DATASET_MIN_V_SHIFT_RATIO
    if max_v_shift_ratio is None:
        max_v_shift_ratio = config.DATASET_MAX_V_SHIFT_RATIO
    if min_crop is None:
        min_crop = config.DATASET_MIN_CROP

    h, w = img0.shape[:2]
    geom = _translation_window(
        h, w, rng, direction, min_overlap_ratio, max_overlap_ratio,
        min_v_shift_ratio, max_v_shift_ratio, min_crop)
    if geom is None:
        return None
    x0, y0, pw, ph, dx, dy = geom

    win0 = img0[y0:y0 + ph, x0:x0 + pw]
    win1 = img0[y0 + dy:y0 + dy + ph, x0 + dx:x0 + dx + pw]

    H = np.array([[1.0, 0.0, -dx],
                  [0.0, 1.0, -dy],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return win0, win1, H


def _homography_pair(
    img: np.ndarray, rng: np.random.Generator,
    patch_shape: tuple[int, int],
    difficulty: float, max_angle: float,
    translation: float, n_angles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
            np.ndarray, np.ndarray] | None:
    """Warp an image with a sampled homography and extract overlapping crops."""
    from gluefactory.geometry.homography import sample_homography_corners

    h, w = img.shape[:2]
    pw, ph = int(patch_shape[0]), int(patch_shape[1])
    if min(h, w) < min(pw, ph):
        return None

    H0, coords0, _, _ = sample_homography_corners(
        (w, h), (pw, ph), difficulty=difficulty, translation=translation,
        n_angles=n_angles, max_angle=int(max_angle), rng=rng)
    H1, _, coords1, _ = sample_homography_corners(
        (w, h), (pw, ph), difficulty=difficulty, translation=translation,
        n_angles=n_angles, max_angle=int(max_angle), rng=rng)

    win0 = cv2.warpPerspective(img, H0, (pw, ph))
    win1 = cv2.warpPerspective(img, H1, (pw, ph))
    return win0, win1, H0, H1, coords0, coords1


def make_pair_homography(
    img0: np.ndarray, rng: np.random.Generator,
    patch_shape: tuple[int, int] | None = None,
    difficulty: float | None = None,
    max_angle: float | None = None,
    translation: float | None = None,
    n_angles: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Create a crop pair with a sampled homography."""
    if patch_shape is None:
        patch_shape = config.DATASET_HOMOG_PATCH_SHAPE
    if difficulty is None:
        difficulty = config.DATASET_HOMOG_DIFFICULTY
    if max_angle is None:
        max_angle = config.DATASET_HOMOG_MAX_ANGLE
    if translation is None:
        translation = config.DATASET_HOMOG_TRANSLATION
    if n_angles is None:
        n_angles = config.DATASET_HOMOG_N_ANGLES

    pair = _homography_pair(
        img0, rng, patch_shape, difficulty, max_angle, translation, n_angles)
    if pair is None:
        return None
    win0, win1, H0, H1, _, _ = pair
    H01 = H1 @ np.linalg.inv(H0)
    if abs(H01[2, 2]) > 1e-9:
        H01 = H01 / H01[2, 2]
    return win0, win1, np.asarray(H01, dtype=np.float64)


def _pair_maker_for_mode(pair_mode: str) -> Callable:
    """Return the pair generator for the selected mode."""
    mode = (pair_mode or config.DATASET_PAIR_MODE).lower()
    if mode == PAIR_MODE_TRANSLATION:
        return make_pair_translation
    if mode == PAIR_MODE_HOMOGRAPHY:
        return make_pair_homography
    raise ValueError(f"Unknown pair_mode: {mode} (choose translation or homography)")


def _callable_name(fn: Callable | None) -> str | None:
    """Return a callable name or None."""
    if fn is None:
        return None
    return getattr(fn, "__name__", str(fn))


def _normalize_split_ratios(
    train_ratio: float | None,
    val_ratio: float | None,
    test_ratio: float | None,
) -> tuple[float, float, float]:
    """Validate and normalize the dataset split weights."""
    names = ("train_ratio", "val_ratio", "test_ratio")
    defaults = (
        config.DATASET_TRAIN_RATIO,
        config.DATASET_VAL_RATIO,
        config.DATASET_TEST_RATIO,
    )
    values: list[float] = []
    for name, value, default in zip(
        names, (train_ratio, val_ratio, test_ratio), defaults
    ):
        try:
            weight = float(default if value is None else value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be finite and non-negative") from exc
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        values.append(weight)

    largest = max(values)
    if largest == 0:
        raise ValueError("train_ratio, val_ratio, and test_ratio cannot all be zero")

    # Scale weights before summing to avoid overflow.
    scaled = [weight / largest for weight in values]
    denominator = sum(scaled)
    return tuple(weight / denominator for weight in scaled)


def _allocate_split_counts(
    num_pairs: int, ratios: tuple[float, float, float]
) -> tuple[int, int, int]:
    """Allocate pair counts with stable largest-remainder rounding."""
    weights = [Fraction(ratio) for ratio in ratios]
    denominator = sum(weights)
    quotas = [Fraction(num_pairs) * weight / denominator for weight in weights]
    counts = [quota.numerator // quota.denominator for quota in quotas]
    remainders = [quota - count for quota, count in zip(quotas, counts)]
    remaining = num_pairs - sum(counts)
    eligible = [index for index, ratio in enumerate(ratios) if ratio > 0]
    priority = sorted(eligible, key=lambda index: (-remainders[index], index))

    for index in priority[:remaining]:
        counts[index] += 1
    return tuple(counts)


def generate_standard_folder(
    input_folders: list[str | Path] | None = None,
    out_folder: str | Path | None = None,
    pair_maker: Callable | None = None,
    num_images: int | None = None,
    source_max_edge: int | None = None,
    postprocess_max_edge: int | None = None,
    preprocess_oper: Callable[[np.ndarray], np.ndarray] = preprocess.preprocess_oper,
    postprocess_oper: Callable[[np.ndarray], np.ndarray] = postprocess.postprocess_oper,
    train_ratio: float | None = None,
    val_ratio: float | None = None,
    test_ratio: float | None = None,
    random_rotation: bool | None = None,
) -> Path:
    """Generate a standard dataset folder from source images."""
    if input_folders is None:
        input_folders = config.DATASET_INPUT_FOLDERS
    if out_folder is None:
        out_folder = config.DATASET_OUTPUT_FOLDER
    if pair_maker is None:
        pair_maker = _pair_maker_for_mode(config.DATASET_PAIR_MODE)
    if num_images is None:
        num_images = config.DATASET_NUM_IMAGES
    if source_max_edge is None:
        source_max_edge = config.DATASET_SOURCE_MAX_EDGE
    if postprocess_max_edge is None:
        postprocess_max_edge = config.DATASET_POSTPROCESS_MAX_EDGE
    if random_rotation is None:
        random_rotation = config.DATASET_RANDOM_ROTATION
    if not isinstance(random_rotation, bool):
        raise ValueError("random_rotation must be a boolean")
    seed = config.SEED
    split_ratios = _normalize_split_ratios(train_ratio, val_ratio, test_ratio)
    builtin_postprocess = postprocess_oper is postprocess.postprocess_oper
    if builtin_postprocess:
        augmentation_names, micro_settings = postprocess.validate_configuration()
    else:
        augmentation_names, micro_settings = None, None

    out = Path(out_folder)
    img_dir = out / dataset_format.IMAGE_DIR
    img_dir.mkdir(parents=True, exist_ok=True)

    images = preprocess.scan_images(input_folders)
    if not images:
        raise RuntimeError("No images found in input folders")

    rng = np.random.default_rng(seed)
    n_source = len(images)
    if num_images is not None and 0 < num_images < n_source:
        selected_indices = rng.choice(n_source, size=num_images, replace=False)
        images = [images[int(index)] for index in selected_indices]
        n_used = num_images
    else:
        n_used = len(images)

    lines: list[str] = []
    idx = 0
    n_skipped = 0
    for src in images:
        img = preprocess._imread(src)
        if img is None:
            print(f"[skip] cannot read: {src}")
            continue
        # Resize each source once before generating its pairs.
        img = preprocess.preprocess_pipeline(img, source_max_edge, preprocess_oper)
        for _ in range(config.DATASET_PAIRS_PER_IMAGE):
            pair_source = preprocess.random_rotate_image(img, rng) if random_rotation else img
            pair = pair_maker(pair_source, rng)
            if pair is None:
                n_skipped += 1
                continue
            img0, img1, H_adj = pair
            H_adj = np.asarray(H_adj, dtype=np.float64)

            # Rescale the homography after resizing each window.
            img0, s0 = postprocess.postprocess_image(img0, postprocess_max_edge)
            img1, s1 = postprocess.postprocess_image(img1, postprocess_max_edge)
            H_adj = np.asarray(_io.rescale_homography(H_adj, s0, s1), dtype=np.float64)
            img0, img1 = postprocess.postprocess_pipeline(
                img0, img1, postprocess_oper,
                rng=pair_rng(seed, idx // 2) if micro_settings is not None else None,
                dark_rng=(dark_pair_rng(seed, idx // 2)
                          if augmentation_names is not None and "dark" in augmentation_names
                          else None))
            name0 = f"{idx:06d}{config.DATASET_SAVE_EXT}"
            idx += 1
            name1 = f"{idx:06d}{config.DATASET_SAVE_EXT}"
            idx += 1
            if not (preprocess._imwrite(img_dir / name0, img0)
                    and preprocess._imwrite(img_dir / name1, img1)):
                n_skipped += 1
                continue
            h_str = " ".join(f"{x:.8f}" for x in H_adj.ravel())
            lines.append(f"images/{name0} images/{name1} {h_str}")

    if not lines:
        raise RuntimeError("No pairs generated")

    rng.shuffle(lines)
    n = len(lines)
    n_train, n_val, n_test = _allocate_split_counts(n, split_ratios)
    train_lines = lines[:n_train]
    val_lines = lines[n_train:n_train + n_val]
    test_lines = lines[n_train + n_val:]

    # Rewrite every split file to clear stale output.
    dataset_format.write_pair_lines(dataset_format.train_pairs_path(out), train_lines)
    dataset_format.write_pair_lines(dataset_format.val_pairs_path(out), val_lines)
    dataset_format.write_pair_lines(dataset_format.test_pairs_path(out), test_lines)

    info = {
        "input_folders": [str(Path(f)) for f in list(input_folders)],
        "num_images": n_used,
        "num_source_images": n_source,
        "num_pairs": len(lines),
        "train_pairs": len(train_lines),
        "val_pairs": len(val_lines),
        "test_pairs": len(test_lines),
        "split_ratios": {
            "train": split_ratios[0],
            "val": split_ratios[1],
            "test": split_ratios[2],
        },
        "seed": seed,
        "min_overlap_ratio": config.DATASET_MIN_OVERLAP_RATIO,
        "max_overlap_ratio": config.DATASET_MAX_OVERLAP_RATIO,
        "min_v_shift_ratio": config.DATASET_MIN_V_SHIFT_RATIO,
        "max_v_shift_ratio": config.DATASET_MAX_V_SHIFT_RATIO,
        "source_max_edge": source_max_edge,
        "random_rotation": random_rotation,
        "rotation_angles_degrees": [0, 90, 180, 270] if random_rotation else [0],
        "postprocess_max_edge": postprocess_max_edge,
        "pairs_per_image": config.DATASET_PAIRS_PER_IMAGE,
        "pair_mode": config.DATASET_PAIR_MODE,
        "pair_maker": getattr(pair_maker, "__name__", str(pair_maker)),
        "preprocess_oper": _callable_name(preprocess_oper),
        "postprocess_oper": _callable_name(postprocess_oper),
        "postprocess_augmentations": augmentation_names,
        "homography": {
            "patch_shape": list(config.DATASET_HOMOG_PATCH_SHAPE),
            "difficulty": config.DATASET_HOMOG_DIFFICULTY,
            "max_angle": config.DATASET_HOMOG_MAX_ANGLE,
            "translation": config.DATASET_HOMOG_TRANSLATION,
        },
    }
    if micro_settings is not None:
        info["micro"] = {
            "version": MICRO_VERSION,
            "config": asdict(micro_settings),
            "seed_scheme": "SeedSequence([seed, 0x4D494352, pair_index])",
            "pair_probability": "shared_gate",
        }
    if augmentation_names is not None and "dark" in augmentation_names:
        info["dark"] = {
            "probability": config.POSTPROCESS_DARK_PROBABILITY,
            "seed_scheme": f"SeedSequence([seed, {DARK_RNG_MARKER}, pair_index])",
            "pair_probability": "independent_per_view",
        }
    (out / dataset_format.INFO_FILE).write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] {len(train_lines)} train / {len(val_lines)} val / "
          f"{len(test_lines)} test pairs -> {out}")
    if n_skipped:
        print(f"[warn] {n_skipped} pairs skipped (window too small / write failed)")
    return out


def make_dataset(
    input_folders: list[str | Path] | None = None,
    output_folder: str | Path | None = None,
    pair_mode: str | None = None,
    num_images: int | None = None,
    pairs_per_image: int | None = None,
    source_max_edge: int | None = None,
    postprocess_max_edge: int | None = None,
    preprocess_oper: Callable[[np.ndarray], np.ndarray] = preprocess.preprocess_oper,
    postprocess_oper: Callable[[np.ndarray], np.ndarray] = postprocess.postprocess_oper,
    train_ratio: float | None = None,
    val_ratio: float | None = None,
    test_ratio: float | None = None,
    random_rotation: bool | None = None,
    **overrides: Any,
) -> Path:
    """Generate a dataset using configured defaults and explicit overrides."""
    blocked_seed_overrides = [key for key in ("SEED", "DATASET_SEED") if key in overrides]
    if blocked_seed_overrides:
        raise ValueError("Set the shared random seed in microglue/config.yaml")

    # Reject unknown configuration keys before changing shared settings.
    unknown = [k for k in overrides if not hasattr(config, k)]
    if unknown:
        raise ValueError(
            f"Unknown config override keys: {unknown}; "
            "see DEFAULTS in microglue/config.py for available keys.")

    # Restore shared configuration values after this call.
    keys = [
        "DATASET_INPUT_FOLDERS", "DATASET_OUTPUT_FOLDER", "DATASET_PAIR_MODE",
        "DATASET_NUM_IMAGES", "DATASET_PAIRS_PER_IMAGE", "DATASET_SOURCE_MAX_EDGE",
        "DATASET_POSTPROCESS_MAX_EDGE",
    ] + [k for k in overrides if hasattr(config, k)]
    saved = {k: getattr(config, k) for k in keys}
    try:
        if input_folders is not None:
            config.DATASET_INPUT_FOLDERS = list(input_folders)
        if output_folder is not None:
            config.DATASET_OUTPUT_FOLDER = str(output_folder)
        if pair_mode is not None:
            config.DATASET_PAIR_MODE = str(pair_mode)
        if num_images is not None:
            config.DATASET_NUM_IMAGES = num_images
        if pairs_per_image is not None:
            config.DATASET_PAIRS_PER_IMAGE = int(pairs_per_image)
        if source_max_edge is not None:
            config.DATASET_SOURCE_MAX_EDGE = source_max_edge
        if postprocess_max_edge is not None:
            config.DATASET_POSTPROCESS_MAX_EDGE = postprocess_max_edge
        for k, v in overrides.items():
            setattr(config, k, v)

        pair_maker = _pair_maker_for_mode(config.DATASET_PAIR_MODE)
        return generate_standard_folder(
            input_folders=config.DATASET_INPUT_FOLDERS,
            out_folder=config.DATASET_OUTPUT_FOLDER,
            pair_maker=pair_maker,
            num_images=config.DATASET_NUM_IMAGES,
            source_max_edge=config.DATASET_SOURCE_MAX_EDGE,
            postprocess_max_edge=config.DATASET_POSTPROCESS_MAX_EDGE,
            preprocess_oper=preprocess_oper,
            postprocess_oper=postprocess_oper,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_rotation=random_rotation,
        )
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
