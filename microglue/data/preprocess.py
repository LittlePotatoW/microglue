# -*- coding: utf-8 -*-


from pathlib import Path
from typing import Callable

import numpy as np

from microglue import config
from microglue import io as _u_io

# Supported image suffixes.
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def scan_images(folders: list[str | Path]) -> list[Path]:
    """Recursively collect supported images from one or more folders."""
    images: list[Path] = []
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            print(f"[skip] Invalid folder: {folder}")
            continue
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                images.append(p)
    return sorted(images, key=lambda p: str(p).lower())


def _imread(path: Path | str) -> np.ndarray | None:
    """Read an image from a path that may contain non-ASCII characters."""
    return _u_io.imread(path)


def _imwrite(path: Path | str, img: np.ndarray) -> bool:
    """Write an image to a path that may contain non-ASCII characters."""
    return _u_io.imwrite(path, img)


def preprocess_image(img: np.ndarray,
                     max_edge: int | None = None) -> np.ndarray:
    """Resize a source image to the configured longest edge."""
    if max_edge is None:
        max_edge = config.DATASET_SOURCE_MAX_EDGE
    if max_edge is None:
        return img
    return _u_io.resize_to_max_edge(img, max_edge, allow_upscale=True)[0]


def preprocess_oper(img: np.ndarray) -> np.ndarray:
    """Return the source image unchanged."""
    return img


def random_rotate_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotate an image by a uniformly sampled multiple of 90 degrees."""
    return np.ascontiguousarray(np.rot90(img, k=int(rng.integers(0, 4))))


def preprocess_pipeline(img: np.ndarray,
                        max_edge: int | None = None,
                        preprocess_oper: Callable[[np.ndarray], np.ndarray] = preprocess_oper
                        ) -> np.ndarray:
    """Resize the image and then apply the preprocessing operator."""
    img = preprocess_image(img, max_edge)
    out = preprocess_oper(img)
    name = getattr(preprocess_oper, "__name__", repr(preprocess_oper))
    if not isinstance(out, np.ndarray):
        raise ValueError(f"Preprocessing operator {name} must return np.ndarray, got {type(out).__name__}")
    if out.shape != img.shape:
        raise ValueError(
            f"Preprocessing operator {name} changed image shape {img.shape} -> {out.shape}; "
            "geometric transforms are not allowed")
    if out.dtype != img.dtype:
        raise ValueError(
            f"Preprocessing operator {name} changed dtype {img.dtype} -> {out.dtype}; "
            "operators must return uint8 images (convert floating-point data back if needed)")
    return out
