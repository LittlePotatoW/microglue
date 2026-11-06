# -*- coding: utf-8 -*-


from pathlib import Path

import cv2
import numpy as np


def imread(path: Path | str) -> np.ndarray | None:
    """Read a BGR image from a path, returning None when decoding fails."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path: Path | str, img: np.ndarray) -> bool:
    """Encode and write an image to a path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def _interp_for(scale: float) -> int:
    """Choose an interpolation method for the resize direction."""
    return cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR


def resize_by_scale(
    img: np.ndarray,
    scale: float | tuple[float, float],
) -> tuple[np.ndarray, tuple[float, float]]:
    """Resize an image by separate horizontal and vertical scales."""
    if np.isscalar(scale):
        sx = sy = float(scale)
    else:
        sx, sy = float(scale[0]), float(scale[1])
    h, w = img.shape[:2]
    if sx == 1.0 and sy == 1.0:
        return img, (1.0, 1.0)
    nw = max(1, int(round(w * sx)))
    nh = max(1, int(round(h * sy)))
    out = cv2.resize(img, (nw, nh), interpolation=_interp_for(min(sx, sy)))
    return out, (nw / float(w), nh / float(h))


def resize_to_max_edge(
    img: np.ndarray,
    max_edge: int | None,
    *,
    allow_upscale: bool = False,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Resize an image so its longest edge does not exceed the limit."""
    if max_edge is None:
        return img, (1.0, 1.0)
    h, w = img.shape[:2]
    s = float(max_edge) / float(max(h, w))
    if s >= 1.0 and not allow_upscale:
        return img, (1.0, 1.0)
    return resize_by_scale(img, s)


def resize_pair_to_max_edge(
    img0: np.ndarray,
    img1: np.ndarray,
    max_edge: int | None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], tuple[float, float]]:
    """Resize both images by one nominal factor and return their actual scales."""
    if max_edge is None:
        return img0, img1, (1.0, 1.0), (1.0, 1.0)
    if isinstance(max_edge, bool) or int(max_edge) != max_edge or max_edge <= 0:
        raise ValueError("max_edge must be a positive integer or None")
    longest = max(*img0.shape[:2], *img1.shape[:2])
    scale = min(1.0, max_edge / float(longest))
    img0, scale0 = resize_by_scale(img0, scale)
    img1, scale1 = resize_by_scale(img1, scale)
    return img0, img1, scale0, scale1


def scale_matrix(scale: float | tuple[float, float]) -> np.ndarray:
    """Build a homogeneous scale matrix from scalar or axis scales."""
    if np.isscalar(scale):
        sx = sy = float(scale)
    else:
        sx, sy = float(scale[0]), float(scale[1])
    return np.array([[sx, 0.0, 0.0],
                     [0.0, sy, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def rescale_homography(
    H: np.ndarray,
    scale0: float | tuple[float, float],
    scale1: float | tuple[float, float],
) -> np.ndarray:
    """Convert a homography between the original and resized image coordinates."""
    H = np.asarray(H)
    S0, S1 = scale_matrix(scale0), scale_matrix(scale1)
    if np.allclose(S0, np.eye(3)) and np.allclose(S1, np.eye(3)):
        return H
    out = S1 @ H.astype(np.float64, copy=False) @ np.linalg.inv(S0)
    return out.astype(H.dtype, copy=False) if H.dtype.kind == "f" else out
