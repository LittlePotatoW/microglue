# -*- coding: utf-8 -*-


import numpy as np
from microglue.translation import estimate_translation


def _blend_weights(overlap_w: int, overlap_h: int,
                   dx: int, dy: int) -> np.ndarray:
    """Build linear blending weights for the overlapping image region."""
    if abs(dx) >= abs(dy):
        t = np.linspace(0, 1, overlap_w, dtype=np.float32)[None, :, None]
        wA = (1.0 - t) if dx >= 0 else t
    else:
        t = np.linspace(0, 1, overlap_h, dtype=np.float32)[:, None, None]
        wA = (1.0 - t) if dy >= 0 else t
    return wA


def stitch_translation(img0: np.ndarray, img1: np.ndarray,
                       dx: float, dy: float) -> np.ndarray:
    """Blend two images placed at a relative translation."""
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    dx, dy = int(round(dx)), int(round(dy))

    off_x = min(0, dx)
    off_y = min(0, dy)
    canvas_w = max(w0, dx + w1) - off_x
    canvas_h = max(h0, dy + h1) - off_y
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)

    x0, y0 = -off_x, -off_y
    x1, y1 = dx - off_x, dy - off_y
    canvas[y0:y0 + h0, x0:x0 + w0] = img0.astype(np.float32)
    canvas[y1:y1 + h1, x1:x1 + w1] = img1.astype(np.float32)

    ox0, oy0 = max(0, dx), max(0, dy)
    ox1, oy1 = min(w0, dx + w1), min(h0, dy + h1)
    if ox1 > ox0 and oy1 > oy0:
        a = img0[oy0:oy1, ox0:ox1].astype(np.float32)
        b = img1[oy0 - dy:oy1 - dy, ox0 - dx:ox1 - dx].astype(np.float32)
        wA = _blend_weights(ox1 - ox0, oy1 - oy0, dx, dy)
        fused = (wA * a + (1.0 - wA) * b).astype(np.uint8)
        cx0, cy0 = ox0 - off_x, oy0 - off_y
        canvas[cy0:cy0 + (oy1 - oy0), cx0:cx0 + (ox1 - ox0)] = fused.astype(np.float32)

    return canvas.astype(np.uint8)
