# -*- coding: utf-8 -*-


from pathlib import Path

import cv2
import numpy as np
import torch

from microglue import config, io as _lg_io
from microglue.translation import estimate_translation

MAX_EDGE = 1024
KP_COLOR = (0, 255, 0)
MAX_LINES = 500


def _imread(path: Path | str) -> np.ndarray | None:
    """Read an image from a path that may contain non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _imwrite(path: Path | str, img: np.ndarray) -> bool:
    """Write an image to a path that may contain non-ASCII characters."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))
    return ok


def load_and_resize(path: Path | str,
                    max_edge: int | None = MAX_EDGE) -> tuple[np.ndarray, torch.Tensor]:
    """Read an image and resize its longest edge to the configured limit."""
    p = Path(path)
    # Reject empty paths before Path("") resolves to the working directory.

    if not p.is_file():
        raise FileNotFoundError(
            f"Cannot read image: {str(path)!r} (resolved to {p.resolve()}). "
            f"An empty string resolves to the current directory; provide a valid image path "
            "or pass None to use a validation pair."
        )
    img = _imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = _lg_io.resize_to_max_edge(img, max_edge)[0]
    size = torch.tensor([img.shape[1], img.shape[0]], dtype=torch.float32)
    return img, size


@torch.no_grad()
def extract_features(extractor: torch.nn.Module,
                     img: np.ndarray,
                     size: torch.Tensor) -> dict[str, torch.Tensor]:
    # Use the declared device because OpenCV SIFT has no parameters.
    """Extract keypoints and descriptors from one image."""
    device = extractor.device
    rgb = img[..., ::-1].astype(np.float32) / 255.0
    t = torch.from_numpy(rgb.transpose(2, 0, 1))[None].to(device)
    feats = extractor({"image": t})
    feats["image_size"] = size
    return feats


def match_pair(matcher: torch.nn.Module,
               feats0: dict[str, torch.Tensor],
               feats1: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Run LightGlue on the feature outputs from two images."""
    device = next(matcher.parameters()).device
    size0 = feats0["image_size"][None].to(device)
    size1 = feats1["image_size"][None].to(device)
    data = {
        "keypoints0": feats0["keypoints"].to(device),
        "keypoints1": feats1["keypoints"].to(device),
        "descriptors0": feats0["descriptors"].to(device),
        "descriptors1": feats1["descriptors"].to(device),
        "view0": {"image_size": size0},
        "view1": {"image_size": size1},
    }
    # LightGlue with SIFT requires keypoint scales and orientations.
    for side, feats in ((0, feats0), (1, feats1)):
        if "scales" in feats and "oris" in feats:
            data[f"scales{side}"] = feats["scales"].to(device)
            data[f"oris{side}"] = feats["oris"].to(device)
    with torch.no_grad():
        pred = matcher(data)
    return pred


def get_matches(feats0: dict[str, torch.Tensor],
                feats1: dict[str, torch.Tensor],
                pred: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray, int]:
    """Extract matched point coordinates and their count from a prediction."""
    m0 = pred["matches0"][0]
    valid = m0 > -1
    idx0 = torch.nonzero(valid).squeeze(-1)
    idx1 = m0[valid].clamp(min=0)
    kp0 = feats0["keypoints"][0].to(m0.device)
    kp1 = feats1["keypoints"][0].to(m0.device)
    pts0 = kp0[idx0].cpu().numpy()
    pts1 = kp1[idx1].cpu().numpy()
    return pts0, pts1, int(len(idx0))


def draw_matches(img0: np.ndarray, img1: np.ndarray,
                 pts0: np.ndarray, pts1: np.ndarray,
                 max_lines: int = MAX_LINES) -> np.ndarray:
    """Draw matched image pairs with colored correspondence lines."""
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0:w0 + w1] = img1
    seed = int(getattr(config, "SEED", getattr(config, "DATASET_SEED", 0)))
    rng = np.random.default_rng(seed)
    for p0, p1 in zip(pts0[:max_lines], pts1[:max_lines]):
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        a = (int(round(p0[0])), int(round(p0[1])))
        b = (int(round(p1[0])) + w0, int(round(p1[1])))
        cv2.circle(canvas, a, 2, KP_COLOR, -1)
        cv2.circle(canvas, b, 2, KP_COLOR, -1)
        cv2.line(canvas, a, b, color, 1)
    return canvas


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


def run_pair(extractor: torch.nn.Module, matcher: torch.nn.Module,
             img0_path: Path | str, img1_path: Path | str,
             out_dir: Path | str,
             max_edge: int | None = MAX_EDGE,
             save_keypoints: bool = True,
             bin_size: float | None = None,
             min_matches: int | None = None) -> dict:
    """Match, stitch, and save visualizations for one image pair."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    extractor.eval()
    matcher.eval()

    if bin_size is None:
        bin_size = config.EVAL_BIN_SIZE
    if min_matches is None:
        min_matches = config.EVAL_MIN_MATCHES
    original0, _ = load_and_resize(img0_path, None)
    original1, _ = load_and_resize(img1_path, None)
    img0, img1, scale0, scale1 = _lg_io.resize_pair_to_max_edge(
        original0, original1, max_edge
    )
    size0 = torch.tensor([img0.shape[1], img0.shape[0]], dtype=torch.float32)
    size1 = torch.tensor([img1.shape[1], img1.shape[0]], dtype=torch.float32)
    feats0 = extract_features(extractor, img0, size0)
    feats1 = extract_features(extractor, img1, size1)
    n_kp0 = int(feats0["keypoints"].shape[1])
    n_kp1 = int(feats1["keypoints"].shape[1])

    if save_keypoints:
        _imwrite(out / "keypoints0.png", _draw_keypoints(img0, feats0["keypoints"]))
        _imwrite(out / "keypoints1.png", _draw_keypoints(img1, feats1["keypoints"]))

    pred = match_pair(matcher, feats0, feats1)
    pts0, pts1, n_matches = get_matches(feats0, feats1, pred)
    _imwrite(out / "matches.png", draw_matches(img0, img1, pts0, pts1))

    translation = estimate_translation(
        pts0 / np.asarray(scale0), pts1 / np.asarray(scale1),
        bin_size=bin_size, min_matches=min_matches,
    )
    stitched_path = None
    if translation is not None:
        dx, dy = translation
        _imwrite(
            out / "stitched.png",
            stitch_translation(img0, img1, dx * scale0[0], dy * scale0[1]),
        )
        stitched_path = str(out / "stitched.png")

    return {
        "img0": str(img0_path), "img1": str(img1_path),
        "keypoints0": n_kp0, "keypoints1": n_kp1,
        "matches": n_matches,
        "translation": list(translation) if translation is not None else None,
        "matches_path": str(out / "matches.png"),
        "stitched_path": stitched_path,
    }


def _draw_keypoints(img: np.ndarray,
                    keypoints: torch.Tensor | np.ndarray) -> np.ndarray:
    """Draw detected keypoints on an image."""
    out = img.copy()
    if isinstance(keypoints, torch.Tensor):
        kps = keypoints[0].cpu().numpy()
    else:
        kps = keypoints
    for x, y in kps.astype(int):
        cv2.circle(out, (int(x), int(y)), 2, KP_COLOR, -1)
    return out


def sample_val_pair(val_pairs: list,
                    rng: np.random.Generator | None = None) -> tuple[Path, Path]:
    """Select and load a validation pair for visualization."""
    if not val_pairs:
        raise RuntimeError("The validation set is empty; cannot sample a pair")
    if rng is None:
        seed = int(getattr(config, "SEED", getattr(config, "DATASET_SEED", 0)))
        rng = np.random.default_rng(seed)
    idx = int(rng.integers(0, len(val_pairs)))
    img0, img1, _ = val_pairs[idx]
    return Path(img0), Path(img1)
