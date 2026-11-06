# -*- coding: utf-8 -*-


from pathlib import Path

import cv2
import numpy as np
import torch

from microglue import config, io


MAX_EDGE = 1024

OUTPUT_DIR = "infer_output"

KP_COLOR = (0, 255, 0)

MAX_LINES = 500


def load_and_resize(path: Path | str,
                    max_edge: int | None = MAX_EDGE) -> tuple[np.ndarray, torch.Tensor]:
    """Read an image and resize its longest edge to the configured limit."""
    p = Path(path)
    # Reject empty paths before Path("") resolves to the working directory.

    if not p.is_file():
        raise FileNotFoundError(
            f"读不到图像: {str(path)!r}（解析为 {p.resolve()}）。"
            f"空字符串会被当成当前目录，请给真实文件路径。"
        )
    img = io.imread(path)
    if img is None:
        raise FileNotFoundError(f"读不到图像: {path}")
    img = io.resize_to_max_edge(img, max_edge)[0]
    size = torch.tensor([img.shape[1], img.shape[0]], dtype=torch.float32)
    return img, size


@torch.no_grad()
def extract_features(extractor: torch.nn.Module,
                     img: np.ndarray,
                     size: torch.Tensor) -> dict[str, torch.Tensor]:
    """Extract keypoints and descriptors from one image."""
    # Use the declared device because OpenCV SIFT has no parameters.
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
    data = {
        "keypoints0": feats0["keypoints"].to(device),
        "keypoints1": feats1["keypoints"].to(device),
        "descriptors0": feats0["descriptors"].to(device),
        "descriptors1": feats1["descriptors"].to(device),
        "view0": {"image_size": feats0["image_size"][None].to(device)},
        "view1": {"image_size": feats1["image_size"][None].to(device)},
    }
    # LightGlue with SIFT requires keypoint scales and orientations.

    needs_scale_ori = bool(getattr(getattr(matcher, "conf", None),
                                   "add_scale_ori", False))
    for side, feats in ((0, feats0), (1, feats1)):
        has = "scales" in feats and "oris" in feats
        if needs_scale_ori and not has:
            raise ValueError(
                f"该 LightGlue 的 add_scale_ori=True，但 feats{side} 里没有 "
                f"scales/oris。请确认检测头返回了尺度与方向。")
        if has:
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


def draw_keypoints(img: np.ndarray,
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


def draw_matches(img0: np.ndarray, img1: np.ndarray,
                 pts0: np.ndarray, pts1: np.ndarray,
                 max_lines: int = MAX_LINES) -> np.ndarray:
    """Draw matched image pairs with colored correspondence lines."""
    h0, w0 = img0.shape[:2]
    h1, w1 = img1.shape[:2]
    canvas = np.zeros((max(h0, h1), w0 + w1, 3), dtype=np.uint8)
    canvas[:h0, :w0] = img0
    canvas[:h1, w0:w0 + w1] = img1
    rng = np.random.default_rng(config.SEED)
    for p0, p1 in zip(pts0[:max_lines], pts1[:max_lines]):
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        a = (int(round(p0[0])), int(round(p0[1])))
        b = (int(round(p1[0])) + w0, int(round(p1[1])))
        cv2.circle(canvas, a, 2, KP_COLOR, -1)
        cv2.circle(canvas, b, 2, KP_COLOR, -1)
        cv2.line(canvas, a, b, color, 1)
    return canvas


def _imwrite(path: Path | str, img: np.ndarray) -> bool:
    """Encode and write an image to a path."""
    return io.imwrite(path, img)
