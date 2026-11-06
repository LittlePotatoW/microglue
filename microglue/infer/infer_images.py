# -*- coding: utf-8 -*-


import json
from pathlib import Path

import numpy as np
import torch

from microglue import config, models, io
from microglue.infer import matching, stitch

_DEFAULT = object()


def infer_images(
    image0_path: str | Path,
    image1_path: str | Path,
    lg_weights_path: str | Path | None = None,
    features: str | None = None,
    head_weights_path: str | Path | None = None,
    max_edge: int | None | object = _DEFAULT,
    out_dir: str | Path | None = None,
    bin_size: float | None = None,
    min_matches: int | None = None,
) -> dict:
    """Match two images, estimate their translation, and return result paths."""
    name = config.resolve_features(features)
    if lg_weights_path is None:
        lg_weights_path = config.lg_weights_path(name)
    if head_weights_path is None:
        head_weights_path = config.head_weights_path(name)
    if max_edge is _DEFAULT:
        max_edge = config.EVAL_MAX_EDGE
    if bin_size is None:
        bin_size = config.EVAL_BIN_SIZE
    if min_matches is None:
        min_matches = config.EVAL_MIN_MATCHES
    if not np.isfinite(bin_size) or bin_size <= 0:
        raise ValueError("bin_size 必须是有限的正数")
    if isinstance(min_matches, bool) or int(min_matches) != min_matches or min_matches < 1:
        raise ValueError("min_matches 必须是正整数")
    if out_dir is None:
        out_dir = matching.OUTPUT_DIR

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    extractor = models.build_extractor(name, head_weights_path)
    matcher = models.build_lightglue(features=name, weights_path=lg_weights_path)
    extractor.eval()
    matcher.eval()
    extractor.to(config.DEVICE)
    matcher.to(config.DEVICE)
    print(f"[load] features={name}")

    original0, _ = matching.load_and_resize(image0_path, None)
    original1, _ = matching.load_and_resize(image1_path, None)
    img0, img1, scale0, scale1 = io.resize_pair_to_max_edge(
        original0, original1, max_edge
    )
    size0 = torch.tensor([img0.shape[1], img0.shape[0]], dtype=torch.float32)
    size1 = torch.tensor([img1.shape[1], img1.shape[0]], dtype=torch.float32)
    print(f"[load] img0 {img0.shape[1]}x{img0.shape[0]}"
          f" | img1 {img1.shape[1]}x{img1.shape[0]}")

    feats0 = matching.extract_features(extractor, img0, size0)
    feats1 = matching.extract_features(extractor, img1, size1)
    n_kp0 = int(feats0["keypoints"].shape[1])
    n_kp1 = int(feats1["keypoints"].shape[1])
    print(f"[feat] keypoints0 {n_kp0} | keypoints1 {n_kp1}")

    path_kp0 = out / "keypoints0.png"
    path_kp1 = out / "keypoints1.png"
    io.imwrite(path_kp0, matching.draw_keypoints(img0, feats0["keypoints"]))
    io.imwrite(path_kp1, matching.draw_keypoints(img1, feats1["keypoints"]))

    pred = matching.match_pair(matcher, feats0, feats1)
    pts0, pts1, n_matches = matching.get_matches(feats0, feats1, pred)
    print(f"[match] matches {n_matches}")
    path_match = out / "matches.png"
    io.imwrite(path_match, matching.draw_matches(img0, img1, pts0, pts1))

    translation = None
    path_stitch = None
    original_pts0 = pts0 / np.asarray(scale0)
    original_pts1 = pts1 / np.asarray(scale1)
    translation = stitch.estimate_translation(
        original_pts0, original_pts1,
        bin_size=bin_size, min_matches=min_matches,
    )
    if translation is not None:
        dx, dy = translation
        path_stitch = out / "stitched.png"
        io.imwrite(
            path_stitch,
            stitch.stitch_translation(
                img0, img1, dx * scale0[0], dy * scale0[1]
            ),
        )
        print(f"[stitch] 原图像素 dx={dx:.1f} dy={dy:.1f}")

    summary = {
        "image0": str(image0_path),
        "image1": str(image1_path),
        "features": name,
        "lg_weights": str(lg_weights_path),
        "head_weights": str(head_weights_path) if head_weights_path else None,
        "size0": [img0.shape[1], img0.shape[0]],
        "size1": [img1.shape[1], img1.shape[0]],
        "original_size0": [original0.shape[1], original0.shape[0]],
        "original_size1": [original1.shape[1], original1.shape[0]],
        "keypoints0": n_kp0,
        "keypoints1": n_kp1,
        "matches": n_matches,
        "translation": list(translation) if translation is not None else None,
        "outputs": {
            "keypoints0": str(path_kp0),
            "keypoints1": str(path_kp1),
            "matches": str(path_match),
            "stitched": str(path_stitch) if path_stitch is not None else None,
        },
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] outputs -> {out}")
    return summary
