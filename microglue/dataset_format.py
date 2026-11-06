# -*- coding: utf-8 -*-

# Pair-list rows store relative image paths and a row-major homography.


# The homography maps points as p1 = H @ p0.


from pathlib import Path

import numpy as np


IMAGE_DIR = "images"
TRAIN_PAIRS_FILE = "train_pairs.txt"
VAL_PAIRS_FILE = "val_pairs.txt"
TEST_PAIRS_FILE = "test_pairs.txt"
INFO_FILE = "info.json"


H_PRECISION = 8


def train_pairs_path(folder: Path | str) -> Path:
    """Return the training pair-list path for a dataset folder."""
    return Path(folder) / TRAIN_PAIRS_FILE


def val_pairs_path(folder: Path | str) -> Path:
    """Return the validation pair-list path for a dataset folder."""
    return Path(folder) / VAL_PAIRS_FILE


def test_pairs_path(folder: Path | str) -> Path:
    """Return the test pair-list path for a dataset folder."""
    return Path(folder) / TEST_PAIRS_FILE


def image_dir_path(folder: Path | str) -> Path:
    """Return the image directory path for a dataset folder."""
    return Path(folder) / IMAGE_DIR


def parse_pair_line(line: str) -> tuple[str, str, np.ndarray] | None:
    """Parse image paths and a homography from one pair-list row."""
    parts = line.split()
    if len(parts) < 11:
        return None
    img0, img1 = parts[0], parts[1]
    H = np.array([float(x) for x in parts[2:11]], dtype=np.float32).reshape(3, 3)
    return img0, img1, H


def format_pair_line(img0: str, img1: str, H: np.ndarray) -> str:
    """Format image paths and a homography as one pair-list row."""
    h_str = " ".join(f"{x:.{H_PRECISION}f}" for x in np.asarray(H).ravel())
    return f"{img0} {img1} {h_str}"


def read_pair_lines(path: Path | str) -> list[str]:
    """Read nonempty rows from a pair-list file."""
    path = Path(path)
    if not path.exists():
        return []
    return [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_pair_lines(path: Path | str, lines: list[str]) -> None:
    """Write pair-list rows to a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_pairs(folder: Path | str,
               name: str = TRAIN_PAIRS_FILE) -> list[tuple[Path, Path, np.ndarray]]:
    """Load pair rows with resolved image paths and homographies."""
    folder = Path(folder)
    path = folder / name
    if not path.exists():
        raise FileNotFoundError(f"Pair file does not exist: {path}")
    pairs: list[tuple[Path, Path, np.ndarray]] = []
    for line in read_pair_lines(path):
        parsed = parse_pair_line(line)
        if parsed is None:
            continue
        img0, img1, H = parsed
        pairs.append((folder / img0, folder / img1, H))
    return pairs
