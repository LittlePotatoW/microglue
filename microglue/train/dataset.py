# -*- coding: utf-8 -*-


import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Iterator

# Add the repository root so bundled GlueFactory modules can be imported.
_GLUE_FACTORY = Path(__file__).resolve().parents[2]
if str(_GLUE_FACTORY) not in sys.path:
    sys.path.insert(0, str(_GLUE_FACTORY))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from microglue import config, dataset_format
from microglue import io as _io

from gluefactory.geometry.gt_generation import gt_matches_from_homography


# Increment this version when the cache schema or layout changes.


_CACHE_VERSION = 3


_CACHE_ROOT = "feature_cache"


def _feature_conf_hash(extractor: torch.nn.Module,
                       features: str | None = None) -> str:
    """Hash the extractor configuration and weight identity."""
    conf = getattr(extractor, "conf", None)
    conf_str = str(conf) if conf is not None else ""
    weights = ""
    if conf is not None:
        if hasattr(conf, "get"):
            weights = conf.get("weights", "") or ""
        else:
            weights = getattr(conf, "weights", "") or ""

    # Include a timestamp only when an extractor weight file exists.


    weights_mtime = ""
    if weights:
        try:
            w = Path(weights)
            if w.is_file():
                weights_mtime = str(w.stat().st_mtime_ns)
        except OSError:
            pass

    payload = json.dumps(
        {"version": _CACHE_VERSION, "features": features,
         "conf": conf_str, "weights_mtime": weights_mtime},
        ensure_ascii=True, sort_keys=True,
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:8]


def feature_cache_dir(dataset_folder: Path | str,
                      extractor: torch.nn.Module,
                      features: str | None = None) -> Path:
    """Return the feature-cache directory for a dataset and extractor."""
    name = config.resolve_features(features)
    return (Path(dataset_folder) / _CACHE_ROOT
            / f"{name}_{_feature_conf_hash(extractor, name)}")


def clear_feature_cache(dataset_folder: Path | str | None = None) -> dict:
    """Remove the feature cache for one dataset or all datasets."""
    if dataset_folder is None:
        dataset_folder = config.DATASET_FOLDER
    root = Path(dataset_folder) / _CACHE_ROOT

    n_files = 0
    n_bytes = 0
    if root.is_dir():
        for p in root.rglob("*"):
            if p.is_file():
                n_files += 1
                try:
                    n_bytes += p.stat().st_size
                except OSError:
                    pass
        shutil.rmtree(root)
        print(f"[cache] Removed {root} ({n_files} files, "
              f"{n_bytes / 1024 / 1024:.1f} MB)")
    else:
        print(f"[cache] Nothing to clean; {root} does not exist")
    return {"path": str(root), "n_files": n_files, "freed_bytes": n_bytes}


def _read_image(path: Path | str) -> np.ndarray:
    """Read an image as RGB float values in the range zero to one."""
    img = _io.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img[..., ::-1].astype(np.float32) / 255.0


def _size_tensor(img: np.ndarray) -> torch.Tensor:
    """Return an image size tensor in width-height order."""
    return torch.tensor([img.shape[1], img.shape[0]], dtype=torch.float32)


# Maximum number of samples to skip when keypoints are degenerate.
_MAX_RETRY = 16


class PairDataset(Dataset):
    """Build cached features and ground truth for image-pair training."""

    def __init__(self, pairs: list[tuple[Path, Path, np.ndarray]],
                 extractor: torch.nn.Module,
                 pos_th: float | None = None,
                 neg_th: float | None = None,
                 features: str | None = None) -> None:
        """Initialize the pair dataset and its feature cache settings."""
        if pos_th is None:
            pos_th = config.POS_TH
        if neg_th is None:
            neg_th = config.NEG_TH
        self.pairs = pairs
        self.extractor = extractor
        self.features = config.resolve_features(features)
        self.pos_th = pos_th
        self.neg_th = neg_th
        self.use_cache = config.USE_FEATURE_CACHE
        # LightGlue with SIFT requires keypoint scales and orientations.

        from gluefactory.models.matchers.lightglue import add_scale_ori_for
        self.needs_scale_ori = add_scale_ori_for(self.features)
        # Compute the feature-cache directory once per dataset and extractor.

        self._conf_hash = _feature_conf_hash(extractor, self.features)

    def __len__(self) -> int:
        """Return the number of image pairs."""
        return len(self.pairs)

    def _cache_path_for(self, img_path: Path | str) -> Path:
        """Return the feature-cache path for one image."""
        dataset_folder = Path(img_path).resolve().parent.parent
        cache_dir = dataset_folder / _CACHE_ROOT / f"{self.features}_{self._conf_hash}"
        return cache_dir / f"{Path(img_path).name}.npz"

    def cache_dir(self) -> Path | None:
        """Return the active feature-cache directory or None."""
        if not self.use_cache or not self.pairs:
            return None
        return self._cache_path_for(self.pairs[0][0]).parent

    @torch.no_grad()
    def _features(self, img_path: Path | str) -> dict[str, torch.Tensor]:
        """Load cached features or extract and cache them."""
        path: Path | None = None
        if self.use_cache:
            path = self._cache_path_for(img_path)
            if path.exists():
                z = np.load(path)
                out = {"keypoints": torch.from_numpy(z["keypoints"]),
                       "descriptors": torch.from_numpy(z["descriptors"]),
                       "image_size": torch.from_numpy(z["image_size"])}
                if "scales" in z.files:
                    out["scales"] = torch.from_numpy(z["scales"])
                    out["oris"] = torch.from_numpy(z["oris"])
                return out

        img = _read_image(img_path)
        size = _size_tensor(img)

        device = self.extractor.device
        t = torch.from_numpy(img.transpose(2, 0, 1))[None].to(device)
        # Process each image separately so SIFT does not receive padded image sizes.

        feats = self.extractor({"image": t})
        out = {"keypoints": feats["keypoints"][0],
               "descriptors": feats["descriptors"][0],
               "image_size": size}
        if "scales" in feats and "oris" in feats:
            out["scales"] = feats["scales"][0]
            out["oris"] = feats["oris"][0]

        if self.use_cache and path is not None:
            try:
                cache_dir = path.parent
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache_dir / f"{path.name}.tmp.npz"
                payload = {k: v.cpu().numpy() for k, v in out.items()}
                np.savez(tmp, **payload)
                tmp.replace(path)
            except OSError:
                pass
        return {k: (v.cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in out.items()}

    @torch.no_grad()
    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return a valid training sample for the requested index."""
        n = len(self.pairs)
        for attempt in range(_MAX_RETRY):
            sample = self._build((idx + attempt) % n)
            if sample is not None:
                return sample
        raise RuntimeError(
            f"All {_MAX_RETRY} consecutive samples were degenerate (an image had no keypoints). "
            f"Starting index: {idx}; feature extractor: {self.features}. "
            f"Check for blank or low-texture tiles, or lower "
            f"model.heads.{self.features}.detection_threshold in config.yaml."
        )

    @torch.no_grad()
    def _build(self, idx: int) -> dict[str, Any] | None:
        """Build features and ground truth for one image pair."""
        img0_path, img1_path, H = self.pairs[idx]

        f0 = self._features(img0_path)
        f1 = self._features(img1_path)
        kp0, kp1 = f0["keypoints"], f1["keypoints"]
        if len(kp0) == 0 or len(kp1) == 0:
            return None

        gt = gt_matches_from_homography(
            kp0[None], kp1[None],
            torch.from_numpy(H)[None].to(kp0.device),
            pos_th=self.pos_th, neg_th=self.neg_th,
        )
        assert isinstance(gt, dict)

        sample = {
            "view0": {"image_size": f0["image_size"]},
            "view1": {"image_size": f1["image_size"]},
            "keypoints0": kp0,
            "keypoints1": kp1,
            "descriptors0": f0["descriptors"],
            "descriptors1": f1["descriptors"],
            "gt_matches0": gt["matches0"][0],
            "gt_matches1": gt["matches1"][0],
            "gt_assignment": gt["assignment"][0],
            "H_0to1": torch.from_numpy(H),
        }

        # Preserve keypoint scales and orientations for SIFT.
        if self.needs_scale_ori:
            for side, f in ((0, f0), (1, f1)):
                if "scales" not in f:
                    raise ValueError(
                        f"Feature extractor {self.features} requires scales and orientations, "
                        f"but returned no scales/oris (image {side}: {self.pairs[idx][side]})")
                sample[f"scales{side}"] = f["scales"]
                sample[f"oris{side}"] = f["oris"]
        return sample


# Ground-truth labels use -1 for unmatched points and -2 for ignored points.


# Padded points must be ignored rather than treated as unmatched.


_UNMATCHED = -1
_IGNORE = -2


def _pad_to(x: torch.Tensor, n: int, dim: int, value) -> torch.Tensor:
    """Pad a tensor along one dimension to the requested length."""
    d = x.shape[dim]
    if d == n:
        return x
    shape = list(x.shape)
    shape[dim] = n - d
    filler = torch.full(shape, value, dtype=x.dtype, device=x.device)
    return torch.cat([x, filler], dim=dim)


def _pad_sample(sample: dict[str, Any], n0: int, n1: int) -> dict[str, Any]:
    """Pad pair tensors and mark padded entries as ignored."""
    out = dict(sample)
    out["keypoints0"] = _pad_to(sample["keypoints0"], n0, -2, _IGNORE)
    out["keypoints1"] = _pad_to(sample["keypoints1"], n1, -2, _IGNORE)
    out["descriptors0"] = _pad_to(sample["descriptors0"], n0, -2, 0)
    out["descriptors1"] = _pad_to(sample["descriptors1"], n1, -2, 0)
    # Mark padded points as ignored because they have no match.
    out["gt_matches0"] = _pad_to(sample["gt_matches0"], n0, -1, _IGNORE)
    out["gt_matches1"] = _pad_to(sample["gt_matches1"], n1, -1, _IGNORE)
    # False assignment entries contribute no loss.
    assignment = _pad_to(sample["gt_assignment"], n0, -2, False)
    assignment = _pad_to(assignment, n1, -1, False)
    out["gt_assignment"] = assignment
    # Preserve scale and orientation fields for SIFT.
    for key, n in (("scales0", n0), ("oris0", n0),
                   ("scales1", n1), ("oris1", n1)):
        if key in sample:
            out[key] = _pad_to(sample[key], n, -1, 0)
    return out


def collate(batch: list[dict[str, Any]]) -> dict:
    """Stack variable-size training samples into a batch."""
    n0 = max(int(b["keypoints0"].shape[0]) for b in batch)
    n1 = max(int(b["keypoints1"].shape[0]) for b in batch)
    padded = [_pad_sample(b, n0, n1) for b in batch]

    out = {}
    first = padded[0]
    for key in first:
        vals = [b[key] for b in padded]
        if isinstance(vals[0], torch.Tensor):
            out[key] = torch.stack(vals, 0)
        elif isinstance(vals[0], dict):
            out[key] = {k: torch.stack([v[k] for v in vals], 0) for k in vals[0]}
        else:
            out[key] = vals
    return out


class EpochRandomSubsetSampler(Sampler):
    """Sample a fixed-size subset of dataset indices each epoch."""

    def __init__(self, num_samples: int, epoch_size: int | None,
                 generator: torch.Generator | None = None) -> None:
        """Initialize the sampler with dataset and epoch sizes."""
        super().__init__()
        self.num_samples = num_samples
        self.epoch_size = epoch_size
        self.generator = generator

    def __iter__(self) -> Iterator[int]:
        """Yield a random subset of dataset indices."""
        n = self.num_samples
        k = self.epoch_size if self.epoch_size is not None else n
        k = int(min(k, n))
        if k <= 0:
            k = n
        order = torch.randperm(n, generator=self.generator).tolist()
        yield from order[:k]

    def __len__(self) -> int:
        """Return the number of indices sampled per epoch."""
        if self.epoch_size is None:
            return self.num_samples
        k = int(self.epoch_size)
        if k <= 0:
            k = self.num_samples
        return int(min(k, self.num_samples))


def _seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy from the worker's PyTorch seed."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loaders(
    extractor: torch.nn.Module,
    dataset_folder: str | Path | list[str | Path] | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    shuffle: bool | None = None,
    epoch_size: int | None = None,
    features: str | None = None,
) -> tuple[DataLoader, DataLoader | None, DataLoader | None]:
    """Create data loaders for the configured dataset splits."""
    if dataset_folder is None:
        dataset_folder = config.DATASET_FOLDER
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    if num_workers is None:
        num_workers = config.NUM_WORKERS
    if shuffle is None:
        shuffle = config.SHUFFLE
    if epoch_size is None:
        epoch_size = config.EPOCH_SIZE
    seed = int(getattr(config, "SEED", getattr(config, "DATASET_SEED", 0)))
    if isinstance(dataset_folder, (list, tuple)):
        folders = [Path(f) for f in dataset_folder]
    else:
        folders = [Path(dataset_folder)]

    extractor.to(config.DEVICE)

    def _load_split(name: str) -> list[tuple[Path, Path, np.ndarray]]:
        """Load pair records from one dataset split."""
        pairs: list[tuple[Path, Path, np.ndarray]] = []
        for folder in folders:
            path = folder / name
            if path.exists():
                pairs += dataset_format.load_pairs(folder, name)
        return pairs

    train_pairs = _load_split(dataset_format.TRAIN_PAIRS_FILE)
    if not train_pairs:
        raise RuntimeError("No training pairs were found in the dataset folders")
    train_ds = PairDataset(train_pairs, extractor, features=features)

    # Separate generators keep sampling order independent of worker initialization.
    sampler_generator = torch.Generator().manual_seed(int(seed))
    loader_generator = torch.Generator().manual_seed(int(seed) + 1)

    # Report the active feature-cache directory.


    cur_cache = train_ds.cache_dir()
    if cur_cache is not None:
        siblings: list[str] = []
        root = cur_cache.parent
        if root.is_dir():
            siblings = sorted(
                d.name for d in root.iterdir()
                if d.is_dir() and d.name != cur_cache.name
            )
        msg = f"[cache] features={train_ds.features} using {root.name}/{cur_cache.name}"
        if siblings:
            msg += f"; other cache directories will be ignored: {siblings}"
        print(msg)

    if epoch_size is not None:
        train_sampler = EpochRandomSubsetSampler(
            len(train_ds), epoch_size, generator=sampler_generator)
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  sampler=train_sampler,
                                  num_workers=num_workers, collate_fn=collate,
                                  worker_init_fn=_seed_worker,
                                  generator=loader_generator)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle,
                                  num_workers=num_workers, collate_fn=collate,
                                  worker_init_fn=_seed_worker,
                                  generator=loader_generator)

    val_pairs = _load_split(dataset_format.VAL_PAIRS_FILE)
    val_loader = None
    if val_pairs:
        val_ds = PairDataset(val_pairs, extractor, features=features)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, collate_fn=collate,
                                worker_init_fn=_seed_worker,
                                generator=torch.Generator().manual_seed(int(seed) + 2))

    test_pairs = _load_split(dataset_format.TEST_PAIRS_FILE)
    test_loader = None
    if test_pairs:
        test_ds = PairDataset(test_pairs, extractor, features=features)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                 num_workers=num_workers, collate_fn=collate,
                                 worker_init_fn=_seed_worker,
                                 generator=torch.Generator().manual_seed(int(seed) + 3))

    return train_loader, val_loader, test_loader
