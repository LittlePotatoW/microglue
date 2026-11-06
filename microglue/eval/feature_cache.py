"""Persist SuperPoint features extracted from resized evaluation images."""

import hashlib
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import torch


_CACHE_VERSION = 1
_FEATURE_KEYS = ("keypoints", "keypoint_scores", "descriptors", "image_size")


def _extractor_digest(extractor: torch.nn.Module) -> str:
    """Identify the extractor by its configuration and parameter values."""
    digest = hashlib.sha256()
    digest.update(f"eval-superpoint-v{_CACHE_VERSION}".encode("ascii"))
    digest.update(str(getattr(extractor, "conf", None)).encode("utf-8"))
    for name, value in sorted(extractor.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


def _image_digest(image: np.ndarray) -> str:
    """Identify the exact resized pixels sent to SuperPoint."""
    pixels = np.ascontiguousarray(image)
    digest = hashlib.sha256()
    digest.update(str(pixels.dtype).encode("ascii"))
    digest.update(np.asarray(pixels.shape, dtype=np.int64).tobytes())
    digest.update(pixels.tobytes())
    return digest.hexdigest()


def _validate_arrays(arrays: dict[str, np.ndarray], image: np.ndarray) -> None:
    """Reject incomplete or malformed cached feature arrays."""
    if set(arrays) != set(_FEATURE_KEYS):
        raise ValueError("Cached SuperPoint fields are incomplete")
    keypoints = arrays["keypoints"]
    scores = arrays["keypoint_scores"]
    descriptors = arrays["descriptors"]
    size = arrays["image_size"]
    if (keypoints.ndim != 3 or keypoints.shape[0] != 1
            or keypoints.shape[2] != 2):
        raise ValueError("Cached keypoints have an invalid shape")
    n_keypoints = keypoints.shape[1]
    if (scores.shape != (1, n_keypoints)
            or descriptors.ndim != 3
            or descriptors.shape[0:2] != (1, n_keypoints)
            or descriptors.shape[2] != 256):
        raise ValueError("Cached SuperPoint scores or descriptors have an invalid shape")
    if (size.shape != (2,)
            or not np.array_equal(size, [image.shape[1], image.shape[0]])):
        raise ValueError("Cached image size does not match the resized image")
    if any(not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all()
           for value in arrays.values()):
        raise ValueError("Cached SuperPoint features contain invalid values")


class SuperPointFeatureCache:
    """Read and write one dataset's evaluation features for an extractor."""

    def __init__(self, dataset_folder: Path | str, extractor: torch.nn.Module,
                 *, extractor_digest: str | None = None) -> None:
        """Select the cache directory without creating it until the first write."""
        fingerprint = extractor_digest or _extractor_digest(extractor)
        self.path = (Path(dataset_folder).resolve() / "feature_cache"
                     / f"eval_superpoint_{fingerprint}")
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.rebuilds = 0
        self.write_errors = 0

    def get_or_extract(self, extractor: torch.nn.Module, image: np.ndarray,
                       size: torch.Tensor) -> dict[str, torch.Tensor]:
        """Load matching features or extract and persist them on a miss."""
        cache_file = self.path / f"{_image_digest(image)}.npz"
        if cache_file.is_file():
            try:
                with np.load(cache_file, allow_pickle=False) as archive:
                    if ("format_version" not in archive.files
                            or int(archive["format_version"]) != _CACHE_VERSION):
                        raise ValueError("Unsupported feature cache version")
                    arrays = {key: archive[key] for key in _FEATURE_KEYS}
                _validate_arrays(arrays, image)
                self.hits += 1
                return {key: torch.from_numpy(value) for key, value in arrays.items()}
            except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
                self.rebuilds += 1

        self.misses += 1
        from microglue.infer.matching import extract_features

        features = extract_features(extractor, image, size)
        arrays = {
            key: features[key].detach().cpu().numpy()
            for key in _FEATURE_KEYS
        }
        temporary = self.path / f"{cache_file.stem}.{uuid4().hex}.tmp.npz"
        try:
            self.path.mkdir(parents=True, exist_ok=True)
            np.savez(temporary, format_version=np.int64(_CACHE_VERSION), **arrays)
            temporary.replace(cache_file)
            self.writes += 1
        except OSError:
            self.write_errors += 1
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        return features


__all__ = ["SuperPointFeatureCache", "_extractor_digest"]
