"""Microscopy illumination and mild sensor-noise augmentation (see docs/micro_augmentation.md)."""

from dataclasses import asdict, dataclass, fields, replace
import math
from numbers import Real
from typing import Mapping

import numpy as np


MICRO_VERSION = "micro-v1"
MICRO_RNG_MARKER = 0x4D494352
DARK_RNG_MARKER = 0x4441524B
_DEFAULT_RNG_SEED: int | None = None
_DEFAULT_RNGS: dict[int, np.random.Generator] = {}


def shared_rng(marker: int) -> np.random.Generator:
    """Return a deterministic module-level stream for standalone augmentation calls."""
    from microglue import config

    global _DEFAULT_RNG_SEED, _DEFAULT_RNGS
    seed = int(config.SEED)
    if _DEFAULT_RNG_SEED != seed:
        _DEFAULT_RNG_SEED = seed
        _DEFAULT_RNGS = {}
    if marker not in _DEFAULT_RNGS:
        _DEFAULT_RNGS[marker] = np.random.default_rng(
            np.random.SeedSequence([seed, marker, 0x53484152])
        )
    return _DEFAULT_RNGS[marker]


def _number(name: str, value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"micro.{name} must be finite")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"micro.{name} must be finite")
    return value


@dataclass(frozen=True)
class MicroConfig:
    p: float = 1.0
    center_offset: float = 0.10
    center_drift: float = 0.01
    strength_range: tuple[float, float] = (0.60, 0.65)
    radius_range: tuple[float, float] = (0.68, 0.72)
    shape_range: tuple[float, float] = (4.0, 5.0)
    ellipticity_range: tuple[float, float] = (1.0, 1.0)
    photon_count_range: tuple[float, float] = (5000.0, 20000.0)
    read_noise_std_range: tuple[float, float] = (0.5, 1.5)
    noise_mode: str = "poisson_gaussian"
    channel_noise: str = "auto"

    def __post_init__(self):
        for name in ("p", "center_offset", "center_drift"):
            object.__setattr__(self, name, _number(name, getattr(self, name)))
        if not 0 <= self.p <= 1:
            raise ValueError("micro.p must be between 0 and 1")
        if min(self.center_offset, self.center_drift) < 0 or self.center_offset + self.center_drift >= 0.5:
            raise ValueError("micro center offset and drift must be non-negative and sum to less than 0.5")
        for name in ("strength_range", "radius_range", "shape_range", "ellipticity_range",
                     "photon_count_range", "read_noise_std_range"):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"micro.{name} must be a two-value finite range")
            lo, hi = (_number(name, item) for item in value)
            if lo > hi:
                raise ValueError(f"micro.{name} lower bound cannot exceed upper bound")
            object.__setattr__(self, name, (lo, hi))
        if not 0 <= self.strength_range[0] <= self.strength_range[1] < 1:
            raise ValueError("micro.strength_range must be within [0, 1)")
        if min(self.radius_range[0], self.ellipticity_range[0]) <= 0:
            raise ValueError("micro radius and ellipticity must be positive")
        if self.shape_range[0] < 2:
            raise ValueError("micro.shape_range must be at least 2")
        if not 0 < self.photon_count_range[0] <= self.photon_count_range[1] <= 1e9:
            raise ValueError("micro.photon_count_range must be within (0, 1e9]")
        if self.read_noise_std_range[0] < 0:
            raise ValueError("micro.read_noise_std_range must be non-negative")
        if self.noise_mode not in ("poisson_gaussian", "gaussian", "none"):
            raise ValueError("micro.noise_mode must be poisson_gaussian, gaussian, or none")
        if self.channel_noise not in ("auto", "independent", "shared"):
            raise ValueError("micro.channel_noise must be auto, independent, or shared")

    @classmethod
    def from_mapping(cls, values: Mapping | None = None, *, p_override=None):
        if values is not None and not isinstance(values, Mapping):
            raise ValueError("micro configuration must be a mapping")
        values = dict(values or {})
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown micro parameters: {sorted(unknown)}")
        if p_override is not None:
            values["p"] = p_override
        return cls(**values)


@dataclass(frozen=True)
class MicroLighting:
    center_x: float
    center_y: float
    strength: float
    radius: float
    shape: float
    ellipticity: float
    photon_count: float
    read_noise_std: float


def sample_lighting(rng: np.random.Generator, settings: MicroConfig) -> MicroLighting:
    """Sample normalized lighting parameters; no image geometry is sampled here."""
    return MicroLighting(
        center_x=0.5 + float(rng.uniform(-settings.center_offset, settings.center_offset)),
        center_y=0.5 + float(rng.uniform(-settings.center_offset, settings.center_offset)),
        strength=float(rng.uniform(*settings.strength_range)),
        radius=float(rng.uniform(*settings.radius_range)),
        shape=float(rng.uniform(*settings.shape_range)),
        ellipticity=float(rng.uniform(*settings.ellipticity_range)),
        photon_count=float(rng.uniform(*settings.photon_count_range)),
        read_noise_std=float(rng.uniform(*settings.read_noise_std_range)),
    )


def illumination_field(height: int, width: int, lighting: MicroLighting) -> np.ndarray:
    """Return a smooth multiplicative field, with minimum 1 - strength."""
    if height < 1 or width < 1:
        raise ValueError("Lighting field dimensions must be positive")
    if lighting.strength == 0:
        return np.ones((height, width), dtype=np.float32)
    y, x = np.ogrid[:height, :width]
    cx, cy = lighting.center_x * (width - 1), lighting.center_y * (height - 1)
    diagonal = max(math.hypot(width - 1, height - 1) / 2, 1.0)
    radius = np.hypot(x - cx, (y - cy) / lighting.ellipticity) / diagonal
    with np.errstate(over="ignore", under="ignore"):
        falloff = -np.expm1(-np.power(radius / lighting.radius, lighting.shape))
    maximum = float(falloff.max())
    if maximum == 0:
        return np.ones((height, width), dtype=np.float32)
    return (1.0 - lighting.strength * falloff / maximum).astype(np.float32)


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("micro input must be a uint8 np.ndarray")
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 1:
        raise ValueError("micro input must be a non-empty HW or HWC image")
    if image.ndim == 3 and image.shape[2] not in (1, 3):
        raise ValueError("micro supports grayscale, single-channel, or three-channel images")


def _noise_residual(signal, lighting, rng, noise_mode):
    residual = np.zeros_like(signal)
    if noise_mode == "poisson_gaussian":
        residual = rng.poisson(signal * lighting.photon_count) / lighting.photon_count - signal
    if noise_mode != "none" and lighting.read_noise_std > 0:
        residual += rng.normal(0.0, lighting.read_noise_std / 255.0, signal.shape)
    return residual


def apply_lighting(
    image: np.ndarray, lighting: MicroLighting, rng: np.random.Generator,
    settings: MicroConfig,
) -> np.ndarray:
    """Apply fixed parameters without a probability gate; never mutate the input."""
    _validate_image(image)
    mask = illumination_field(*image.shape[:2], lighting)
    signal = image.astype(np.float64) / 255.0
    signal *= mask if image.ndim == 2 else mask[..., None]
    shared = settings.channel_noise == "shared"
    if settings.channel_noise == "auto":
        shared = (image.ndim == 2 or image.shape[2] == 1 or
                  (np.array_equal(image[..., 0], image[..., 1]) and
                   np.array_equal(image[..., 0], image[..., 2])))
    if shared and image.ndim == 3:
        residual = _noise_residual(signal.mean(axis=2), lighting, rng, settings.noise_mode)
        signal += residual[..., None]
    else:
        signal += _noise_residual(signal, lighting, rng, settings.noise_mode)
    return np.rint(np.clip(signal, 0.0, 1.0) * 255.0).astype(np.uint8)


def augment_micro(
    image: np.ndarray, settings: MicroConfig | None = None,
    rng: np.random.Generator | None = None, *, return_metadata: bool = False,
):
    """Augment one image using an explicit or shared seeded random stream."""
    _validate_image(image)
    settings = settings if settings is not None else MicroConfig()
    rng = rng if rng is not None else shared_rng(MICRO_RNG_MARKER)
    applied = bool(rng.random() < settings.p)
    lighting = sample_lighting(rng, settings) if applied else None
    output = apply_lighting(image, lighting, rng, settings) if applied else image.copy()
    if return_metadata:
        return output, {"version": MICRO_VERSION, "applied": applied,
                        "lighting": asdict(lighting) if applied else None}
    return output


def augment_micro_pair(
    image0: np.ndarray, image1: np.ndarray, settings: MicroConfig | None = None,
    rng: np.random.Generator | None = None, *, return_metadata: bool = False,
):
    """Augment a pair with shared lighting and independently sampled view noise."""
    for image in (image0, image1):
        _validate_image(image)
    settings = settings if settings is not None else MicroConfig()
    rng = rng if rng is not None else shared_rng(MICRO_RNG_MARKER)
    applied = bool(rng.random() < settings.p)
    metadata = {"version": MICRO_VERSION, "applied": applied, "base": None, "views": []}
    if not applied:
        outputs = (image0.copy(), image1.copy())
    else:
        base = sample_lighting(rng, settings)
        metadata["base"] = asdict(base)
        # Independent view streams prevent identical noise on equally sized images.
        seeds = rng.integers(0, 2**63, size=2, dtype=np.int64)
        outputs = []
        for image, seed in zip((image0, image1), seeds):
            view_rng = np.random.default_rng(int(seed))
            lighting = replace(
                base,
                center_x=base.center_x + float(view_rng.uniform(-settings.center_drift, settings.center_drift)),
                center_y=base.center_y + float(view_rng.uniform(-settings.center_drift, settings.center_drift)),
            )
            outputs.append(apply_lighting(image, lighting, view_rng, settings))
            metadata["views"].append(asdict(lighting))
        outputs = tuple(outputs)
    return (*outputs, metadata) if return_metadata else outputs


def pair_rng(
    seed: int, pair_index: int, marker: int = MICRO_RNG_MARKER
) -> np.random.Generator:
    """Keep augmentation draws separate from the existing geometry/split stream."""
    return np.random.default_rng(np.random.SeedSequence([seed, marker, pair_index]))


def dark_pair_rng(seed: int, pair_index: int) -> np.random.Generator:
    """Return a per-pair dark-augmentation stream independent of micro lighting."""
    return pair_rng(seed, pair_index, DARK_RNG_MARKER)
