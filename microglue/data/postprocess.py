# -*- coding: utf-8 -*-

import random
from typing import Callable

import numpy as np

from microglue import config


AUGMENTATIONS = ("dark", "micro")


def validate_configuration():
    """Validate the configured ordered augmentation list before writing outputs."""
    from .micro_augmentation import MicroConfig

    names = config.POSTPROCESS_AUGMENTATIONS
    if not isinstance(names, list):
        raise ValueError("POSTPROCESS_AUGMENTATIONS must be a list, such as ['dark', 'micro']")
    invalid = [name for name in names if not isinstance(name, str) or name not in AUGMENTATIONS]
    if invalid:
        raise ValueError(f"Unknown augmentation options: {invalid}; choose from {list(AUGMENTATIONS)}")
    if "dark" in names:
        try:
            probability = float(config.POSTPROCESS_DARK_PROBABILITY)
        except (TypeError, ValueError) as exc:
            raise ValueError("POSTPROCESS_DARK_PROBABILITY must be between 0 and 1") from exc
        if not 0.0 <= probability <= 1.0:
            raise ValueError("POSTPROCESS_DARK_PROBABILITY must be between 0 and 1")
    settings = MicroConfig.from_mapping(config.POSTPROCESS_MICRO) if "micro" in names else None
    return list(names), settings


def postprocess_image(img: np.ndarray,
                      max_edge: int | None = None
                      ) -> tuple[np.ndarray, tuple[float, float]]:
    """Resize a pair image and return the applied scale."""
    from microglue import io
    return io.resize_to_max_edge(img, max_edge, allow_upscale=True)


def _apply_single(
    img: np.ndarray,
    name: str,
    micro_settings=None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if rng is None and name == "dark":
        from .micro_augmentation import DARK_RNG_MARKER, shared_rng
        rng = shared_rng(DARK_RNG_MARKER)
    if name == "micro":
        from .micro_augmentation import augment_micro
        return augment_micro(img, micro_settings, rng)
    try:
        from gluefactory.datasets.augmentations import augmentations
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "The dark augmentation requires gluefactory.datasets.augmentations and its dependencies; "
            "check that GlueFactory, albumentations, and omegaconf are available."
        ) from e

    if name == "dark":
        aug = augmentations[name]({"p": config.POSTPROCESS_DARK_PROBABILITY})
    else:
        aug = augmentations[name]()
    x = img.astype(np.float32) / 255.0
    if rng is None:
        out = aug(x, return_tensor=False)
    else:
        out = _apply_seeded_gluefactory_augmentation(aug, x, rng)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def _apply_seeded_gluefactory_augmentation(aug, image, rng: np.random.Generator):
    """Apply a GlueFactory augmentation with an isolated local random seed."""
    seed = int(rng.integers(0, 2**32, dtype=np.uint32))
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    compose_factory = aug.compose
    try:
        compose = compose_factory(aug.transforms, p=aug.conf.p)
        set_random_seed = getattr(compose, "set_random_seed", None)
        if callable(set_random_seed):
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            set_random_seed(seed)
        else:
            # Older Albumentations versions rely on module-level RNGs.
            random.seed(seed)
            np.random.seed(seed)
        aug.compose = lambda transforms, p: compose
        return aug(image, return_tensor=False)
    finally:
        aug.compose = compose_factory
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def postprocess_oper(
    img: np.ndarray, *, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Apply the configured augmentation list to one image in order."""
    names, micro_settings = validate_configuration()
    for name in names:
        img = _apply_single(img, name, micro_settings, rng)
    return img


_DEFAULT_POSTPROCESS_OPER = postprocess_oper


def empty_oper(img: np.ndarray) -> np.ndarray:
    """Return the input image unchanged."""
    return img


def postprocess_pipeline(
    img0: np.ndarray,
    img1: np.ndarray,
    postprocess_oper: Callable[[np.ndarray], np.ndarray] = postprocess_oper,
    *,
    rng: np.random.Generator | None = None,
    dark_rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply built-in stages in order, keeping micro lighting paired."""
    name = getattr(postprocess_oper, "__name__", repr(postprocess_oper))
    if postprocess_oper is _DEFAULT_POSTPROCESS_OPER:
        names, micro_settings = validate_configuration()
        for augmentation in names:
            if augmentation == "micro":
                from .micro_augmentation import augment_micro_pair
                img0, img1 = augment_micro_pair(img0, img1, micro_settings, rng)
            else:
                if augmentation == "dark":
                    if dark_rng is None:
                        from .micro_augmentation import DARK_RNG_MARKER, shared_rng
                        dark_rng = shared_rng(DARK_RNG_MARKER)
                    seeds = dark_rng.integers(0, 2**63, size=2, dtype=np.int64)
                    view_rngs = [np.random.default_rng(int(seed)) for seed in seeds]
                else:
                    view_rngs = [None, None]
                img0 = _apply_single(img0, augmentation, rng=view_rngs[0])
                img1 = _apply_single(img1, augmentation, rng=view_rngs[1])
        candidates = (img0, img1)
    else:
        candidates = (postprocess_oper(img) for img in (img0, img1))

    outs = []
    for img, out in zip((img0, img1), candidates):
        if not isinstance(out, np.ndarray):
            raise ValueError(f"Postprocessing operator {name} must return np.ndarray, got {type(out).__name__}")
        if out.shape != img.shape:
            raise ValueError(
                f"Postprocessing operator {name} changed image shape {img.shape} -> {out.shape}; "
                "geometric transforms are not allowed")
        if out.dtype != img.dtype:
            raise ValueError(
                f"Postprocessing operator {name} changed dtype {img.dtype} -> {out.dtype}; "
                "operators must return uint8 images (convert floating-point data back if needed)")
        outs.append(out)
    return outs[0], outs[1]
