# -*- coding: utf-8 -*-


from .models import (
    build_matcher,
    PairMatcher,
)
from .train.trainfn import train_fn
from .train.dataset import clear_feature_cache, feature_cache_dir
from .data.build_dataset import make_dataset
from .eval.evaluate import StitchEvaluator, evaluate
from .infer.infer_images import infer_images
from .data import (
    directed_resplit_dataset,
    empty_oper,
    merge_datasets,
    random_resplit_dataset,
)


def available_features() -> list[str]:
    """Return the configured feature extractor names."""
    from . import config
    return list(config.FEATURES)


__all__ = [
    "train_fn",
    "clear_feature_cache",
    "feature_cache_dir",
    "make_dataset",
    "merge_datasets",
    "random_resplit_dataset",
    "directed_resplit_dataset",
    "evaluate",
    "StitchEvaluator",
    "infer_images",
    "available_features",
    "build_matcher",
    "PairMatcher",
    "empty_oper",
]
