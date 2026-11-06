# -*- coding: utf-8 -*-
"""Evaluate tile translation and correspondence accuracy."""

import csv
import json
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from microglue import config, dataset_format, io
from microglue.eval.feature_cache import SuperPointFeatureCache, _extractor_digest
from microglue.models import PairMatcher
from microglue.translation import (
    TranslationEstimate,
    estimate_translation,
    estimate_translation_consensus,
)


_DEFAULT = object()
_PAIR_FILES = (
    dataset_format.TRAIN_PAIRS_FILE,
    dataset_format.VAL_PAIRS_FILE,
    dataset_format.TEST_PAIRS_FILE,
)
_CSV_COLUMNS = (
    "dataset", "name0", "name1", "n_matches", "n_correct_matches",
    "gt_dx_px", "gt_dy_px",
    "pred_dx_px", "pred_dy_px", "error_l2_px", "valid_prediction",
    "success", "time_ms", "translation_method", "bin_size_px",
    "success_by_threshold",
    "consensus_radius_px", "min_matches", "min_inliers",
    "max_refinement_iterations", "n_finite_matches", "n_inliers",
    "inlier_ratio", "inlier_residual_median_px", "inlier_residual_mean_px",
    "note",
)


@dataclass
class _ModelOutput:
    """Represent normalized predictions returned by a model."""
    matches0: np.ndarray | None = None
    matches1: np.ndarray | None = None
    offset: tuple[float, float] | None = None
    H: np.ndarray | None = None


def _as_points(value: Any) -> np.ndarray | None:
    """Convert a value to a finite point array or return None."""
    if value is None:
        return None
    points = np.asarray(value, dtype=np.float64)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Matched points must be an [N, 2] array")
    return points


def _as_offset(value: Any) -> tuple[float, float] | None:
    """Convert a value to a finite two-dimensional offset or return None."""
    if value is None:
        return None
    offset = np.asarray(value, dtype=np.float64)
    if offset.shape != (2,):
        raise ValueError("offset must have two components")
    return float(offset[0]), float(offset[1])


def _as_homography(value: Any) -> np.ndarray | None:
    """Convert a value to a finite 3x3 homography or return None."""
    if value is None:
        return None
    H = np.asarray(value, dtype=np.float64)
    if H.size != 9:
        raise ValueError("H must have nine elements")
    return H.reshape(3, 3)


def _coerce_output(value: Any) -> _ModelOutput:
    """Normalize supported model outputs into a common structure."""
    if value is None:
        return _ModelOutput()
    if isinstance(value, dict):
        out = _ModelOutput(
            matches0=_as_points(value.get("matches0")),
            matches1=_as_points(value.get("matches1")),
            offset=_as_offset(value.get("offset")),
            H=_as_homography(value.get("H")),
        )
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        a, b = np.asarray(value[0]), np.asarray(value[1])
        if a.ndim == 2 and b.ndim == 2:
            out = _ModelOutput(matches0=_as_points(a), matches1=_as_points(b))
        elif a.ndim == 0 and b.ndim == 0:
            out = _ModelOutput(offset=(float(a), float(b)))
        else:
            raise ValueError("Cannot parse the model output pair")
    else:
        arr = np.asarray(value, dtype=np.float64)
        if arr.size == 9:
            out = _ModelOutput(H=_as_homography(arr))
        elif arr.shape == (2,):
            out = _ModelOutput(offset=_as_offset(arr))
        else:
            raise ValueError("Cannot parse the model output")
    if (out.matches0 is None) != (out.matches1 is None):
        raise ValueError("matches0 and matches1 must be provided together")
    if out.matches0 is not None and len(out.matches0) != len(out.matches1):
        raise ValueError("matches0 and matches1 must have the same length")
    return out


def _read_image(path: Path) -> np.ndarray:
    """Read an image or raise an error with its path."""
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    img = io.imread(path)
    if img is None:
        raise ValueError(f"Cannot decode image: {path}")
    return img


def _synchronize_cuda() -> None:
    """Wait for pending CUDA work before stopping the timer."""
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def _describe_model(model: Any) -> dict:
    """Return model metadata for evaluation reports."""
    describe = getattr(model, "describe", None)
    try:
        info = describe() if callable(describe) else {}
    except Exception:
        info = {}
    if not isinstance(info, dict):
        info = {}
    return {"name": getattr(model, "name", type(model).__name__), **info}


def _original_offset(
    output: _ModelOutput,
    scale0: tuple[float, float],
    scale1: tuple[float, float],
    translation_method: str,
    bin_size: float,
    min_matches: int,
    consensus_radius: float,
    min_inliers: int,
    max_refinement_iterations: int,
) -> tuple[tuple[float, float] | None, TranslationEstimate | None]:
    """Convert a predicted placement to original image coordinates."""
    if output.offset is not None:
        pred = tuple(np.asarray(output.offset) / np.asarray(scale0))
        estimate = None
    elif output.matches0 is not None:
        points0 = output.matches0 / np.asarray(scale0)
        points1 = output.matches1 / np.asarray(scale1)
        if translation_method == "binning":
            pred = estimate_translation(
                points0, points1, bin_size=bin_size, min_matches=min_matches
            )
            estimate = None
        else:
            estimate = estimate_translation_consensus(
                points0,
                points1,
                radius=consensus_radius,
                min_matches=min_matches,
                min_inliers=min_inliers,
                max_refinement_iterations=max_refinement_iterations,
            )
            pred = estimate.translation
    elif output.H is not None:
        S0 = io.scale_matrix(scale0)
        S1 = io.scale_matrix(scale1)
        H = np.linalg.inv(S1) @ output.H @ S0
        if H[2, 2] == 0:
            raise ValueError("The predicted H has a zero homogeneous scale")
        pred = (-H[0, 2] / H[2, 2], -H[1, 2] / H[2, 2])
        estimate = None
    else:
        return None, None
    if pred is None:
        return None, estimate
    if not np.isfinite(pred).all():
        raise ValueError("The predicted translation contains non-finite values")
    return (float(pred[0]), float(pred[1])), estimate


class StitchEvaluator:
    """Evaluate translation error, success rate, and pair runtime."""

    def __init__(
        self,
        model: Any,
        *,
        trans_tol: float | None = None,
        success_thresholds: Sequence[float] | None = None,
        min_matches: int | None = None,
        bin_size: float | None = None,
        translation_method: str | None = None,
        consensus_radius: float | None = None,
        min_inliers: int | None = None,
        max_refinement_iterations: int | None = None,
        max_edge: int | None | object = _DEFAULT,
        superpoint_cache: bool | None = None,
        verbose: bool = True,
    ) -> None:
        """Initialize the evaluator with model and metric settings."""
        if not callable(model):
            raise TypeError("model must be callable as model(img0, img1)")
        self.model = model
        self.trans_tol = float(
            config.EVAL_TRANS_TOL if trans_tol is None else trans_tol
        )
        thresholds = (
            config.EVAL_SUCCESS_THRESHOLDS
            if success_thresholds is None else success_thresholds
        )
        if isinstance(thresholds, (str, bytes)):
            raise ValueError(
                "success_thresholds must be a non-empty sequence of unique finite non-negative values"
            )
        try:
            threshold_values = tuple(float(value) for value in thresholds)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "success_thresholds must be a non-empty sequence of unique finite non-negative values"
            ) from exc
        if (not threshold_values
                or any(not np.isfinite(value) or value < 0 for value in threshold_values)
                or len(set(threshold_values)) != len(threshold_values)):
            raise ValueError(
                "success_thresholds must be a non-empty sequence of unique finite non-negative values"
            )
        self.success_thresholds = tuple(sorted(threshold_values))
        self.min_matches = (
            config.EVAL_MIN_MATCHES if min_matches is None else min_matches
        )
        self.bin_size = float(
            config.EVAL_BIN_SIZE if bin_size is None else bin_size
        )
        self.translation_method = str(
            config.EVAL_TRANSLATION_METHOD
            if translation_method is None else translation_method
        )
        self.consensus_radius = float(
            config.EVAL_CONSENSUS_RADIUS
            if consensus_radius is None else consensus_radius
        )
        self.min_inliers = (
            config.EVAL_MIN_INLIERS if min_inliers is None else min_inliers
        )
        self.max_refinement_iterations = (
            config.EVAL_MAX_REFINEMENT_ITERATIONS
            if max_refinement_iterations is None else max_refinement_iterations
        )
        self.max_edge = config.EVAL_MAX_EDGE if max_edge is _DEFAULT else max_edge
        self.superpoint_cache = (
            config.EVAL_SUPERPOINT_CACHE
            if superpoint_cache is None else superpoint_cache
        )
        self.verbose = bool(verbose)
        if not isinstance(self.superpoint_cache, bool):
            raise ValueError("superpoint_cache must be a boolean")
        self._superpoint_cache_active = (
            self.superpoint_cache
            and isinstance(model, PairMatcher)
            and model.features == "superpoint"
        )
        if not np.isfinite(self.trans_tol) or self.trans_tol < 0:
            raise ValueError("trans_tol must be finite and non-negative")
        if not np.isfinite(self.bin_size) or self.bin_size <= 0:
            raise ValueError("bin_size must be finite and positive")
        if (isinstance(self.min_matches, bool)
                or int(self.min_matches) != self.min_matches
                or self.min_matches < 1):
            raise ValueError("min_matches must be a positive integer")
        if self.translation_method not in {"binning", "consensus"}:
            raise ValueError("translation_method must be 'binning' or 'consensus'")
        if not np.isfinite(self.consensus_radius) or self.consensus_radius <= 0:
            raise ValueError("consensus_radius must be finite and positive")
        if (isinstance(self.min_inliers, bool)
                or int(self.min_inliers) != self.min_inliers
                or self.min_inliers < 1):
            raise ValueError("min_inliers must be a positive integer")
        if (isinstance(self.max_refinement_iterations, bool)
                or int(self.max_refinement_iterations) != self.max_refinement_iterations
                or self.max_refinement_iterations < 1):
            raise ValueError("max_refinement_iterations must be a positive integer")
        if (self.max_edge is not None
                and (isinstance(self.max_edge, bool)
                     or int(self.max_edge) != self.max_edge
                     or self.max_edge <= 0)):
            raise ValueError("max_edge must be a positive integer or None")

    def _eval_pair(
        self, dataset: Path, path0: Path, path1: Path, H_gt: np.ndarray,
        feature_cache: SuperPointFeatureCache | None = None,
    ) -> dict:
        """Evaluate one pair and return its prediction metrics."""
        original0, original1 = _read_image(path0), _read_image(path1)
        gt_dx, gt_dy = -float(H_gt[0, 2]), -float(H_gt[1, 2])
        row: dict = {
            "dataset": str(dataset),
            "name0": path0.name, "name1": path1.name, "n_matches": 0,
            "n_correct_matches": 0,
            "gt_dx_px": gt_dx, "gt_dy_px": gt_dy,
            "pred_dx_px": None, "pred_dy_px": None,
            "error_l2_px": None, "valid_prediction": False,
            "success_by_threshold": {
                self._threshold_key(threshold): False
                for threshold in self.success_thresholds
            },
            "success": 0, "time_ms": None,
            "translation_method": self.translation_method,
            "bin_size_px": self.bin_size,
            "consensus_radius_px": self.consensus_radius,
            "min_matches": self.min_matches,
            "min_inliers": self.min_inliers,
            "max_refinement_iterations": self.max_refinement_iterations,
            "n_finite_matches": None, "n_inliers": None,
            "inlier_ratio": None, "inlier_residual_median_px": None,
            "inlier_residual_mean_px": None, "note": "",
        }
        _synchronize_cuda()
        start = time.perf_counter()
        output = None
        scale0 = scale1 = None
        try:
            img0, img1, scale0, scale1 = io.resize_pair_to_max_edge(
                original0, original1, self.max_edge
            )
            prediction = (
                self.model(img0, img1, feature_cache=feature_cache)
                if feature_cache is not None else self.model(img0, img1)
            )
            output = _coerce_output(prediction)
            if output.matches0 is not None:
                row["n_matches"] = len(output.matches0)
            pred, estimate = _original_offset(
                output,
                scale0,
                scale1,
                self.translation_method,
                self.bin_size,
                self.min_matches,
                self.consensus_radius,
                self.min_inliers,
                self.max_refinement_iterations,
            )
            if estimate is not None:
                row["n_finite_matches"] = estimate.n_finite_matches
                row["n_inliers"] = estimate.n_inliers
                row["inlier_ratio"] = estimate.inlier_ratio
                row["inlier_residual_median_px"] = estimate.residual_median_px
                row["inlier_residual_mean_px"] = estimate.residual_mean_px
            if pred is None:
                row["note"] = (
                    estimate.reason if estimate is not None and estimate.reason
                    else "No valid prediction"
                )
            else:
                row["pred_dx_px"], row["pred_dy_px"] = pred
                row["valid_prediction"] = True
                error = float(np.hypot(pred[0] - gt_dx, pred[1] - gt_dy))
                row["error_l2_px"] = error
                row["success"] = int(error <= self.trans_tol)
                row["success_by_threshold"] = {
                    self._threshold_key(threshold): error <= threshold
                    for threshold in self.success_thresholds
                }
        except Exception as exc:
            row["note"] = f"{type(exc).__name__}: {exc}"
        finally:
            _synchronize_cuda()
            row["time_ms"] = (time.perf_counter() - start) * 1000.0
        # Match-level correctness is a reporting metric, not part of inference time.
        if output is not None and output.matches0 is not None:
            points0 = output.matches0 / np.asarray(scale0)
            points1 = output.matches1 / np.asarray(scale1)
            displacement = points0 - points1
            errors = np.linalg.norm(
                displacement - np.asarray([gt_dx, gt_dy], dtype=np.float64), axis=1
            )
            row["n_correct_matches"] = int(
                np.count_nonzero(np.isfinite(errors) & (errors <= self.trans_tol))
            )
        return row

    @staticmethod
    def _format_number(number: float | None, precision: int = 2) -> str:
        """Format a numeric value or its missing-value marker."""
        return "--" if number is None else f"{number:.{precision}f}"

    @staticmethod
    def _threshold_key(threshold: float) -> str:
        """Format a pixel threshold for structured report keys."""
        return f"{threshold:g}px"

    @staticmethod
    def _format_pair_result(row: dict, include_dataset: bool = False) -> str:
        """Format one pair result as a compact progress line."""
        value = StitchEvaluator._format_number

        gt = f"({value(row['gt_dx_px'])}, {value(row['gt_dy_px'])}) px"
        if row["pred_dx_px"] is None or row["pred_dy_px"] is None:
            prediction = "--"
        else:
            prediction = (
                f"({value(row['pred_dx_px'])}, {value(row['pred_dy_px'])}) px"
            )
        error = value(row["error_l2_px"])
        reason = row["note"]
        if row["translation_method"] == "binning":
            method = (
                f"method=binning(bin_size={row['bin_size_px']:g}, "
                f"min_matches={row['min_matches']})"
            )
        else:
            method = (
                f"method=consensus(radius={row['consensus_radius_px']:g}, "
                f"min_inliers={row['min_inliers']}, "
                f"max_iter={row['max_refinement_iterations']})"
            )
        consensus = ""
        if (row["translation_method"] == "consensus"
                and row["n_finite_matches"] is not None):
            consensus = (
                f" | inliers={row['n_inliers']}/{row['n_finite_matches']}"
                f" ({value(row['inlier_ratio'], 3)})"
                f" | residual median/mean="
                f"{value(row['inlier_residual_median_px'])}/"
                f"{value(row['inlier_residual_mean_px'])} px"
            )
        dataset = f"dataset={row['dataset']} | " if include_dataset else ""
        line = (
            f"{row['name0']} -> {row['name1']} | "
            f"{dataset}"
            f"{method} | "
            f"matches={row['n_matches']} | correct_matches={row['n_correct_matches']} | "
            f"gt={gt} | pred={prediction} | "
            f"error={error} px | valid={row['valid_prediction']} | "
            f"success(primary)={bool(row['success'])} | "
            f"success_by_threshold={row['success_by_threshold']} | "
            f"time={row['time_ms']:.2f} ms"
            f"{consensus} | "
            f"reason={reason}"
        )
        return line.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n")

    def _cache_summary(
        self, caches: list[SuperPointFeatureCache | None]
    ) -> dict:
        """Report cache activity for the evaluated datasets."""
        active = [cache for cache in caches if cache is not None]
        return {
            "requested": self.superpoint_cache,
            "enabled": self._superpoint_cache_active,
            "paths": [str(cache.path) for cache in active],
            "hits": sum(cache.hits for cache in active),
            "misses": sum(cache.misses for cache in active),
            "writes": sum(cache.writes for cache in active),
            "rebuilds": sum(cache.rebuilds for cache in active),
            "write_errors": sum(cache.write_errors for cache in active),
        }

    def _summarize(self, rows: list[dict], dataset_names: list[str],
                   caches: list[SuperPointFeatureCache | None] | None = None) -> dict:
        """Compute aggregate translation and match-count metrics."""
        valid = [row for row in rows if row["valid_prediction"]]
        successful = [row for row in rows if row["success"]]

        def mean(rows_to_average: list[dict], field: str) -> float | None:
            """Return a metric mean or None when no pairs contribute."""
            return (
                float(np.mean([row[field] for row in rows_to_average]))
                if rows_to_average else None
            )

        success_metrics = {}
        for threshold in self.success_thresholds:
            key = self._threshold_key(threshold)
            count = sum(bool(row["success_by_threshold"][key]) for row in rows)
            success_metrics[key] = {
                "n_success": count,
                "success_rate_percent": count / len(rows) * 100.0 if rows else None,
            }

        return {
            "model_info": _describe_model(self.model),
            "dataset": dataset_names[0] if len(dataset_names) == 1 else dataset_names,
            "datasets": dataset_names,
            "config": {
                "translation_method": self.translation_method,
                "trans_tol_px": self.trans_tol,
                "success_thresholds_px": list(self.success_thresholds),
                "superpoint_cache": self.superpoint_cache,
                "min_matches": self.min_matches,
                "bin_size_px": self.bin_size,
                "consensus_radius_px": self.consensus_radius,
                "min_inliers": self.min_inliers,
                "max_refinement_iterations": self.max_refinement_iterations,
                "max_edge": self.max_edge,
            },
            "n_pairs": len(rows),
            "n_valid": len(valid),
            "n_invalid": len(rows) - len(valid),
            "n_success": sum(row["success"] for row in rows),
            "mean_error_l2_px": (
                float(np.mean([row["error_l2_px"] for row in valid]))
                if valid else None
            ),
            "success_rate_percent": (
                sum(row["success"] for row in rows) / len(rows) * 100.0
                if rows else None
            ),
            "success_metrics_by_threshold": success_metrics,
            "superpoint_cache": self._cache_summary(caches or []),
            "mean_time_ms": (
                float(np.mean([row["time_ms"] for row in rows])) if rows else None
            ),
            "mean_matches_success": mean(successful, "n_matches"),
            "mean_correct_matches_success": mean(successful, "n_correct_matches"),
            "mean_matches_all": mean(rows, "n_matches"),
            "mean_correct_matches_all": mean(rows, "n_correct_matches"),
            "per_pair": rows,
        }

    def _build_report(self, summary: dict, dataset_names: list[str]) -> str:
        """Format a concise aggregate or per-dataset Markdown report."""
        error = summary["mean_error_l2_px"]
        error_text = "No valid predictions" if error is None else f"{error:.4f} px"
        success_rate = summary["success_rate_percent"]
        success_text = "--" if success_rate is None else f"{success_rate:.2f}%"
        mean_time = summary["mean_time_ms"]
        time_text = "--" if mean_time is None else f"{mean_time:.3f} ms"
        cache = summary["superpoint_cache"]
        cache_status = "enabled" if cache["enabled"] else "disabled"
        cache_paths = ", ".join(cache["paths"]) or "--"
        def mean_text(field: str) -> str:
            """Format a nullable match-count mean."""
            value = summary[field]
            return "--" if value is None else f"{value:.3f}"

        method_name = "Binning" if self.translation_method == "binning" else "Displacement consensus"
        report = "\n".join([
            "# Translation Evaluation Report",
            "",
            f'- Model: {summary["model_info"]["name"]}',
            f"- Datasets: {', '.join(dataset_names)}",
            f'- Pairs: {summary["n_pairs"]} (valid {summary["n_valid"]}, invalid {summary["n_invalid"]})',
            f"- Translation estimator: {method_name}",
            f"- Estimator parameters: bin_size={self.bin_size:g} px, consensus_radius={self.consensus_radius:g} px, min_matches={self.min_matches}, min_inliers={self.min_inliers}, max_refinement_iterations={self.max_refinement_iterations}",
            f"- Mean Euclidean translation error: {error_text} (valid predictions only)",
            f'- Success rate within tolerance: {success_text} (threshold {self.trans_tol:g} original-image pixels; all pairs)',
            "- Success rates by translation-error threshold (all pairs):",
            *[
                f"  - Within {threshold:g} px: "
                f"{summary['success_metrics_by_threshold'][self._threshold_key(threshold)]['n_success']}/"
                f"{summary['n_pairs']} ({summary['success_metrics_by_threshold'][self._threshold_key(threshold)]['success_rate_percent']:.2f}%)"
                if summary['success_metrics_by_threshold'][self._threshold_key(threshold)]['success_rate_percent'] is not None
                else f"  - Within {threshold:g} px: --"
                for threshold in self.success_thresholds
            ],
            f"- Mean runtime per pair: {time_text} (including cache access when enabled and invalid predictions)",
            f"- SuperPoint feature cache: {cache_status} (requested={cache['requested']}, hits={cache['hits']}, misses={cache['misses']}, writes={cache['writes']}, rebuilds={cache['rebuilds']}, write_errors={cache['write_errors']})",
            f"- Feature cache directories: {cache_paths}",
            f"- Mean matches per successful pair: {mean_text('mean_matches_success')}",
            f"- Mean correct matches per successful pair: {mean_text('mean_correct_matches_success')}",
            f"- Mean matches per pair: {mean_text('mean_matches_all')}",
            f"- Mean correct matches per pair: {mean_text('mean_correct_matches_all')}",
            "",
        ])
        return report

    def _write_outputs(self, out: Path, summary: dict,
                       dataset_names: list[str], rows: list[dict], *,
                       include_pair_csv: bool = True) -> None:
        """Write summary reports and optional per-pair CSV details."""
        out.mkdir(parents=True, exist_ok=True)
        if include_pair_csv:
            with (out / "eval.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=_CSV_COLUMNS)
                writer.writeheader()
                csv_rows = [
                    {
                        **row,
                        "success_by_threshold": json.dumps(
                            row["success_by_threshold"], ensure_ascii=False
                        ),
                    }
                    for row in rows
                ]
                writer.writerows(csv_rows)
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out / "report.md").write_text(
            self._build_report(summary, dataset_names), encoding="utf-8"
        )

    def evaluate(
        self,
        dataset_folder: str | Path | list[str | Path] | tuple[str | Path, ...] | None = None,
        out_dir: str | Path | None = None,
    ) -> dict:
        """Evaluate all pairs and write the summary reports."""
        if dataset_folder is None:
            folders = [Path(config.DATASET_FOLDER)]
        elif isinstance(dataset_folder, (str, Path)):
            folders = [Path(dataset_folder)]
        else:
            folders = [Path(folder) for folder in dataset_folder]
        if not folders:
            raise ValueError("dataset_folder must not be an empty list")

        pairs: list[tuple[int, Path, Path, Path, np.ndarray]] = []
        for dataset_index, folder in enumerate(folders):
            if not folder.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {folder}")
            for name in _PAIR_FILES:
                if (folder / name).exists():
                    pairs.extend(
                        (dataset_index, folder, path0, path1, H)
                        for path0, path1, H in dataset_format.load_pairs(folder, name)
                    )
        if not pairs:
            raise RuntimeError(
                f"No train/val/test pairs found in datasets: {', '.join(map(str, folders))}"
            )

        caches: list[SuperPointFeatureCache | None] = [None] * len(folders)
        if self._superpoint_cache_active:
            fingerprint = _extractor_digest(self.model.extractor)
            caches = [
                SuperPointFeatureCache(folder, self.model.extractor,
                                       extractor_digest=fingerprint)
                for folder in folders
            ]

        rows = []
        rows_by_dataset = [[] for _ in folders]
        out = Path(out_dir) if out_dir is not None else folders[0] / "eval_output"
        out.mkdir(parents=True, exist_ok=True)
        (out / "evaluation.log").unlink(missing_ok=True)
        (out / "eval.csv").unlink(missing_ok=True)
        dataset_outs = [
            out / f"{index:02d}_{folder.name or folder.resolve().name or 'dataset'}"
            for index, folder in enumerate(folders, start=1)
        ]
        with ExitStack() as stack:
            logs = []
            for directory in dataset_outs:
                directory.mkdir(parents=True, exist_ok=True)
                logs.append(stack.enter_context(
                    (directory / "evaluation.log").open("w", encoding="utf-8", newline="\n")
                ))
            for dataset_index, folder, path0, path1, H in pairs:
                row = self._eval_pair(
                    folder, Path(path0), Path(path1), H,
                    feature_cache=caches[dataset_index],
                )
                rows.append(row)
                rows_by_dataset[dataset_index].append(row)
                line = self._format_pair_result(row, include_dataset=len(folders) > 1)
                logs[dataset_index].write(line + "\n")
                logs[dataset_index].flush()
                if self.verbose:
                    print(line, flush=True)
        dataset_names = [str(folder) for folder in folders]
        summary = self._summarize(rows, dataset_names, caches)
        self._write_outputs(out, summary, dataset_names, rows, include_pair_csv=False)
        for folder, dataset_rows, dataset_out, cache in zip(
            folders, rows_by_dataset, dataset_outs, caches
        ):
            dataset_name = [str(folder)]
            dataset_summary = self._summarize(dataset_rows, dataset_name, [cache])
            self._write_outputs(dataset_out, dataset_summary, dataset_name, dataset_rows)
        if self.verbose:
            print(self._build_report(summary, dataset_names))
            print(f"[saved] {out}")
        return summary


def evaluate(
    model: Any,
    dataset_folder: str | Path | list[str | Path] | tuple[str | Path, ...] | None = None,
    *,
    trans_tol: float | None = None,
    success_thresholds: Sequence[float] | None = None,
    min_matches: int | None = None,
    bin_size: float | None = None,
    translation_method: str | None = None,
    consensus_radius: float | None = None,
    min_inliers: int | None = None,
    max_refinement_iterations: int | None = None,
    max_edge: int | None | object = _DEFAULT,
    superpoint_cache: bool | None = None,
    out_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    """Evaluate image pairs with the configured model and metric settings."""
    evaluator = StitchEvaluator(
        model, trans_tol=trans_tol, success_thresholds=success_thresholds,
        min_matches=min_matches,
        bin_size=bin_size, translation_method=translation_method,
        consensus_radius=consensus_radius, min_inliers=min_inliers,
        max_refinement_iterations=max_refinement_iterations,
        max_edge=max_edge, superpoint_cache=superpoint_cache, verbose=verbose,
    )
    return evaluator.evaluate(dataset_folder, out_dir)


__all__ = ["StitchEvaluator", "evaluate"]
