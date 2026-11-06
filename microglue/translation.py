"""Translation estimators for image-pair matching."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TranslationEstimate:
    """Store a translation estimate and its consensus diagnostics."""

    translation: tuple[float, float] | None
    n_finite_matches: int
    n_inliers: int | None = None
    inlier_ratio: float | None = None
    residual_median_px: float | None = None
    residual_mean_px: float | None = None
    reason: str | None = None


def _match_offsets(pts0: np.ndarray, pts1: np.ndarray) -> np.ndarray:
    """Validate matched point arrays and return their finite offsets."""
    a = np.asarray(pts0, dtype=np.float64)
    b = np.asarray(pts1, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2 or b.shape != a.shape:
        raise ValueError("pts0 and pts1 must be [N, 2] arrays with the same shape")
    offsets = a - b
    return offsets[np.isfinite(offsets).all(axis=1)]


def _positive_int(value: int, name: str) -> int:
    """Validate and normalize a positive integer parameter."""
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def estimate_translation(
    pts0: np.ndarray,
    pts1: np.ndarray,
    *,
    bin_size: float = 5.0,
    min_matches: int = 3,
) -> tuple[float, float] | None:
    """Estimate image-1 placement from matched point coordinates."""
    if not np.isfinite(bin_size) or bin_size <= 0:
        raise ValueError("bin_size must be finite and positive")
    if isinstance(min_matches, bool) or int(min_matches) != min_matches or min_matches < 1:
        raise ValueError("min_matches must be a positive integer")

    min_matches = _positive_int(min_matches, "min_matches")
    offsets = _match_offsets(pts0, pts1)
    if len(offsets) < min_matches:
        return None

    bins = np.floor(offsets / bin_size + 0.5).astype(np.int64)
    _, inverse, counts = np.unique(
        bins, axis=0, return_inverse=True, return_counts=True
    )
    selected = offsets[inverse == int(np.argmax(counts))]
    dx, dy = np.median(selected, axis=0)
    return float(dx), float(dy)


def estimate_translation_consensus(
    pts0: np.ndarray,
    pts1: np.ndarray,
    *,
    radius: float = 5.0,
    min_matches: int = 3,
    min_inliers: int = 3,
    max_refinement_iterations: int = 20,
) -> TranslationEstimate:
    """Estimate translation by deterministic consensus and median refinement."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("consensus_radius must be finite and positive")
    min_matches = _positive_int(min_matches, "min_matches")
    min_inliers = _positive_int(min_inliers, "min_inliers")
    max_refinement_iterations = _positive_int(
        max_refinement_iterations, "max_refinement_iterations"
    )

    offsets = _match_offsets(pts0, pts1)
    n_finite = len(offsets)
    if n_finite < min_matches:
        return TranslationEstimate(
            None, n_finite, reason=f"Insufficient finite matches ({n_finite} < {min_matches})"
        )

    initial_supports = [
        np.flatnonzero(np.linalg.norm(offsets - candidate, axis=1) <= radius)
        for candidate in offsets
    ]
    initial_counts = np.fromiter(
        (len(support) for support in initial_supports), dtype=np.int64
    )
    max_initial_count = int(initial_counts.max())
    seed_indices = np.flatnonzero(initial_counts == max_initial_count)
    refined: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    failed = False

    for seed_index in seed_indices:
        support = initial_supports[int(seed_index)]
        visited: set[tuple[int, ...]] = set()
        converged = False
        center = offsets[int(seed_index)]
        for _ in range(max_refinement_iterations):
            support_key = tuple(int(index) for index in support)
            if support_key in visited:
                failed = True
                break
            visited.add(support_key)
            center = np.median(offsets[support], axis=0)
            updated = np.flatnonzero(
                np.linalg.norm(offsets - center, axis=1) <= radius
            )
            if updated.size == 0:
                failed = True
                break
            if np.array_equal(updated, support):
                converged = True
                break
            support = updated
        if not converged:
            failed = True
            continue
        residuals = np.linalg.norm(offsets[support] - center, axis=1)
        refined.append((int(seed_index), center, support, residuals))

    if not refined:
        return TranslationEstimate(
            None,
            n_finite,
            n_inliers=max_initial_count,
            inlier_ratio=max_initial_count / n_finite,
            reason="Support set cycled or did not converge within the iteration limit" if failed else "No stable support set",
        )

    max_final_count = max(len(item[2]) for item in refined)
    finalists = [item for item in refined if len(item[2]) == max_final_count]
    if max_final_count < min_inliers:
        selected = min(
            finalists,
            key=lambda item: (
                float(np.median(item[3])),
                float(np.mean(item[3])),
                item[0],
            ),
        )
        residuals = selected[3]
        return TranslationEstimate(
            None,
            n_finite,
            n_inliers=max_final_count,
            inlier_ratio=max_final_count / n_finite,
            residual_median_px=float(np.median(residuals)),
            residual_mean_px=float(np.mean(residuals)),
            reason=f"Insufficient inliers ({max_final_count} < {min_inliers})",
        )
    centers = [item[1] for item in finalists]
    if any(
        np.linalg.norm(centers[i] - centers[j]) > radius
        for i in range(len(centers))
        for j in range(i + 1, len(centers))
    ):
        best_residuals = min(
            (item[3] for item in finalists),
            key=lambda values: (float(np.median(values)), float(np.mean(values))),
        )
        return TranslationEstimate(
            None,
            n_finite,
            n_inliers=max_final_count,
            inlier_ratio=max_final_count / n_finite,
            residual_median_px=float(np.median(best_residuals)),
            residual_mean_px=float(np.mean(best_residuals)),
            reason="Multiple maximum-support translation modes are separated by more than the radius",
        )

    selected = min(
        finalists,
        key=lambda item: (
            float(np.median(item[3])),
            float(np.mean(item[3])),
            item[0],
        ),
    )
    seed_index, center, support, residuals = selected
    del seed_index
    inlier_count = len(support)
    residual_median = float(np.median(residuals))
    residual_mean = float(np.mean(residuals))
    dx, dy = center
    return TranslationEstimate(
        (float(dx), float(dy)),
        n_finite,
        n_inliers=inlier_count,
        inlier_ratio=inlier_count / n_finite,
        residual_median_px=residual_median,
        residual_mean_px=residual_mean,
    )


__all__ = [
    "TranslationEstimate",
    "estimate_translation",
    "estimate_translation_consensus",
]
