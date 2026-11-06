"""Merge and repartition standard pair datasets."""

from collections import OrderedDict
from fractions import Fraction
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from typing import Mapping

import numpy as np

from microglue import config, dataset_format


_PAIR_SUFFIX = "_pairs.txt"
_CACHE_DIR = "feature_cache"
_STANDARD_SPLITS = ("train", "val", "test")


def _split_name(value: str) -> str:
    """Validate and return a split name usable in a pair-list filename."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Split names must be nonempty strings")
    name = value.strip()
    if name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"Invalid split name: {value!r}")
    return name


def _dataset_target(output_root: str | Path, name: str) -> Path:
    """Resolve a dataset name beneath its output root."""
    name = _split_name(name)
    if name.endswith(_PAIR_SUFFIX):
        raise ValueError(f"Dataset name cannot end with {_PAIR_SUFFIX!r}")
    return Path(output_root).expanduser().resolve() / name


def _is_within(path: Path, other: Path) -> bool:
    """Return whether either path contains the other."""
    try:
        path.relative_to(other)
        return True
    except ValueError:
        pass
    try:
        other.relative_to(path)
        return True
    except ValueError:
        return False


def _image_relative_path(value: str, dataset: Path) -> PurePosixPath:
    """Validate a pair image reference and return its relative path."""
    normalized = value.replace("\\", "/")
    relative = PurePosixPath(normalized)
    if (relative.is_absolute() or not relative.parts
            or relative.parts[0] != dataset_format.IMAGE_DIR
            or ".." in relative.parts):
        raise ValueError(f"Invalid image reference in {dataset}: {value!r}")
    path = dataset.joinpath(*relative.parts)
    if not path.is_file():
        raise FileNotFoundError(f"Pair image does not exist: {path}")
    return relative


def _load_dataset(folder: str | Path) -> tuple[Path, OrderedDict[str, list[tuple[str, str, np.ndarray]]]]:
    """Load and validate every split and referenced image in a dataset."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {root}")
    splits: OrderedDict[str, list[tuple[str, str, np.ndarray]]] = OrderedDict()
    for pair_file in sorted(root.glob(f"*{_PAIR_SUFFIX}"), key=lambda p: p.name):
        split = _split_name(pair_file.name[:-len(_PAIR_SUFFIX)])
        rows: list[tuple[str, str, np.ndarray]] = []
        for line_number, line in enumerate(
            pair_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                parsed = dataset_format.parse_pair_line(line)
            except (ValueError, OverflowError) as exc:
                raise ValueError(
                    f"Invalid pair row at {pair_file}:{line_number}"
                ) from exc
            if parsed is None:
                raise ValueError(f"Invalid pair row at {pair_file}:{line_number}")
            img0, img1, homography = parsed
            _image_relative_path(img0, root)
            _image_relative_path(img1, root)
            rows.append((img0, img1, homography))
        splits[split] = rows
    for split in _STANDARD_SPLITS:
        splits.setdefault(split, [])
    return root, splits


def _load_info(folder: Path) -> dict:
    """Read optional dataset metadata for preservation during repartitioning."""
    path = folder / dataset_format.INFO_FILE
    if not path.is_file():
        return {}
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Invalid dataset metadata: {path}") from exc
    if not isinstance(info, dict):
        raise ValueError(f"Dataset metadata must be a JSON object: {path}")
    return info


def _normalize_ratios(ratios: Mapping[str, float]) -> OrderedDict[str, Fraction]:
    """Validate and normalize nonnegative split weights."""
    if not isinstance(ratios, Mapping) or not ratios:
        raise ValueError("ratios must be a nonempty mapping")
    result: OrderedDict[str, Fraction] = OrderedDict()
    for raw_name, raw_weight in ratios.items():
        name = _split_name(raw_name)
        if name.endswith(_PAIR_SUFFIX):
            raise ValueError(f"Split name cannot end with {_PAIR_SUFFIX!r}")
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Ratio for {name!r} must be finite and nonnegative") from exc
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"Ratio for {name!r} must be finite and nonnegative")
        result[name] = Fraction(str(weight))
    total = sum(result.values(), Fraction(0))
    if total == 0:
        raise ValueError("At least one split ratio must be positive")
    return OrderedDict((name, weight / total) for name, weight in result.items())


def _allocate_counts(
    num_pairs: int, ratios: Mapping[str, Fraction]
) -> OrderedDict[str, int]:
    """Allocate pair counts with largest-remainder rounding."""
    counts: OrderedDict[str, int] = OrderedDict()
    remainders: dict[str, Fraction] = {}
    for name, ratio in ratios.items():
        quota = num_pairs * ratio
        count = quota.numerator // quota.denominator
        counts[name] = count
        remainders[name] = quota - count
    remaining = num_pairs - sum(counts.values())
    priority = sorted(ratios, key=lambda name: (-remainders[name], list(ratios).index(name)))
    for name in priority[:remaining]:
        counts[name] += 1
    return counts


def _safe_output_target(
    target: Path, sources: list[Path], *, allow_source_target: bool
) -> None:
    """Reject output paths that overlap source dataset trees."""
    for source in sources:
        if target == source and allow_source_target:
            continue
        if _is_within(target, source):
            raise ValueError(f"Output path overlaps a source dataset: {target} / {source}")


def _copy_single_dataset_images(
    source: Path,
    splits: Mapping[str, list[tuple[str, str, np.ndarray]]],
    destination: Path,
) -> dict[str, str]:
    """Copy referenced images from one dataset without changing paths."""
    references = dict.fromkeys(
        image for rows in splits.values() for row in rows for image in row[:2]
    )
    mapping: dict[str, str] = {}
    for reference in references:
        relative = _image_relative_path(reference, source)
        target = destination.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source.joinpath(*relative.parts), target)
        mapping[reference] = relative.as_posix()
    return mapping


def _rewrite_rows(
    rows: list[tuple[str, str, np.ndarray]], mapping: Mapping[str, str]
) -> list[str]:
    """Rewrite pair rows with copied image paths."""
    return [
        dataset_format.format_pair_line(mapping[img0], mapping[img1], homography)
        for img0, img1, homography in rows
    ]


def _write_stage(
    stage: Path,
    split_rows: Mapping[str, list[tuple[str, str, np.ndarray]]],
    mapping: Mapping[str, str],
    info: dict,
) -> None:
    """Write split lists and metadata into a prepared output directory."""
    counts = {name: len(rows) for name, rows in split_rows.items()}
    for name in _STANDARD_SPLITS:
        counts.setdefault(name, 0)
    for name in dict.fromkeys((*_STANDARD_SPLITS, *split_rows.keys())):
        dataset_format.write_pair_lines(
            stage / f"{name}{_PAIR_SUFFIX}",
            _rewrite_rows(split_rows.get(name, []), mapping),
        )
    info.update({
        "num_pairs": sum(counts.values()),
        "split_counts": counts,
    })
    info.update({f"{name}_pairs": count for name, count in counts.items()})
    (stage / dataset_format.INFO_FILE).write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _publish_stage(target: Path, stage: Path, *, replace_images: bool) -> None:
    """Replace managed dataset files and roll back if publication fails."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target_existed = target.exists()
    if target_existed and not target.is_dir():
        raise NotADirectoryError(f"Dataset target is not a directory: {target}")
    target.mkdir(parents=True, exist_ok=True)
    backup = stage / ".backup"

    staged_pairs = {path.name: path for path in stage.glob(f"*{_PAIR_SUFFIX}")}
    managed_names = set(staged_pairs)
    managed_names.add(dataset_format.INFO_FILE)
    if replace_images:
        managed_names.add(dataset_format.IMAGE_DIR)
    managed_names.add(_CACHE_DIR)

    existing_pair_names = {path.name for path in target.glob(f"*{_PAIR_SUFFIX}")}
    names_to_backup = managed_names | existing_pair_names
    backed_up: list[str] = []
    installed: list[str] = []
    try:
        backup.mkdir()
        for name in sorted(names_to_backup):
            old = target / name
            if old.exists():
                saved = backup / name
                saved.parent.mkdir(parents=True, exist_ok=True)
                os.replace(old, saved)
                backed_up.append(name)
        new_names = list(staged_pairs) + [dataset_format.INFO_FILE]
        if replace_images:
            new_names.append(dataset_format.IMAGE_DIR)
        for name in new_names:
            os.replace(stage / name, target / name)
            installed.append(name)
    except Exception:
        for name in reversed(installed):
            path = target / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        for name in reversed(backed_up):
            saved = backup / name
            if saved.exists():
                os.replace(saved, target / name)
        if not target_existed and target.exists() and not any(target.iterdir()):
            target.rmdir()
        raise


def _run_staged(
    target: Path,
    split_rows: Mapping[str, list[tuple[str, str, np.ndarray]]],
    info: dict,
    image_writer,
    *,
    replace_images: bool,
) -> Path:
    """Prepare all output files before publishing them to the target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{target.name}.stage-", dir=target.parent) as temp:
        stage = Path(temp)
        (stage / dataset_format.IMAGE_DIR).mkdir()
        mapping = image_writer(stage)
        _write_stage(stage, split_rows, mapping, info)
        _publish_stage(target, stage, replace_images=replace_images)
    return target


def merge_datasets(
    dataset_folders: list[str | Path],
    name: str,
    *,
    output_root: str | Path | None = None,
) -> Path:
    """Merge datasets by appending pair rows with matching split names."""
    if not dataset_folders:
        raise ValueError("dataset_folders must contain at least one dataset")
    loaded = [_load_dataset(folder) for folder in dataset_folders]
    roots = [root for root, _ in loaded]
    if output_root is None:
        output_root = roots[0].parent
    target = _dataset_target(output_root, name)
    _safe_output_target(target, roots, allow_source_target=False)

    split_rows: OrderedDict[str, list[tuple[str, str, np.ndarray]]] = OrderedDict()
    for _, splits in loaded:
        for split in splits:
            split_rows.setdefault(split, [])
    for split in _STANDARD_SPLITS:
        split_rows.setdefault(split, [])
    for _, splits in loaded:
        for split, rows in splits.items():
            split_rows[split].extend(rows)

    # Rewrite source-specific rows before staging so colliding filenames remain distinct.
    used: set[str] = set()
    rewritten_splits: OrderedDict[str, list[tuple[str, str, np.ndarray]]] = OrderedDict(
        (split, []) for split in split_rows
    )
    image_plan: list[tuple[Path, str, str]] = []
    for source_index, (root, splits) in enumerate(loaded):
        source_rows = [row for rows in splits.values() for row in rows]
        references = dict.fromkeys(image for row in source_rows for image in row[:2])
        mapping: dict[str, str] = {}
        for reference in references:
            relative = _image_relative_path(reference, root)
            candidate = relative.as_posix()
            if candidate in used:
                original = PurePosixPath(candidate)
                base = f"{source_index}_{original.stem}"
                candidate = (original.parent / f"{base}{original.suffix}").as_posix()
                serial = 1
                while candidate in used:
                    candidate = (original.parent / f"{base}_{serial}{original.suffix}").as_posix()
                    serial += 1
            used.add(candidate)
            mapping[reference] = candidate
            image_plan.append((root.joinpath(*relative.parts), candidate, reference))
        for split, rows in splits.items():
            rewritten_splits[split].extend(
                (mapping[a], mapping[b], homography) for a, b, homography in rows
            )

    def write_images(dataset_dir: Path) -> dict[str, str]:
        for source_path, destination, _ in image_plan:
            target_path = dataset_dir.joinpath(*PurePosixPath(destination).parts)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_path)
        return {
            image: image
            for rows in rewritten_splits.values()
            for row in rows
            for image in row[:2]
        }

    return _run_staged(
        target,
        rewritten_splits,
        {"sources": [str(root) for root in roots], "operation": "merge"},
        write_images,
        replace_images=True,
    )


def _destination_for_resplit(
    source: Path, name: str, output_root: str | Path | None
) -> Path:
    """Resolve a resplit target while allowing same-path in-place updates."""
    root = source.parent if output_root is None else Path(output_root).expanduser()
    target = _dataset_target(root, name)
    _safe_output_target(target, [source], allow_source_target=True)
    return target


def _ratios_to_rows(
    rows: list[tuple[str, str, np.ndarray]],
    ratios: OrderedDict[str, Fraction],
    seed: int,
) -> OrderedDict[str, list[tuple[str, str, np.ndarray]]]:
    """Shuffle and distribute pair rows according to split weights."""
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(rows))
    shuffled = [rows[int(index)] for index in permutation]
    counts = _allocate_counts(len(shuffled), ratios)
    result: OrderedDict[str, list[tuple[str, str, np.ndarray]]] = OrderedDict()
    offset = 0
    for name, count in counts.items():
        result[name] = shuffled[offset:offset + count]
        offset += count
    return result


def random_resplit_dataset(
    dataset_folder: str | Path,
    ratios: Mapping[str, float],
    name: str,
    *,
    output_root: str | Path | None = None,
    seed: int | None = None,
) -> Path:
    """Randomly redistribute all dataset pairs into named splits."""
    seed = config.SEED if seed is None else int(seed)
    source, old_splits = _load_dataset(dataset_folder)
    target = _destination_for_resplit(source, name, output_root)
    normalized = _normalize_ratios(ratios)
    rows = [row for values in old_splits.values() for row in values]
    new_splits = _ratios_to_rows(rows, normalized, seed)
    inplace = target == source

    def write_images(image_dir: Path) -> dict[str, str]:
        if inplace:
            return {
                reference: reference
                for values in new_splits.values()
                for row in values
                for reference in row[:2]
            }
        return _copy_single_dataset_images(source, new_splits, image_dir)

    return _run_staged(
        target,
        new_splits,
        {
            **_load_info(source),
            "source": str(source),
            "operation": "random_resplit",
            "seed": seed,
            "split_ratios": {key: float(value) for key, value in normalized.items()},
        },
        write_images,
        replace_images=not inplace,
    )


def _directed_rules(
    operations: Mapping[str, str | Mapping[str, float]],
    available_splits: Mapping[str, list[tuple[str, str, np.ndarray]]],
) -> OrderedDict[str, str | OrderedDict[str, Fraction]]:
    """Validate directed split operations against the available source splits."""
    if not isinstance(operations, Mapping) or not operations:
        raise ValueError("operations must be a nonempty mapping")
    rules: OrderedDict[str, str | OrderedDict[str, Fraction]] = OrderedDict()
    for raw_source, operation in operations.items():
        source = _split_name(raw_source)
        if source not in available_splits:
            raise ValueError(f"Unknown source split: {source!r}")
        if isinstance(operation, str):
            destination = _split_name(operation)
            rules[source] = destination
        elif isinstance(operation, Mapping):
            ratios = _normalize_ratios(operation)
            rules[source] = ratios
        else:
            raise ValueError(
                f"Operation for {source!r} must be a destination name or ratio mapping"
            )
    return rules


def directed_resplit_dataset(
    dataset_folder: str | Path,
    operations: Mapping[str, str | Mapping[str, float]],
    name: str,
    *,
    output_root: str | Path | None = None,
    seed: int | None = None,
) -> Path:
    """Move or ratio-split selected source splits while retaining other splits."""
    seed = config.SEED if seed is None else int(seed)
    source, old_splits = _load_dataset(dataset_folder)
    target = _destination_for_resplit(source, name, output_root)
    rules = _directed_rules(operations, old_splits)
    new_splits: OrderedDict[str, list[tuple[str, str, np.ndarray]]] = OrderedDict(
        (split, list(rows)) for split, rows in old_splits.items()
    )
    for source_split in rules:
        new_splits[source_split] = []
    rng = np.random.default_rng(seed)
    for source_split, rule in rules.items():
        source_rows = list(old_splits[source_split])
        if isinstance(rule, str):
            new_splits.setdefault(rule, []).extend(source_rows)
            continue
        permutation = rng.permutation(len(source_rows))
        shuffled = [source_rows[int(index)] for index in permutation]
        counts = _allocate_counts(len(shuffled), rule)
        offset = 0
        for destination, count in counts.items():
            new_splits.setdefault(destination, []).extend(shuffled[offset:offset + count])
            offset += count

    inplace = target == source

    def write_images(image_dir: Path) -> dict[str, str]:
        if inplace:
            return {
                reference: reference
                for values in new_splits.values()
                for row in values
                for reference in row[:2]
            }
        return _copy_single_dataset_images(source, new_splits, image_dir)

    operation_info = {
        key: value if isinstance(value, str)
        else {name: float(weight) for name, weight in value.items()}
        for key, value in rules.items()
    }
    return _run_staged(
        target,
        new_splits,
        {
            **_load_info(source),
            "source": str(source),
            "operation": "directed_resplit",
            "seed": seed,
            "rules": operation_info,
        },
        write_images,
        replace_images=not inplace,
    )


__all__ = [
    "merge_datasets",
    "random_resplit_dataset",
    "directed_resplit_dataset",
]
