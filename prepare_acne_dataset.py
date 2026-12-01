"""Prepare and validate YOLO data from ACNE04 or existing local YOLO labels."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import numbers
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_DATASET = "Layered-Labs/ACNE04"


@dataclass(frozen=True)
class AcneRecord:
    file_name: str
    source_split: str
    width: int
    height: int
    boxes: tuple[tuple[int, int, int, int], ...]
    pixel_digest: str


@dataclass(frozen=True)
class ValidatedAcneRecord(AcneRecord):
    image: Image.Image


def validate_label_file(path: Path) -> int:
    box_count = 0
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{path}:{line_number}: expected class_id x_center y_center width height.")
        try:
            class_id = int(values[0])
            x_center, y_center, width, height = map(float, values[1:])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: label values must be numeric.") from exc
        if class_id != 0:
            raise ValueError(f"{path}:{line_number}: expected only class ID 0 (acne_lesion).")
        if not all(math.isfinite(value) for value in (x_center, y_center, width, height)):
            raise ValueError(f"{path}:{line_number}: coordinates must be finite.")
        if (
            width <= 0
            or height <= 0
            or x_center < 0
            or x_center > 1
            or y_center < 0
            or y_center > 1
            or x_center - width / 2 < -1e-6
            or x_center + width / 2 > 1 + 1e-6
            or y_center - height / 2 < -1e-6
            or y_center + height / 2 > 1 + 1e-6
        ):
            raise ValueError(f"{path}:{line_number}: box must fit within normalized image bounds.")
        box_count += 1
    return box_count


def pixel_box_to_yolo(
    box: tuple[int, int, int, int], width: int, height: int
) -> tuple[float, float, float, float]:
    """Convert source pixel-coordinate bounds to normalized YOLO center/size values."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    xmin, ymin, xmax, ymax = box
    if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
        raise ValueError(f"Invalid pixel box {box} for image dimensions {width}x{height}.")
    return (
        (xmin + xmax) / (2 * width),
        (ymin + ymax) / (2 * height),
        (xmax - xmin) / width,
        (ymax - ymin) / height,
    )


def validate_hf_record(row: dict[str, Any], row_index: int = 0) -> ValidatedAcneRecord:
    location = f"ACNE04 row {row_index}"
    file_name = row.get("file_name")
    if not isinstance(file_name, str) or not file_name.strip():
        raise ValueError(f"{location}: missing file_name.")
    relative_path = Path(file_name)
    if (
        relative_path.name != file_name
        or relative_path.suffix.lower() not in IMAGE_SUFFIXES
    ):
        raise ValueError(f"{location}: file_name must be a supported image basename.")

    image = row.get("image")
    if not isinstance(image, Image.Image):
        raise ValueError(f"{location} ({file_name}): image is missing or could not be decoded.")
    try:
        image.load()
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError(f"{location} ({file_name}): image could not be decoded.") from exc
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"{location} ({file_name}): image dimensions must be positive.")

    source_split = row.get("split")
    fold_zero_split = row.get("fold_0_split")
    if source_split not in {"train", "test"} or fold_zero_split != source_split:
        raise ValueError(
            f"{location} ({file_name}): expected canonical split and fold_0_split "
            "to agree as train or test."
        )

    annotations = row.get("lesion_boxes")
    if not isinstance(annotations, dict):
        raise ValueError(f"{location} ({file_name}): lesion_boxes must be a coordinate mapping.")
    coordinates: dict[str, list[Any]] = {}
    for key in ("xmin", "ymin", "xmax", "ymax"):
        values = annotations.get(key)
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{location} ({file_name}): lesion_boxes.{key} must be a list.")
        coordinates[key] = list(values)
    lengths = {len(values) for values in coordinates.values()}
    if len(lengths) != 1:
        raise ValueError(f"{location} ({file_name}): lesion_boxes coordinate lists have mismatched lengths.")

    box_count = next(iter(lengths))
    annotated_count = row.get("num_lesions_annotated")
    if (
        isinstance(annotated_count, bool)
        or not isinstance(annotated_count, numbers.Integral)
        or annotated_count != box_count
    ):
        raise ValueError(
            f"{location} ({file_name}): num_lesions_annotated does not match lesion_boxes."
        )

    boxes: list[tuple[int, int, int, int]] = []
    for index in range(box_count):
        values = tuple(coordinates[key][index] for key in ("xmin", "ymin", "xmax", "ymax"))
        if any(isinstance(value, bool) or not isinstance(value, numbers.Integral) for value in values):
            raise ValueError(f"{location} ({file_name}): box {index} coordinates must be integers.")
        box = tuple(int(value) for value in values)
        try:
            pixel_box_to_yolo(box, width, height)
        except ValueError as exc:
            raise ValueError(f"{location} ({file_name}): {exc}") from exc
        boxes.append(box)

    rgb = image.convert("RGB")
    try:
        digest = hashlib.sha256(
            f"{width}x{height}:".encode("ascii") + rgb.tobytes()
        ).hexdigest()
    finally:
        rgb.close()
    return ValidatedAcneRecord(
        file_name=file_name,
        source_split=source_split,
        width=width,
        height=height,
        boxes=tuple(boxes),
        pixel_digest=digest,
        image=image,
    )


def _write_image(image: Image.Image, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    image_format = image.format
    if image_format is None:
        image_format = Image.registered_extensions().get(destination.suffix.lower())
    if image_format is None:
        raise ValueError(f"Unsupported image format for {destination.name}.")
    save_options: dict[str, Any] = {}
    if image_format.upper() in {"JPEG", "JPG"}:
        save_options.update(quality=95, subsampling=0)
    image.save(destination, format=image_format, **save_options)


def _write_dataset_yaml(
    output_dir: Path, include_test: bool, dataset_root: Path | None = None
) -> None:
    root = dataset_root or output_dir
    yaml_lines = [
        f"path: {json.dumps(root.resolve().as_posix())}",
        "train: images/train",
        "val: images/val",
    ]
    if include_test:
        yaml_lines.append("test: images/test")
    yaml_lines.extend(("names:", "  0: acne_lesion", ""))
    (output_dir / "acne_dataset.yaml").write_text("\n".join(yaml_lines), encoding="utf-8")


def prepare_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[int, int]:
    """Keep support for locally prepared YOLO labels used by the original workflow."""
    images_dir = images_dir.expanduser().resolve()
    labels_dir = labels_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError("Both the images and YOLO labels directories must exist.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {output_dir}")

    images = sorted(
        path for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) < 2:
        raise ValueError("At least two annotated images are needed for train/validation splits.")

    pairs: list[tuple[Path, Path, Path]] = []
    for image_path in images:
        relative = image_path.relative_to(images_dir)
        label_path = (labels_dir / relative).with_suffix(".txt")
        if not label_path.is_file():
            raise ValueError(f"Missing YOLO annotation file for {relative}: {label_path}")
        try:
            with Image.open(image_path) as image:
                image.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Invalid image file: {image_path}") from exc
        validate_label_file(label_path)
        pairs.append((image_path, label_path, relative))

    shuffled = pairs.copy()
    random.Random(seed).shuffle(shuffled)
    validation_count = min(
        len(shuffled) - 1,
        max(1, round(len(shuffled) * validation_fraction)),
    )
    validation = shuffled[:validation_count]
    training = shuffled[validation_count:]

    for split_name, split_pairs in (("train", training), ("val", validation)):
        for image_path, label_path, relative in split_pairs:
            destination_image = output_dir / "images" / split_name / relative
            destination_label = output_dir / "labels" / split_name / relative.with_suffix(".txt")
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, destination_image)
            shutil.copy2(label_path, destination_label)

    _write_dataset_yaml(output_dir, include_test=False)
    return len(training), len(validation)


def _perceptual_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(
            image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
    positions = np.arange(32)
    basis = np.cos(np.pi * (2 * positions[None, :] + 1) * positions[:, None] / 64)
    basis[0] *= math.sqrt(1 / 32)
    basis[1:] *= math.sqrt(2 / 32)
    coefficients = (basis @ pixels @ basis.T)[:8, :8].reshape(-1)[1:]
    median = float(np.median(coefficients))
    result = 0
    for coefficient in coefficients:
        result = (result << 1) | int(coefficient > median)
    return result


def resplit_prepared_dataset(
    source_dir: Path,
    output_dir: Path,
    train_fraction: float = 0.5,
    seed: int = 42,
    near_duplicate_distance: int = 4,
) -> dict[str, dict[str, int]]:
    """Create a new grouped train/validation split while preserving the held-out test set."""
    if not 0 < train_fraction < 1:
        raise ValueError("Training fraction must be between 0 and 1.")
    if not 0 <= near_duplicate_distance <= 64:
        raise ValueError("Near-duplicate distance must be between 0 and 64.")

    source_dir = source_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if source_dir == output_dir or source_dir in output_dir.parents:
        raise ValueError("Output directory must not be inside the source dataset.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {output_dir}")

    source_counts = validate_prepared_dataset(
        source_dir, preview_count=0, write_previews=False
    )
    source_yaml = source_dir / "acne_dataset.yaml"
    import yaml

    config = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    if "test" not in config:
        raise ValueError("The source dataset must include a held-out test split.")
    dataset_root = Path(config.get("path", source_dir))
    if not dataset_root.is_absolute():
        dataset_root = (source_dir / dataset_root).resolve()

    records: list[tuple[str, Path, Path, int, int]] = []
    hashes: list[int] = []
    for split in ("train", "val", "test"):
        image_dir = Path(config[split])
        if not image_dir.is_absolute():
            image_dir = dataset_root / image_dir
        labels_dir = dataset_root / "labels" / split
        for image_path in sorted(
            path for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ):
            relative = image_path.relative_to(image_dir)
            label_path = labels_dir / relative.with_suffix(".txt")
            box_count = validate_label_file(label_path)
            records.append((split, image_path, label_path, box_count, len(hashes)))
            hashes.append(_perceptual_hash(image_path))

    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for first in range(len(records)):
        for second in range(first + 1, len(records)):
            if (hashes[first] ^ hashes[second]).bit_count() <= near_duplicate_distance:
                first_root = find(first)
                second_root = find(second)
                if first_root != second_root:
                    parents[second_root] = first_root

    grouped: dict[int, list[int]] = {}
    for index in range(len(records)):
        grouped.setdefault(find(index), []).append(index)

    eligible_groups: list[list[int]] = []
    excluded_indices: set[int] = set()
    for group in grouped.values():
        if any(records[index][0] == "test" for index in group):
            excluded_indices.update(
                index for index in group if records[index][0] != "test"
            )
        else:
            eligible_groups.append(group)

    eligible_count = sum(len(group) for group in eligible_groups)
    if eligible_count < 2:
        raise ValueError("Fewer than two eligible non-test images remain after duplicate checks.")

    rng = random.Random(seed)
    rng.shuffle(eligible_groups)
    target_train_count = round(eligible_count * train_fraction)
    reachable: dict[int, tuple[int, int] | None] = {0: None}
    for group_index, group in enumerate(eligible_groups):
        for count in list(reachable):
            new_count = count + len(group)
            if new_count <= eligible_count and new_count not in reachable:
                reachable[new_count] = (count, group_index)
    train_count = min(
        reachable,
        key=lambda count: (abs(count - target_train_count), count),
    )
    train_group_indices: set[int] = set()
    cursor = train_count
    while cursor:
        previous = reachable[cursor]
        if previous is None:
            raise RuntimeError("Could not reconstruct the deterministic split.")
        cursor, group_index = previous
        train_group_indices.add(group_index)
    train_indices = {
        index
        for group_index, group in enumerate(eligible_groups)
        if group_index in train_group_indices
        for index in group
    }
    val_indices = {
        index
        for group_index, group in enumerate(eligible_groups)
        if group_index not in train_group_indices
        for index in group
    }
    test_indices = {index for index, record in enumerate(records) if record[0] == "test"}

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".acne04-resplit-", dir=output_dir.parent
    ) as temporary_directory:
        prepared_dir = Path(temporary_directory) / "prepared"
        counts = {
            split: {"images": 0, "boxes": 0}
            for split in ("train", "val", "test")
        }
        excluded_boxes = 0
        for index, (source_split, image_path, label_path, box_count, _) in enumerate(records):
            if index in excluded_indices:
                excluded_boxes += box_count
                continue
            split = (
                "train" if index in train_indices
                else "val" if index in val_indices
                else "test"
            )
            relative_image = image_path.relative_to(
                Path(config[source_split])
                if Path(config[source_split]).is_absolute()
                else dataset_root / config[source_split]
            )
            destination_image = prepared_dir / "images" / split / relative_image
            destination_label = (
                prepared_dir / "labels" / split / relative_image.with_suffix(".txt")
            )
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, destination_image)
            shutil.copy2(label_path, destination_label)
            counts[split]["images"] += 1
            counts[split]["boxes"] += box_count

        _write_dataset_yaml(
            prepared_dir, include_test=True, dataset_root=output_dir
        )
        metadata_path = source_dir / "acne_dataset_metadata.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.is_file()
            else {}
        )
        metadata.update(
            {
                "source_dataset_directory": str(source_dir),
                "source_prepared_splits": source_counts,
                "split_method": "deterministic perceptual-hash grouped split",
                "train_fraction": train_fraction,
                "seed": seed,
                "near_duplicate_hash": "64-bit grayscale DCT perceptual hash",
                "near_duplicate_max_hamming_distance": near_duplicate_distance,
                "excluded_near_duplicates_of_test": {
                    "images": len(excluded_indices),
                    "boxes": excluded_boxes,
                },
                "prepared_splits": counts,
            }
        )
        (prepared_dir / "acne_dataset_metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if output_dir.exists():
            output_dir.rmdir()
        shutil.move(str(prepared_dir), str(output_dir))

    validate_dataset_yaml(
        output_dir / "acne_dataset.yaml", preview_count=0, write_previews=False
    )
    return counts


def prepare_hf_dataset(
    output_dir: Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
    dataset_name: str = DEFAULT_DATASET,
) -> dict[str, dict[str, int]]:
    """Stream ACNE04, preserve its canonical test split, and export YOLO data."""
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {output_dir}")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional dataset dependencies first: "
            "python -m pip install -r requirements-acne.txt"
        ) from exc

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    records: list[AcneRecord] = []
    seen_names: set[str] = set()
    with tempfile.TemporaryDirectory(
        prefix=".acne04-stage-", dir=output_dir.parent
    ) as temporary_directory:
        staging_dir = Path(temporary_directory)
        raw_dir = staging_dir / "raw"
        dataset = load_dataset(dataset_name, split="train", streaming=True)
        for row_index, row in enumerate(dataset):
            record = validate_hf_record(row, row_index)
            if record.file_name in seen_names:
                record.image.close()
                raise ValueError(f"Duplicate ACNE04 file_name: {record.file_name}")
            seen_names.add(record.file_name)
            staged_image = raw_dir / record.source_split / record.file_name
            try:
                _write_image(record.image, staged_image)
            finally:
                record.image.close()
            records.append(
                AcneRecord(
                    file_name=record.file_name,
                    source_split=record.source_split,
                    width=record.width,
                    height=record.height,
                    boxes=record.boxes,
                    pixel_digest=record.pixel_digest,
                )
            )
            if (row_index + 1) % 100 == 0:
                print(
                    f"Validated and staged {row_index + 1} ACNE04 records.",
                    flush=True,
                )

        if not records:
            raise ValueError(f"The Hugging Face dataset {dataset_name!r} is empty.")
        test_hashes = {
            record.pixel_digest for record in records if record.source_split == "test"
        }
        duplicated_train_records = [
            record
            for record in records
            if record.source_split == "train" and record.pixel_digest in test_hashes
        ]

        training_records = [
            record
            for record in records
            if record.source_split == "train" and record.pixel_digest not in test_hashes
        ]
        test_records = [record for record in records if record.source_split == "test"]
        if len(training_records) < 2 or not test_records:
            raise ValueError("Canonical ACNE04 train and test partitions must both be non-empty.")

        train_groups: dict[str, list[AcneRecord]] = {}
        for record in training_records:
            train_groups.setdefault(record.pixel_digest, []).append(record)
        shuffled_groups = list(train_groups.values())
        random.Random(seed).shuffle(shuffled_groups)
        validation_target = max(1, round(len(training_records) * validation_fraction))
        validation_groups: list[list[AcneRecord]] = []
        validation_count = 0
        for group in shuffled_groups:
            remaining_after = len(training_records) - validation_count - len(group)
            if (
                validation_count < validation_target
                and remaining_after >= 1
            ):
                validation_groups.append(group)
                validation_count += len(group)
        validation_hashes = {
            record.pixel_digest for group in validation_groups for record in group
        }
        if not validation_hashes or validation_count >= len(training_records):
            raise ValueError("Could not create non-empty, disjoint train and validation splits.")

        prepared_dir = staging_dir / "prepared"
        counts: dict[str, dict[str, int]] = {
            split: {"images": 0, "boxes": 0} for split in ("train", "val", "test")
        }
        for record in records:
            if record.source_split == "train" and record.pixel_digest in test_hashes:
                continue
            split_name = "test" if record.source_split == "test" else (
                "val" if record.pixel_digest in validation_hashes else "train"
            )
            staged_image = raw_dir / record.source_split / record.file_name
            destination_image = prepared_dir / "images" / split_name / record.file_name
            destination_label = (
                prepared_dir / "labels" / split_name / Path(record.file_name).with_suffix(".txt")
            )
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(staged_image, destination_image)
            label_lines = []
            for box in record.boxes:
                values = pixel_box_to_yolo(box, record.width, record.height)
                label_lines.append("0 " + " ".join(f"{value:.8f}" for value in values))
            destination_label.write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )
            counts[split_name]["images"] += 1
            counts[split_name]["boxes"] += len(record.boxes)

        _write_dataset_yaml(prepared_dir, include_test=True, dataset_root=output_dir)
        metadata = {
            "dataset": dataset_name,
            "canonical_split": "split (fold_0_split)",
            "seed": seed,
            "validation_fraction": validation_fraction,
            "source_images": len(records),
            "source_boxes": sum(len(record.boxes) for record in records),
            "excluded_train_duplicates_of_test": {
                "images": len(duplicated_train_records),
                "boxes": sum(len(record.boxes) for record in duplicated_train_records),
            },
            "prepared_splits": counts,
        }
        (prepared_dir / "acne_dataset_metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if output_dir.exists():
            output_dir.rmdir()
        shutil.move(str(prepared_dir), str(output_dir))

    return counts


def _hash_prepared_image(path: Path) -> str:
    try:
        with Image.open(path) as image:
            image.load()
            rgb = image.convert("RGB")
            try:
                return hashlib.sha256(
                    f"{rgb.width}x{rgb.height}:".encode("ascii") + rgb.tobytes()
                ).hexdigest()
            finally:
                rgb.close()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid image file: {path}") from exc


def validate_prepared_dataset(
    dataset_dir: Path, preview_count: int = 5, write_previews: bool = True
) -> dict[str, dict[str, int]]:
    dataset_dir = dataset_dir.expanduser().resolve()
    return validate_dataset_yaml(
        dataset_dir / "acne_dataset.yaml", preview_count, write_previews
    )


def validate_dataset_yaml(
    yaml_path: Path, preview_count: int = 5, write_previews: bool = True
) -> dict[str, dict[str, int]]:
    yaml_path = yaml_path.expanduser().resolve()
    dataset_dir = yaml_path.parent
    if preview_count < 0:
        raise ValueError("Preview count must not be negative.")
    if not yaml_path.is_file():
        raise ValueError(f"Dataset configuration does not exist: {yaml_path}")
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to validate the dataset; install requirements-acne.txt."
        ) from exc

    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Dataset YAML must contain a mapping.")
    names = config.get("names")
    if names not in ({0: "acne_lesion"}, {"0": "acne_lesion"}):
        raise ValueError("Dataset YAML must define exactly class 0 as acne_lesion.")
    root_value = config.get("path", dataset_dir)
    root = Path(root_value)
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    if not {"train", "val"}.issubset(config):
        raise ValueError("Dataset YAML must define both train and val splits.")

    split_dirs: dict[str, Path] = {}
    for split_name in ("train", "val", "test"):
        relative_dir = config.get(split_name)
        if relative_dir is None:
            if split_name == "test":
                continue
            raise ValueError(f"Dataset YAML is missing the {split_name} split.")
        image_dir = Path(relative_dir)
        if not image_dir.is_absolute():
            image_dir = root / image_dir
        if not image_dir.is_dir():
            raise ValueError(f"Missing {split_name} image directory: {image_dir}")
        split_dirs[split_name] = image_dir

    counts: dict[str, dict[str, int]] = {}
    names_by_split: dict[str, set[str]] = {}
    hashes_by_split: dict[str, set[str]] = {}
    images_by_split: dict[str, list[Path]] = {}
    for split_name, image_dir in split_dirs.items():
        images = sorted(
            path for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise ValueError(f"The {split_name} split contains no images: {image_dir}")
        labels_dir = root / "labels" / split_name
        names: set[str] = set()
        digests: set[str] = set()
        box_count = 0
        for image_path in images:
            relative = image_path.relative_to(image_dir)
            label_path = labels_dir / relative.with_suffix(".txt")
            if not label_path.is_file():
                raise ValueError(f"Missing YOLO annotation file for {split_name}/{relative}.")
            box_count += validate_label_file(label_path)
            names.add(image_path.name)
            digests.add(_hash_prepared_image(image_path))
        label_files = {
            path.relative_to(labels_dir).as_posix()
            for path in labels_dir.rglob("*.txt")
            if path.is_file()
        } if labels_dir.is_dir() else set()
        expected_labels = {
            image_path.relative_to(image_dir).with_suffix(".txt").as_posix()
            for image_path in images
        }
        if label_files != expected_labels:
            raise ValueError(f"The {split_name} split has extra or unmatched label files.")
        counts[split_name] = {"images": len(images), "boxes": box_count}
        names_by_split[split_name] = names
        hashes_by_split[split_name] = digests
        images_by_split[split_name] = images

    split_names = list(split_dirs)
    for index, first in enumerate(split_names):
        for second in split_names[index + 1:]:
            if names_by_split[first] & names_by_split[second]:
                raise ValueError(f"Image filenames overlap between {first} and {second}.")
            if hashes_by_split[first] & hashes_by_split[second]:
                raise ValueError(f"Identical images overlap between {first} and {second}.")

    if write_previews:
        for split_name, images in images_by_split.items():
            preview_dir = dataset_dir / "previews" / split_name
            preview_dir.mkdir(parents=True, exist_ok=True)
            for image_path in images[:preview_count]:
                relative = image_path.relative_to(split_dirs[split_name])
                label_path = root / "labels" / split_name / relative.with_suffix(".txt")
                with Image.open(image_path) as source:
                    preview = source.convert("RGB")
                preview.thumbnail((1024, 1024))
                draw = ImageDraw.Draw(preview)
                image_width, image_height = preview.size
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    _, center_x, center_y, box_width, box_height = line.split()
                    center_x, center_y, box_width, box_height = map(
                        float, (center_x, center_y, box_width, box_height)
                    )
                    x1 = round((center_x - box_width / 2) * image_width)
                    y1 = round((center_y - box_height / 2) * image_height)
                    x2 = round((center_x + box_width / 2) * image_width)
                    y2 = round((center_y + box_height / 2) * image_height)
                    draw.rectangle((x1, y1, x2, y2), outline=(255, 70, 90), width=2)
                preview_path = preview_dir / relative.with_suffix(".jpg")
                preview_path.parent.mkdir(parents=True, exist_ok=True)
                preview.save(preview_path, format="JPEG", quality=90)
                preview.close()
    return counts


def _print_summary(counts: dict[str, dict[str, int]]) -> None:
    split_counts = {
        split_name: counts[split_name]
        for split_name in ("train", "val", "test")
        if split_name in counts
    }
    image_total = sum(split["images"] for split in split_counts.values())
    box_total = sum(split["boxes"] for split in split_counts.values())
    print(f"Total: {image_total} images, {box_total} lesion boxes")
    for split_name, split in split_counts.items():
        print(f"{split_name}: {split['images']} images, {split['boxes']} boxes")


def _print_excluded_duplicates(dataset_dir: Path) -> None:
    metadata_path = dataset_dir / "acne_dataset_metadata.json"
    if not metadata_path.is_file():
        return
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    excluded = metadata.get("excluded_train_duplicates_of_test", {})
    images = excluded.get("images", 0)
    boxes = excluded.get("boxes", 0)
    print(f"Excluded {images} canonical-train duplicate images ({boxes} boxes) matching test images.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Hugging Face dataset ID (default: {DEFAULT_DATASET}).",
    )
    parser.add_argument("--images", type=Path, help="Legacy local source images directory.")
    parser.add_argument("--labels", type=Path, help="Legacy matching YOLO .txt labels directory.")
    parser.add_argument("--resplit-from", type=Path, help="Create a new split from a prepared dataset.")
    parser.add_argument("--output", type=Path, help="New output dataset directory.")
    parser.add_argument("--train-fraction", type=float, default=0.5)
    parser.add_argument(
        "--validation-fraction",
        "--val-fraction",
        dest="validation_fraction",
        type=float,
        default=0.2,
        help="Fraction of canonical ACNE04 training images reserved for validation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--near-duplicate-distance",
        type=int,
        default=4,
        help="Maximum 64-bit perceptual-hash Hamming distance for grouping duplicates.",
    )
    parser.add_argument("--validate", type=Path, help="Validate an already prepared dataset and write previews.")
    parser.add_argument("--preview-count", type=int, default=5)
    args = parser.parse_args()

    if args.validate is not None:
        if (
            args.output is not None
            or args.images is not None
            or args.labels is not None
            or args.resplit_from is not None
        ):
            parser.error("--validate cannot be combined with preparation inputs.")
        counts = validate_prepared_dataset(args.validate, args.preview_count)
        _print_summary(counts)
        _print_excluded_duplicates(args.validate)
        print(f"Sample visualizations: {args.validate.resolve() / 'previews'}")
        return

    if args.output is None:
        parser.error("--output is required unless --validate is used.")
    if args.preview_count < 0:
        parser.error("--preview-count must not be negative.")
    if (args.images is None) != (args.labels is None):
        parser.error("--images and --labels must be provided together.")
    if args.resplit_from is not None and (args.images is not None or args.labels is not None):
        parser.error("--resplit-from cannot be combined with --images or --labels.")
    if args.preview_count < 0:
        parser.error("--preview-count must not be negative.")
    if args.resplit_from is not None:
        counts = resplit_prepared_dataset(
            args.resplit_from,
            args.output,
            args.train_fraction,
            args.seed,
            args.near_duplicate_distance,
        )
        _print_summary(counts)
        print(f"Dataset config: {args.output.resolve() / 'acne_dataset.yaml'}")
        return
    if args.images is not None:
        train_count, val_count = prepare_dataset(
            args.images,
            args.labels,
            args.output,
            args.validation_fraction,
            args.seed,
        )
        print(f"Prepared {train_count} training and {val_count} validation images.")
    else:
        prepare_hf_dataset(
            args.output,
            args.validation_fraction,
            args.seed,
            args.dataset,
        )

    counts = validate_prepared_dataset(args.output, args.preview_count)
    _print_summary(counts)
    _print_excluded_duplicates(args.output)
    print(f"Dataset config: {args.output.resolve() / 'acne_dataset.yaml'}")
    print(f"Sample visualizations: {args.output.resolve() / 'previews'}")


if __name__ == "__main__":
    main()
