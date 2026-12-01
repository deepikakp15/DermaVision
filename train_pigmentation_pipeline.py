#!/usr/bin/env python3
"""Prepare, train, evaluate, and visualize the folder-label skin classifier.

Default command: .venv/bin/python train_pigmentation_pipeline.py
All outputs are isolated under runs/pigmentation_training/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageOps, UnidentifiedImageError
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from pigmentation_inference import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_model,
    inference_transform,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "dataset copy"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "pigmentation_training"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
DEFAULT_SEED = 20261018
DUPLICATE_HAMMING_DISTANCE = 4
MIN_CLASS_EXAMPLES = 30
MIN_CLASS_GROUPS = 3


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_group(path: Path) -> str:
    stem = path.stem.lower()
    opt_in_photo = re.fullmatch(
        r"([a-f0-9]{16})_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        stem,
    )
    if opt_in_photo:
        return f"optinsession{opt_in_photo.group(1)}"
    stem = stem.split(".rf.", 1)[0]
    stem = re.sub(r"\s+-\s+copy(?:\s+\(\d+\))?", "", stem)
    stem = re.sub(r"_0_\d+(?=_|$)", "", stem)
    return re.sub(r"[^a-z0-9]+", "", stem)


def _perceptual_hash(image: Image.Image) -> int:
    gray = ImageOps.grayscale(image).resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    coefficients = cv2.dct(pixels)[:8, :8].flatten()[1:]
    median = float(np.median(coefficients))
    value = 0
    for bit in coefficients > median:
        value = (value << 1) | int(bit)
    return value


def scan_dataset(root: Path) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """Validate source images, extract duplicate features, and audit metadata."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset root does not exist: {root}")
    class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"Expected at least two class folders directly under {root}.")

    labels = [path.name for path in class_dirs]
    records: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    corrupt: list[dict[str, str]] = []
    raw_counts: dict[str, int] = {}
    extensions: Counter[str] = Counter()
    dimensions: Counter[str] = Counter()
    dimensions_by_class: dict[str, dict[str, int]] = {}
    for label in labels:
        class_root = root / label
        paths = sorted(path for path in class_root.rglob("*") if path.is_file())
        image_paths = [path for path in paths if path.suffix.lower() in SUPPORTED_EXTENSIONS]
        raw_counts[label] = len(image_paths)
        class_dimensions: list[tuple[int, int]] = []
        for path in paths:
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                if path.suffix.lower() != ".csv":
                    unsupported.append(
                        {
                            "path": path.relative_to(root).as_posix(),
                            "suffix": path.suffix.lower(),
                            "bytes": path.stat().st_size,
                        }
                    )
                continue
            extensions[path.suffix.lower()] += 1
            try:
                with Image.open(path) as source:
                    source.verify()
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    image.load()
                    width, height = image.size
                    if width < 32 or height < 32:
                        raise ValueError(f"Image is too small ({width}x{height}).")
                    phash = _perceptual_hash(image)
                record = {
                    "path": path.resolve().as_posix(),
                    "relative_path": path.relative_to(root).as_posix(),
                    "label": label,
                    "sha256": _sha256(path),
                    "phash": phash,
                    "source_group": _source_group(path),
                    "width": width,
                    "height": height,
                }
                records.append(record)
                class_dimensions.append((width, height))
                dimensions[f"{width}x{height}"] += 1
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                corrupt.append(
                    {"path": path.relative_to(root).as_posix(), "error": str(exc)}
                )
        if class_dimensions:
            ws = [size[0] for size in class_dimensions]
            hs = [size[1] for size in class_dimensions]
            dimensions_by_class[label] = {
                "count": len(class_dimensions),
                "width_min": min(ws),
                "width_median": int(np.median(ws)),
                "width_max": max(ws),
                "height_min": min(hs),
                "height_median": int(np.median(hs)),
                "height_max": max(hs),
            }

    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() not in SUPPORTED_EXTENSIONS | {".csv"}:
            unsupported.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "suffix": path.suffix.lower(),
                    "bytes": path.stat().st_size,
                }
            )

    if corrupt:
        examples = ", ".join(record["path"] for record in corrupt[:8])
        raise ValueError(
            f"Found {len(corrupt)} corrupt/unsupported image files; no training "
            f"split was written. Examples: {examples}"
        )
    empty_classes = [label for label, count in raw_counts.items() if count == 0]
    if empty_classes:
        raise ValueError(f"Empty class folders are not allowed: {empty_classes}")

    csv_files: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.csv")):
        try:
            with path.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            fields = list(rows[0]) if rows else []
            filename_field = next(
                (name for name in fields if name.lower() in {"filename", "file", "image"}),
                None,
            )
            matched = (
                sum((path.parent / str(row.get(filename_field, ""))).is_file() for row in rows)
                if filename_field
                else 0
            )
            csv_files.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "rows": len(rows),
                    "fields": fields,
                    "matched_image_filenames": matched,
                    "missing_image_filenames": len(rows) - matched,
                    "label_values": {
                        field: dict(Counter(str(row.get(field, "")) for row in rows))
                        for field in fields
                        if field.lower() not in {"filename", "file", "image"}
                    },
                    "usage": "Audited, not used: the folder names supply the multiclass labels.",
                }
            )
        except (OSError, csv.Error) as exc:
            raise ValueError(f"Could not parse metadata CSV {path}: {exc}") from exc

    total_images = len(records)
    smallest = min(raw_counts.values())
    largest = max(raw_counts.values())
    audit = {
        "dataset_root": root.as_posix(),
        "raw_image_counts": raw_counts,
        "total_image_files": sum(raw_counts.values()),
        "valid_decoded_images": total_images,
        "corrupt_images": corrupt,
        "unsupported_files": unsupported,
        "extensions": dict(sorted(extensions.items())),
        "unique_dimensions": len(dimensions),
        "common_dimensions": dimensions.most_common(15),
        "dimensions_by_class": dimensions_by_class,
        "class_imbalance_ratio_largest_to_smallest": round(largest / smallest, 3),
        "csv_metadata": csv_files,
        "patient_or_source_identifiers": {
            "explicit_patient_ids_found": False,
            "source_identity": "Not established. Filenames provide weak export/original-name clues only; normalized filename stems are used as one duplicate signal.",
        },
        "visual_content_review": {
            "method": "Fixed-seed contact sheet of two examples sampled from every class; manually reviewed.",
            "finding": "Mixed content: facial portraits, facial close-ups, skin-only crops, and varied image framing/resolution. Full-face portrait coverage is not guaranteed and was not treated as a pixel-level mask or as validation of localization.",
            "class_semantics": {
                "pigmentation": "Folder label only; image examples include visible facial hyperpigmentation/melasma and close-up crops.",
                "dark spots": "Distinct folder retained; its examples overlap conceptually with pigmentation/melasma.",
                "acne classes": "Separate inflammatory, blackhead, and whitehead folders retained as provided.",
                "Redness": "Folder label retained as a single-category image label.",
                "pores and wrinkles": "Folder labels retained as provided; examples include close-up crops and portraits.",
            },
        },
    }
    print(
        f"Validated {total_images} images across {len(labels)} classes; "
        f"corrupt=0, unsupported_files={len(unsupported)}.",
        flush=True,
    )
    return labels, records, audit


def _find_duplicate_groups(
    records: list[dict[str, Any]], max_hamming_distance: int
) -> list[list[int]]:
    """Join same-source filename variants, exact copies, and near duplicates."""
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        root_a = find(first)
        root_b = find(second)
        if root_a != root_b:
            parents[root_b] = root_a

    source_keys: dict[tuple[str, str], int] = {}
    exact_keys: dict[str, int] = {}
    for index, record in enumerate(records):
        source_key = (record["label"], record["source_group"])
        if record["source_group"] and source_key in source_keys:
            union(index, source_keys[source_key])
        else:
            source_keys[source_key] = index
        if record["sha256"] in exact_keys:
            union(index, exact_keys[record["sha256"]])
        else:
            exact_keys[record["sha256"]] = index

    hashes = [int(record["phash"]) for record in records]
    for first, value in enumerate(hashes):
        for second in range(first):
            if (value ^ hashes[second]).bit_count() <= max_hamming_distance:
                union(first, second)

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        grouped[find(index)].append(index)
    return list(grouped.values())


def _split_class_groups(
    groups: list[list[dict[str, Any]]], seed: int
) -> dict[str, list[dict[str, Any]]]:
    if len(groups) < MIN_CLASS_GROUPS:
        raise ValueError(
            f"A class has only {len(groups)} independent duplicate groups; "
            f"at least {MIN_CLASS_GROUPS} are required for train/validation/test."
        )
    rng = random.Random(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    shuffled.sort(key=len, reverse=True)
    total = sum(map(len, shuffled))
    targets = {name: total * ratio for name, ratio in SPLIT_RATIOS.items()}
    result = {name: [] for name in SPLIT_RATIOS}
    assigned = Counter()
    for index, group in enumerate(shuffled):
        if index < len(SPLIT_RATIOS):
            destination = tuple(SPLIT_RATIOS)[index]
        else:
            destination = min(
                SPLIT_RATIOS,
                key=lambda name: assigned[name] / max(targets[name], 1.0),
            )
        result[destination].extend(group)
        assigned[destination] += len(group)
    for rows in result.values():
        rng.shuffle(rows)
    return result


def prepare_dataset(
    root: Path, output_dir: Path, seed: int, max_hamming_distance: int
) -> tuple[list[str], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    labels, records, audit = scan_dataset(root)
    if any(count < MIN_CLASS_EXAMPLES for count in audit["raw_image_counts"].values()):
        raise ValueError(
            f"Each class needs at least {MIN_CLASS_EXAMPLES} source images; "
            f"counts={audit['raw_image_counts']}"
        )
    print(
        f"Checking exact/source-name/perceptual duplicates (pHash distance <= {max_hamming_distance})…",
        flush=True,
    )
    components = _find_duplicate_groups(records, max_hamming_distance)
    exact_groups: list[dict[str, Any]] = []
    near_groups: list[dict[str, Any]] = []
    conflicting_groups: list[dict[str, Any]] = []
    deduped_records: list[dict[str, Any]] = []
    excluded_conflicts = 0
    for component_number, indices in enumerate(components):
        component = [records[index] for index in indices]
        class_names = sorted({record["label"] for record in component})
        exact_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in component:
            exact_members[record["sha256"]].append(record)
        exact_groups.extend(
            {
                "class": class_names,
                "copies": [record["relative_path"] for record in copies],
                "sha256": digest,
            }
            for digest, copies in exact_members.items()
            if len(copies) > 1
        )
        if len(class_names) > 1:
            conflict = {
                "duplicate_group_id": f"conflict-{component_number:05d}",
                "classes": class_names,
                "paths": [record["relative_path"] for record in component],
                "exact_sha256_values": [
                    digest for digest, copies in exact_members.items() if len(copies) > 1
                ],
                "policy": "All members excluded rather than combining conflicting folder labels.",
            }
            conflicting_groups.append(conflict)
            excluded_conflicts += len(component)
            continue
        label = class_names[0]
        unique_by_sha: dict[str, dict[str, Any]] = {}
        for record in sorted(component, key=lambda item: item["relative_path"]):
            unique_by_sha.setdefault(record["sha256"], record)
        kept = list(unique_by_sha.values())
        if len({record["sha256"] for record in component}) > 1:
            near_groups.append(
                {
                    "class": label,
                    "paths": [record["relative_path"] for record in component],
                    "size": len(component),
                }
            )
        group_hash = hashlib.sha256(
            "|".join(sorted(record["sha256"] for record in kept)).encode()
        ).hexdigest()[:16]
        for record in kept:
            record["duplicate_group_id"] = f"group-{group_hash}"
        deduped_records.extend(kept)

    by_class: dict[str, list[list[dict[str, Any]]]] = {label: [] for label in labels}
    group_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in deduped_records:
        group_records[record["duplicate_group_id"]].append(record)
    for group in group_records.values():
        by_class[group[0]["label"]].append(group)

    split_records: dict[str, list[dict[str, Any]]] = {
        name: [] for name in SPLIT_RATIOS
    }
    split_counts: dict[str, dict[str, int]] = {
        name: {} for name in SPLIT_RATIOS
    }
    class_duplicate_groups: dict[str, int] = {}
    for label in labels:
        class_total = sum(len(group) for group in by_class[label])
        if class_total < MIN_CLASS_EXAMPLES:
            raise ValueError(
                f"Class {label!r} has only {class_total} non-conflicting unique "
                "images after duplicate review."
            )
        class_duplicate_groups[label] = len(by_class[label])
        label_splits = _split_class_groups(by_class[label], seed)
        for split_name, examples in label_splits.items():
            split_records[split_name].extend(examples)
            split_counts[split_name][label] = len(examples)
    rng = random.Random(seed)
    for rows in split_records.values():
        rng.shuffle(rows)

    memberships: dict[str, str] = {}
    group_memberships: dict[str, str] = {}
    for split_name, rows in split_records.items():
        for record in rows:
            if record["sha256"] in memberships and memberships[record["sha256"]] != split_name:
                raise RuntimeError("Exact duplicate leakage detected across splits.")
            memberships[record["sha256"]] = split_name
            prior = group_memberships.setdefault(record["duplicate_group_id"], split_name)
            if prior != split_name:
                raise RuntimeError("Perceptual duplicate group leakage detected.")
            record["split"] = split_name

    if not split_records["train"] or not split_records["validation"] or not split_records["test"]:
        raise ValueError("The grouped split produced an empty train, validation, or test set.")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"
    fieldnames = [
        "split",
        "label",
        "class_id",
        "path",
        "relative_path",
        "sha256",
        "phash",
        "duplicate_group_id",
        "width",
        "height",
    ]
    class_to_id = {label: index for index, label in enumerate(labels)}
    for rows in split_records.values():
        for record in rows:
            record["class_id"] = class_to_id[record["label"]]
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for split_name in SPLIT_RATIOS:
            for record in split_records[split_name]:
                writer.writerow(
                    {
                        "split": split_name,
                        "label": record["label"],
                        "class_id": class_to_id[record["label"]],
                        "path": record["path"],
                        "relative_path": record["relative_path"],
                        "sha256": record["sha256"],
                        "phash": f"{record['phash']:016x}",
                        "duplicate_group_id": record["duplicate_group_id"],
                        "width": record["width"],
                        "height": record["height"],
                    }
                )
    mapping = {
        "classes": labels,
        "class_to_id": class_to_id,
        "pigmentation_class_id": class_to_id.get("pigmentation"),
        "dark_spots_class_id": class_to_id.get("dark spots"),
        "task": "single-label folder-category classification; scores are not medical probabilities",
    }
    _atomic_json(output_dir / "class_mapping.json", mapping)
    _atomic_json(
        output_dir / "duplicate_report.json",
        {
            "method": {
                "sha256": "exact file content",
                "filename_grouping": "normalized names before Roboflow .rf suffix and copy/augmentation suffixes, within each folder label",
                "perceptual_hash": "8x8 low-frequency DCT hash; all image pairs with Hamming distance <= configured threshold are connected",
                "hamming_distance_threshold": max_hamming_distance,
            },
            "exact_duplicate_groups": exact_groups,
            "near_duplicate_groups_same_class": near_groups,
            "cross_class_conflict_groups_excluded": conflicting_groups,
            "excluded_conflict_image_count": excluded_conflicts,
            "split_group_count": len(group_records),
            "verified_no_exact_or_group_id_leakage": True,
            "patient_identity_limitation": "No patient/source identifiers were present; only filenames and image similarity were used.",
        },
    )
    split_summary = {
        split: {
            "total": len(rows),
            "by_class": split_counts[split],
        }
        for split, rows in split_records.items()
    }
    preparation_report = {
        **audit,
        "seed": seed,
        "requested_split_ratios": SPLIT_RATIOS,
        "actual_split_counts": split_summary,
        "unique_image_counts_after_dedup_and_conflict_exclusion": sum(
            len(rows) for rows in split_records.values()
        ),
        "exact_duplicate_groups": len(exact_groups),
        "near_duplicate_groups_same_class": len(near_groups),
        "cross_class_duplicate_groups_excluded": len(conflicting_groups),
        "cross_class_duplicate_images_excluded": excluded_conflicts,
        "independent_groups_by_class": class_duplicate_groups,
        "class_mapping": mapping,
        "preprocessing_fit_policy": "No data-dependent normalization or preprocessing fit on the dataset; fixed ImageNet normalization is used.",
        "manifest": manifest_path.as_posix(),
    }
    _atomic_json(output_dir / "preparation_report.json", preparation_report)
    _write_contact_sheet(root, labels, output_dir / "sample_contact_sheet.jpg", seed)
    print(
        f"Grouped split counts: {json.dumps(split_summary, ensure_ascii=False)}",
        flush=True,
    )
    print(
        f"Duplicate review: exact_groups={len(exact_groups)}, "
        f"near_groups={len(near_groups)}, cross_class_conflicts_excluded="
        f"{len(conflicting_groups)} groups / {excluded_conflicts} files.",
        flush=True,
    )
    return labels, split_records, preparation_report


def _write_contact_sheet(root: Path, labels: list[str], path: Path, seed: int) -> None:
    columns = 4
    tile_width, tile_height = 240, 205
    per_class = 2
    rows = math.ceil(len(labels) * per_class / columns)
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
    draw = ImageDraw.Draw(sheet)
    rng = random.Random(seed)
    for index, label in enumerate(labels):
        paths = sorted(
            source
            for source in (root / label).rglob("*")
            if source.is_file() and source.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        selected = rng.sample(paths, min(per_class, len(paths)))
        for sample_index, source in enumerate(selected):
            tile_index = index * per_class + sample_index
            x = tile_index % columns * tile_width
            y = tile_index // columns * tile_height
            with Image.open(source) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
                image.thumbnail((tile_width - 10, tile_height - 38))
                sheet.paste(
                    image,
                    (x + (tile_width - image.width) // 2, y + 2),
                )
            draw.text(
                (x + 5, y + tile_height - 31),
                f"{label}: {source.name[:25]}",
                fill="black",
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)


def _read_manifest(path: Path, labels: list[str]) -> dict[str, list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Prepared manifest not found: {path}")
    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_RATIOS}
    hashes_by_split: dict[str, set[str]] = {name: set() for name in SPLIT_RATIOS}
    group_membership: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            record = dict(raw)
            image_path = Path(record["path"])
            if not image_path.is_file():
                raise FileNotFoundError(f"Manifest image is missing: {image_path}")
            if _sha256(image_path) != record["sha256"]:
                raise ValueError(f"Manifest image changed since preparation: {image_path}")
            record["class_id"] = int(record["class_id"])
            record["phash"] = int(record["phash"], 16)
            if (
                not 0 <= record["class_id"] < len(labels)
                or labels[record["class_id"]] != record["label"]
            ):
                raise ValueError("Prepared manifest class IDs do not match class_mapping.json.")
            hashes_by_split[record["split"]].add(record["sha256"])
            group_id = record["duplicate_group_id"]
            prior_split = group_membership.setdefault(group_id, record["split"])
            if prior_split != record["split"]:
                raise ValueError(
                    f"Duplicate group {group_id} leaks across prepared splits."
                )
            splits[record["split"]].append(record)
    if any(not rows for rows in splits.values()):
        raise ValueError("Prepared manifest must have non-empty train/validation/test splits.")
    if any(record["label"] not in labels for rows in splits.values() for record in rows):
        raise ValueError("Prepared manifest class labels do not match class_mapping.json.")
    for first in SPLIT_RATIOS:
        for second in SPLIT_RATIOS:
            if first < second and hashes_by_split[first] & hashes_by_split[second]:
                raise ValueError(f"Exact duplicate leakage between {first} and {second}.")
    return splits


class FolderImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        records: list[dict[str, Any]],
        transform: transforms.Compose,
        augment: bool = False,
    ) -> None:
        self.records = records
        self.transform = transform
        self.augment = augment
        self.augment_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    IMAGE_SIZE, scale=(0.72, 1.0), ratio=(0.85, 1.18)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        try:
            with Image.open(record["path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, UnidentifiedImageError) as exc:
            raise RuntimeError(f"Could not load prepared image {record['path']}: {exc}") from exc
        tensor = self.augment_transform(image) if self.augment else self.transform(image)
        return tensor, torch.tensor(int(record["class_id"]), dtype=torch.long)


def _metrics_from_confusion(
    confusion: np.ndarray, labels: list[str], loss: float
) -> dict[str, Any]:
    supports = confusion.sum(axis=1)
    predicted_counts = confusion.sum(axis=0)
    true_positives = np.diag(confusion)
    recalls = np.divide(
        true_positives, supports, out=np.zeros(len(labels), dtype=float), where=supports > 0
    )
    precisions = np.divide(
        true_positives,
        predicted_counts,
        out=np.zeros(len(labels), dtype=float),
        where=predicted_counts > 0,
    )
    f1 = np.divide(
        2 * precisions * recalls,
        precisions + recalls,
        out=np.zeros(len(labels), dtype=float),
        where=(precisions + recalls) > 0,
    )
    total = int(confusion.sum())
    return {
        "samples": total,
        "loss": float(loss / max(total, 1)),
        "accuracy": float(true_positives.sum() / max(total, 1)),
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {
                "support": int(supports[index]),
                "precision": float(precisions[index]),
                "recall": float(recalls[index]),
                "f1": float(f1[index]),
            }
            for index, label in enumerate(labels)
        },
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_labels": labels,
        "confusion_matrix_orientation": "rows=actual class, columns=predicted class",
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    labels: list[str],
    device: torch.device,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    criterion = nn.CrossEntropyLoss()
    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    total_loss = 0.0
    examples: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            losses = nn.functional.cross_entropy(logits, targets, reduction="sum")
            total_loss += float(losses)
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)
            for actual, predicted in zip(
                targets.detach().cpu().tolist(), predictions.detach().cpu().tolist()
            ):
                confusion[int(actual), int(predicted)] += 1
            batch_probabilities = probabilities.detach().cpu().numpy()
            for record, actual, probability in zip(
                loader.dataset.records[
                    len(examples) : len(examples) + len(targets)
                ],
                targets.detach().cpu().tolist(),
                batch_probabilities,
            ):
                predicted = int(np.argmax(probability))
                examples.append(
                    {
                        "path": record["path"],
                        "label": labels[int(actual)],
                        "predicted_label": labels[predicted],
                        "probabilities": probability.tolist(),
                    }
                )
    return _metrics_from_confusion(confusion, labels, total_loss), examples


def _resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is not available in this environment.")
        return torch.device("mps")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _checkpoint_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def _save_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def _load_pretrained_model(class_count: int, weights: Any) -> nn.Module:
    """Load torchvision weights, using secure system curl if Python CA setup fails."""
    try:
        return build_model(class_count, weights=weights)
    except (OSError, RuntimeError) as exc:
        if "CERTIFICATE_VERIFY_FAILED" not in str(exc):
            raise RuntimeError(
                "Could not load the small MobileNetV3-Small pretrained weights. "
                "Training did not fall back to random initialization. "
                f"Original error: {exc}"
            ) from exc

        cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
        cache_dir.mkdir(parents=True, exist_ok=True)
        filename = Path(weights.url).name
        cached_path = cache_dir / filename
        temporary_path = cache_dir / f"{filename}.download"
        expected_hash_prefix = filename.rsplit("-", 1)[-1].split(".", 1)[0]
        print(
            "Python's CA bundle rejected the official weights URL; retrying with "
            "the system curl client and verifying torchvision's filename hash.",
            flush=True,
        )
        try:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "180",
                    weights.url,
                    "--output",
                    str(temporary_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            digest = _sha256(temporary_path)
            if not digest.startswith(expected_hash_prefix):
                raise ValueError(
                    f"Pretrained weights failed hash verification: {digest}"
                )
            state_dict = torch.load(
                temporary_path, map_location="cpu", weights_only=True
            )
            pretrained = models.mobilenet_v3_small(weights=None)
            pretrained.load_state_dict(state_dict)
            pretrained.classifier[-1] = nn.Linear(
                pretrained.classifier[-1].in_features, class_count
            )
            os.replace(temporary_path, cached_path)
            print(
                f"Verified and cached official pretrained weights "
                f"(sha256={digest}).",
                flush=True,
            )
            return pretrained
        except Exception as download_error:
            if temporary_path.exists():
                temporary_path.unlink()
            raise RuntimeError(
                "Could not securely retrieve/verify the official small "
                f"MobileNetV3-Small weights from {weights.url}: {download_error}. "
                "Dataset preparation is saved; no random-init fallback was used."
            ) from download_error


def train_model(
    output_dir: Path,
    splits: dict[str, list[dict[str, Any]]],
    labels: list[str],
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    requested_device: str,
    resume: bool,
) -> tuple[Path, list[dict[str, Any]]]:
    device = _resolve_device(requested_device)
    if device.type == "mps":
        torch.mps.empty_cache()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    validation_transform = inference_transform()
    loaders = {
        name: DataLoader(
            FolderImageDataset(
                rows,
                validation_transform,
                augment=name == "train",
            ),
            batch_size=batch_size,
            shuffle=name == "train",
            num_workers=0,
            pin_memory=False,
            generator=generator,
        )
        for name, rows in splits.items()
    }

    checkpoint_dir = output_dir / "checkpoints"
    last_path = checkpoint_dir / "last.pt"
    best_path = output_dir / "best.pt"
    mapping = json.loads((output_dir / "class_mapping.json").read_text())
    class_counts = Counter(int(record["class_id"]) for record in splits["train"])
    class_weights = torch.tensor(
        [
            len(splits["train"]) / (len(labels) * max(1, class_counts[index]))
            for index in range(len(labels))
        ],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    model = build_model(len(labels))
    start_epoch = 0
    history: list[dict[str, Any]] = []
    best_macro_f1 = -1.0
    best_validation_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    optimizer: torch.optim.Optimizer
    pretrained_weights = None

    if resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        if checkpoint.get("labels") != labels or checkpoint.get("seed") != seed:
            raise ValueError("Resume checkpoint class mapping or seed does not match.")
        model.load_state_dict(checkpoint["model_state"])
        optimizer = torch.optim.AdamW(
            [
                {"params": model.features.parameters(), "lr": 0.00008},
                {"params": model.classifier.parameters(), "lr": 0.0008},
            ],
            weight_decay=0.0005,
        )
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        history = checkpoint["history"]
        start_epoch = int(checkpoint["epoch"])
        best_macro_f1 = float(checkpoint["best_macro_f1"])
        best_validation_loss = float(checkpoint["best_validation_loss"])
        best_epoch = int(checkpoint["best_epoch"])
        stale_epochs = int(checkpoint["stale_epochs"])
        print(f"Resuming at epoch {start_epoch + 1} from {last_path}", flush=True)
    else:
        if best_path.exists() or last_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing run checkpoints in {output_dir}; "
                "choose --resume or a new --output-dir."
            )
        if resume:
            print(
                "No epoch checkpoint exists yet; starting the prepared run from "
                "the pretrained initialization.",
                flush=True,
            )
        from torchvision.models import MobileNet_V3_Small_Weights

        pretrained_weights = MobileNet_V3_Small_Weights.DEFAULT
        cached_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(
            pretrained_weights.url
        ).name
        if not cached_path.is_file():
            print(
                "Downloading torchvision MobileNetV3-Small ImageNet initialization "
                "(about 10 MB); no large model download is required.",
                flush=True,
            )
        model = _load_pretrained_model(len(labels), pretrained_weights)
        optimizer = torch.optim.AdamW(
            [
                {"params": model.features.parameters(), "lr": 0.00008},
                {"params": model.classifier.parameters(), "lr": 0.0008},
            ],
            weight_decay=0.0005,
        )

    model.to(device)
    print(
        f"Training device={device}; image_size={IMAGE_SIZE}; batch_size={batch_size}; "
        f"workers=0; train={len(splits['train'])}; "
        f"validation={len(splits['validation'])}; test={len(splits['test'])}.",
        flush=True,
    )
    best_seen_path = output_dir / "best.pt"
    training_start = time.monotonic()
    try:
        for epoch in range(start_epoch + 1, epochs + 1):
            model.train()
            loss_sum = 0.0
            sample_count = 0
            epoch_start = time.monotonic()
            for batch_index, (images, targets) in enumerate(loaders["train"], start=1):
                images = images.to(device)
                targets = targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(targets)
                sample_count += len(targets)
                if batch_index % 25 == 0:
                    print(
                        f"epoch {epoch}/{epochs} batch {batch_index}/"
                        f"{len(loaders['train'])} loss={float(loss.detach()):.4f}",
                        flush=True,
                    )
            train_loss = loss_sum / max(sample_count, 1)
            validation, _ = evaluate_model(
                model, loaders["validation"], labels, device
            )
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
                "validation_macro_f1": validation["macro_f1"],
                "validation_per_class": validation["per_class"],
                "epoch_seconds": time.monotonic() - epoch_start,
            }
            history.append(row)
            improved = validation["macro_f1"] > best_macro_f1 or (
                math.isclose(validation["macro_f1"], best_macro_f1)
                and validation["loss"] < best_validation_loss
            )
            if improved:
                best_macro_f1 = validation["macro_f1"]
                best_validation_loss = validation["loss"]
                best_epoch = epoch
                stale_epochs = 0
                _save_checkpoint(
                    best_seen_path,
                    {
                        "model_state": _checkpoint_state(model),
                        "labels": labels,
                        "class_mapping": mapping,
                        "architecture": "torchvision.mobilenet_v3_small",
                        "pretrained_initialization": "MobileNet_V3_Small_Weights.DEFAULT",
                        "image_size": IMAGE_SIZE,
                        "mean": IMAGENET_MEAN,
                        "std": IMAGENET_STD,
                        "best_epoch": best_epoch,
                        "validation_metrics": validation,
                    },
                )
            else:
                stale_epochs += 1
            _atomic_json(output_dir / "training_history.json", history)
            _save_checkpoint(
                last_path,
                {
                    "model_state": _checkpoint_state(model),
                    "optimizer_state": optimizer.state_dict(),
                    "labels": labels,
                    "seed": seed,
                    "epoch": epoch,
                    "history": history,
                    "best_macro_f1": best_macro_f1,
                    "best_validation_loss": best_validation_loss,
                    "best_epoch": best_epoch,
                    "stale_epochs": stale_epochs,
                    "training_seconds": time.monotonic() - training_start,
                },
            )
            print(
                f"epoch {epoch}/{epochs}: train_loss={train_loss:.4f} "
                f"val_loss={validation['loss']:.4f} "
                f"val_accuracy={validation['accuracy']:.4f} "
                f"val_macro_f1={validation['macro_f1']:.4f} "
                f"best_epoch={best_epoch} "
                f"elapsed={time.monotonic()-training_start:.1f}s "
                f"free_disk={shutil.disk_usage(output_dir).free // (1024**3)} GiB",
                flush=True,
            )
            if stale_epochs >= patience:
                print(
                    f"Early stopping after {epoch} epochs; best validation macro-F1 "
                    f"was at epoch {best_epoch}.",
                    flush=True,
                )
                break
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() or "mps" in str(exc).lower():
            raise RuntimeError(
                f"Training failed on {device} without switching devices. "
                "The last completed epoch remains resumable; reduce --batch-size "
                "and retry with --resume. " + str(exc)
            ) from exc
        raise
    if not best_seen_path.is_file():
        raise RuntimeError(
            "Training produced no validation-selected checkpoint. Check the saved "
            "last.pt if this was an interrupted run."
        )
    history = json.loads((output_dir / "training_history.json").read_text())
    return best_seen_path, history


def _write_training_plots(history: list[dict[str, Any]], output_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    axes[0].set_title("Cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(
        epochs, [row["validation_macro_f1"] for row in history], label="validation macro-F1"
    )
    axes[1].plot(
        epochs, [row["validation_accuracy"] for row in history], label="validation accuracy"
    )
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=140)
    plt.close(fig)


def _save_confusion_plot(
    confusion: list[list[int]], labels: list[str], path: Path, title: str
) -> None:
    matrix = np.asarray(confusion)
    width = max(9, len(labels) * 1.25)
    fig, axis = plt.subplots(figsize=(width, width * 0.82))
    image = axis.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="Actual",
        title=title,
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for row in range(len(labels)):
        for column in range(len(labels)):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_selected_checkpoint(
    best_path: Path,
    output_dir: Path,
    splits: dict[str, list[dict[str, Any]]],
    labels: list[str],
    batch_size: int,
    requested_device: str,
) -> dict[str, Any]:
    device = _resolve_device(requested_device)
    model = build_model(len(labels))
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    loader = DataLoader(
        FolderImageDataset(splits["test"], inference_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    metrics, examples = evaluate_model(model, loader, labels, device)
    results = {
        "selected_checkpoint": best_path.resolve().as_posix(),
        "best_epoch": checkpoint["best_epoch"],
        "selection_metric": "highest validation macro-F1; validation loss breaks ties",
        "test_metrics": metrics,
        "test_set_evaluated_after_model_selection": True,
        "test_image_count": len(examples),
        "pigmentation_test_metrics": metrics["per_class"].get("pigmentation"),
        "dark_spots_test_metrics": metrics["per_class"].get("dark spots"),
        "limitations": [
            "This is performance on mutually exclusive folder labels, not independently verified condition-presence labels.",
            "The dataset contains no normal/healthy class and no pixel-level annotations.",
            "Pigmentation and dark spots have overlapping meanings in source filenames/imagery; folder labels were kept distinct and conflicting duplicate groups were excluded.",
            "Metrics do not establish clinical validity or facial 3D localization.",
        ],
    }
    _atomic_json(output_dir / "evaluation_report.json", results)
    _save_confusion_plot(
        metrics["confusion_matrix"],
        labels,
        output_dir / "test_confusion_matrix.png",
        "Held-out test confusion matrix",
    )
    _atomic_json(output_dir / "test_predictions.json", examples)
    print(
        "Held-out test metrics (first and only test pass after selection): "
        + json.dumps(
            {
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "pigmentation": results["pigmentation_test_metrics"],
                "dark spots": results["dark_spots_test_metrics"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return results


def _gradcam(
    model: nn.Module, tensor: torch.Tensor, target_index: int, device: torch.device
) -> np.ndarray:
    activation: dict[str, torch.Tensor] = {}
    layer = model.features[-1]
    handle = layer.register_forward_hook(
        lambda _module, _inputs, output: activation.__setitem__("value", output)
    )
    model.eval()
    try:
        logits = model(tensor.unsqueeze(0).to(device))
        score = logits[0, target_index]
        features = activation["value"]
        gradients = torch.autograd.grad(score, features, retain_graph=False)[0]
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        heat = torch.relu((weights * features).sum(dim=1, keepdim=True))
        heat = nn.functional.interpolate(
            heat, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
        )[0, 0]
        heat = heat.detach().float().cpu().numpy()
        maximum = float(heat.max())
        if maximum > 0:
            heat /= maximum
        return np.clip(heat, 0, 1)
    finally:
        handle.remove()


def generate_gradcam_examples(
    best_path: Path,
    output_dir: Path,
    splits: dict[str, list[dict[str, Any]]],
    labels: list[str],
    batch_size: int,
    requested_device: str,
    seed: int,
    samples_per_target: int,
) -> dict[str, Any]:
    del batch_size
    device = _resolve_device(requested_device)
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    model = build_model(len(labels))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    class_indices = {
        name: labels.index(name) for name in ("pigmentation", "dark spots") if name in labels
    }
    if "pigmentation" not in class_indices:
        raise ValueError("The dataset has no class folder named 'pigmentation'.")

    transform = inference_transform()
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    metadata: dict[str, Any] = {
        "method": "Grad-CAM at MobileNetV3-Small final convolutional feature block",
        "split": "held-out test",
        "target_classes": {},
        "limitations": [
            "These are approximate class-activation visualizations, not segmentation masks, lesion boundaries, or proof of a condition.",
            "No pixel-level ground truth exists for localization validation.",
            "Samples are seeded selections from the held-out class-labeled test split, not evidence of clinically meaningful localization.",
            "Manual review is required to assess attention to skin rather than hair, eyes, shadows, makeup, or lighting.",
        ],
    }
    for target_label, target_index in class_indices.items():
        candidates = [
            record for record in splits["test"] if record["label"] == target_label
        ]
        if not candidates:
            raise ValueError(f"No held-out test examples exist for {target_label!r}.")
        selected = rng.sample(candidates, min(samples_per_target, len(candidates)))
        target_dir = output_dir / re.sub(r"[^a-z0-9]+", "_", target_label.lower()).strip("_")
        target_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        for sample_index, record in enumerate(selected, start=1):
            with Image.open(record["path"]) as source:
                original = ImageOps.exif_transpose(source).convert("RGB")
            tensor = transform(original)
            with torch.inference_mode():
                probabilities = torch.softmax(
                    model(tensor.unsqueeze(0).to(device)), dim=1
                )[0].detach().cpu().numpy()
            heat = _gradcam(model, tensor, target_index, device)
            resized = cv2.resize(
                heat,
                original.size,
                interpolation=cv2.INTER_CUBIC,
            )
            heat_color = cv2.applyColorMap(
                np.rint(np.clip(resized, 0, 1) * 255).astype(np.uint8),
                cv2.COLORMAP_JET,
            )
            heat_rgb = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
            source_rgb = np.asarray(original)
            overlay = np.clip(
                0.58 * source_rgb.astype(np.float32) + 0.42 * heat_rgb.astype(np.float32),
                0,
                255,
            ).astype(np.uint8)
            display_width, display_height = 360, 360
            original_panel = original.copy()
            original_panel.thumbnail((display_width, display_height))
            panels = [
                ("Original", original_panel),
                ("Grad-CAM", Image.fromarray(heat_rgb).resize(original_panel.size)),
                ("Overlay", Image.fromarray(overlay).resize(original_panel.size)),
            ]
            canvas = Image.new(
                "RGB",
                (display_width * len(panels), display_height + 48),
                "white",
            )
            draw = ImageDraw.Draw(canvas)
            predicted_index = int(np.argmax(probabilities))
            for panel_index, (title, panel) in enumerate(panels):
                x = panel_index * display_width
                canvas.paste(panel, (x, 0))
                draw.text((x + 6, display_height + 6), title, fill="black")
            score = float(probabilities[target_index])
            draw.text(
                (6, display_height + 27),
                f"target={target_label} score={score:.3f} | actual={record['label']} | predicted={labels[predicted_index]}",
                fill="black",
            )
            base = Path(record["path"]).stem[:70]
            save_path = target_dir / f"{sample_index:02d}_{base}_gradcam.jpg"
            canvas.save(save_path, quality=90)
            rows.append(
                {
                    "path": save_path.resolve().as_posix(),
                    "source_image": record["relative_path"],
                    "actual_folder_label": record["label"],
                    "predicted_folder_label": labels[predicted_index],
                    "target_class": target_label,
                    "target_class_score": score,
                    "top_class_scores": [
                        {"class": labels[index], "score": float(probabilities[index])}
                        for index in np.argsort(probabilities)[::-1][:3]
                    ],
                    "heatmap_peak_fraction_within_center_50_percent": float(
                        np.mean(resized[
                            original.height // 4 : 3 * original.height // 4,
                            original.width // 4 : 3 * original.width // 4,
                        ] >= 0.5)
                    ),
                }
            )
            print(
                f"Grad-CAM {target_label} {sample_index}/{len(selected)}: "
                f"score={score:.3f} actual={record['label']} "
                f"predicted={labels[predicted_index]} -> {save_path}",
                flush=True,
            )
        metadata["target_classes"][target_label] = {
            "target_class_id": target_index,
            "examples": rows,
        }
    _atomic_json(output_dir / "gradcam_report.json", metadata)
    return metadata


def _read_labels(output_dir: Path) -> list[str]:
    mapping_path = output_dir / "class_mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"Class mapping not found: {mapping_path}; prepare the dataset first."
        )
    return json.loads(mapping_path.read_text())["classes"]


def _write_run_readme(output_dir: Path) -> None:
    if not (output_dir / "README.md").is_file():
        shutil.copy2(PROJECT_ROOT / "PIGMENTATION_TRAINING.md", output_dir / "README.md")


def run(args: argparse.Namespace) -> None:
    output_dir: Path = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"
    mapping_path = output_dir / "class_mapping.json"

    if args.skip_preparation or (args.resume and manifest_path.is_file()):
        labels = _read_labels(output_dir)
        splits = _read_manifest(manifest_path, labels)
        preparation_report = json.loads(
            (output_dir / "preparation_report.json").read_text()
        )
        print(
            f"Reusing prepared manifest: {sum(map(len, splits.values()))} images.",
            flush=True,
        )
    else:
        if manifest_path.exists() and not args.resume:
            raise FileExistsError(
                f"Prepared manifest already exists at {manifest_path}; use --resume, "
                "--skip-preparation, or a new --output-dir."
            )
        labels, splits, preparation_report = prepare_dataset(
            args.dataset_root,
            output_dir,
            args.seed,
            args.phash_distance,
        )

    _write_run_readme(output_dir)
    shutil.copy2(
        PROJECT_ROOT / "pigmentation_inference.py",
        output_dir / "pigmentation_inference.py",
    )
    shutil.copy2(
        PROJECT_ROOT / "predict_pigmentation.py",
        output_dir / "predict_pigmentation.py",
    )
    shutil.copy2(
        PROJECT_ROOT / "PIGMENTATION_TRAINING.md",
        output_dir / "README.md",
    )
    if args.skip_training:
        best_path = output_dir / "best.pt"
        if not best_path.is_file():
            raise FileNotFoundError(f"--skip-training requires {best_path}")
        history_path = output_dir / "training_history.json"
        history = json.loads(history_path.read_text()) if history_path.exists() else []
    else:
        best_path, history = train_model(
            output_dir,
            splits,
            labels,
            args.epochs,
            args.patience,
            args.batch_size,
            args.seed,
            args.device,
            args.resume,
        )
    if history:
        _write_training_plots(history, output_dir)

    evaluation_path = output_dir / "evaluation_report.json"
    if args.skip_evaluation:
        if not evaluation_path.is_file():
            raise FileNotFoundError(f"--skip-evaluation requires {evaluation_path}")
        evaluation = json.loads(evaluation_path.read_text())
    else:
        best_epoch = int(
            torch.load(best_path, map_location="cpu", weights_only=True)["best_epoch"]
        )
        if (
            args.resume
            and evaluation_path.is_file()
            and json.loads(evaluation_path.read_text()).get("best_epoch") == best_epoch
        ):
            evaluation = json.loads(evaluation_path.read_text())
            print("Reusing held-out test evaluation for the unchanged selected checkpoint.")
        else:
            evaluation = evaluate_selected_checkpoint(
                best_path,
                output_dir,
                splits,
                labels,
                args.batch_size,
                args.device,
            )

    gradcam_metadata: dict[str, Any] | None = None
    if args.skip_gradcam:
        existing_gradcam = output_dir / "gradcam" / "gradcam_report.json"
        if not existing_gradcam.is_file():
            existing_gradcam = output_dir / "gradcam_report.json"
        if existing_gradcam.is_file():
            gradcam_metadata = json.loads(existing_gradcam.read_text())
    else:
        gradcam_metadata = generate_gradcam_examples(
            best_path,
            output_dir / "gradcam",
            splits,
            labels,
            args.batch_size,
            args.device,
            args.seed,
            args.gradcam_samples,
        )

    _atomic_json(output_dir / "evaluation_report.json", evaluation)
    summary = {
        "dataset_root": args.dataset_root.expanduser().resolve().as_posix(),
        "output_dir": output_dir.as_posix(),
        "seed": args.seed,
        "class_mapping": json.loads(mapping_path.read_text()),
        "split_counts": preparation_report["actual_split_counts"],
        "best_checkpoint": best_path.resolve().as_posix(),
        "best_epoch": evaluation["best_epoch"],
        "epochs_completed": len(history),
        "training_duration_seconds": round(
            sum(float(epoch.get("epoch_seconds", 0.0)) for epoch in history), 2
        ),
        "test_metrics": evaluation["test_metrics"],
        "gradcam_examples": (
            {
                label: len(value["examples"])
                for label, value in gradcam_metadata["target_classes"].items()
            }
            if gradcam_metadata
            else None
        ),
        "localization_assessment": "Grad-CAM examples are approximate class attention only. No pixel-level labels are available to validate localization; manual samples do not justify 3D heatmap integration.",
    }
    _atomic_json(output_dir / "run_summary.json", summary)
    print("Pipeline complete:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument("--phash-distance", type=int, default=DUPLICATE_HAMMING_DISTANCE)
    parser.add_argument("--gradcam-samples", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-preparation", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--skip-gradcam", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("--epochs, --patience, and --batch-size must be positive")
    if not 0 <= args.phash_distance <= 8:
        parser.error("--phash-distance must be between 0 and 8")
    if args.gradcam_samples < 1:
        parser.error("--gradcam-samples must be positive")
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except Exception as exc:
        raise SystemExit(f"Pigmentation pipeline failed: {exc}") from exc
