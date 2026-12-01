"""Evaluate the active image classifier on a separate, authorized face set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn

from pigmentation_inference import (
    DEFAULT_CHECKPOINT,
    load_checkpoint,
    predict_category,
)
from train_pigmentation_pipeline import (
    DEFAULT_DATASET,
    DUPLICATE_HAMMING_DISTANCE,
    _perceptual_hash,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAINING_MANIFEST = (
    PROJECT_ROOT / "runs" / "pigmentation_training" / "manifest.csv"
)
SUPPORTED_LABELS = (
    "Redness",
    "dark spots",
    "inflammatory acne",
    "non inflammatory acne black heads",
    "non inflammatory acne white heads",
    "pigmentation",
    "pores",
    "wrinkles",
)
REQUIRED_COLUMNS = (
    "filename",
    "source",
    "rights_basis",
    "rights_reference",
    "rights_verified",
    *SUPPORTED_LABELS,
)
DIVERSITY_COLUMNS = (
    "skin_tone_group",
    "lighting",
    "view_angle",
    "image_quality",
)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MINIMUM_IMAGES = 25
logger = logging.getLogger("dermavision.external_evaluation")

FaceDetector = Callable[[Image.Image], Sequence[Sequence[float]]]
Predictor = Callable[
    [Image.Image, nn.Module, list[str]],
    list[dict[str, float | str]],
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _training_fingerprints(manifest_path: Path) -> tuple[set[str], list[int]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Training manifest required for leakage checks: {manifest_path}"
        )
    hashes: set[str] = set()
    perceptual_hashes: list[int] = []
    splits: set[str] = set()
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"split", "sha256", "phash"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "Training manifest must contain split, sha256, and phash columns."
            )
        for row in reader:
            digest = row.get("sha256", "").strip().lower()
            try:
                decoded_digest = bytes.fromhex(digest)
            except ValueError as exc:
                raise ValueError(
                    "Training manifest contains an invalid sha256 value."
                ) from exc
            if len(decoded_digest) != 32:
                raise ValueError("Training manifest contains an invalid sha256 value.")
            hashes.add(digest)
            encoded_perceptual_hash = (row.get("phash") or "").strip().lower()
            if len(encoded_perceptual_hash) != 16:
                raise ValueError(
                    "Training manifest contains an invalid perceptual hash."
                )
            try:
                perceptual_hashes.append(int(encoded_perceptual_hash, 16))
            except ValueError as exc:
                raise ValueError(
                    "Training manifest contains an invalid perceptual hash."
                ) from exc
            splits.add((row.get("split") or "").strip())
    if not hashes or not {"train", "validation", "test"}.issubset(splits):
        raise ValueError(
            "Training manifest must include records from train, validation, and test."
        )
    return hashes, perceptual_hashes


def _read_external_manifest(
    images_directory: Path,
    manifest_path: Path,
    training_manifest: Path,
) -> list[dict[str, Any]]:
    images_root = images_directory.expanduser().resolve()
    if not images_root.is_dir():
        raise NotADirectoryError(f"Evaluation image folder not found: {images_root}")
    training_root = DEFAULT_DATASET.expanduser().resolve()
    if images_root == training_root or training_root in images_root.parents:
        raise ValueError("External evaluation images must be outside the training dataset.")

    training_hashes, training_perceptual_hashes = _training_fingerprints(
        training_manifest
    )
    rows: list[dict[str, Any]] = []
    filenames: set[str] = set()
    image_hashes: set[str] = set()
    evaluation_perceptual_hashes: list[tuple[str, int]] = []
    with manifest_path.expanduser().resolve().open(
        newline="", encoding="utf-8"
    ) as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("Evaluation manifest must have a CSV header.")
        missing_columns = set(REQUIRED_COLUMNS) - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                "Evaluation manifest is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        for line_number, raw in enumerate(reader, start=2):
            filename = (raw.get("filename") or "").strip()
            image_name = Path(filename)
            if (
                not filename
                or image_name.name != filename
                or "\\" in filename
                or image_name.suffix.lower() not in SUPPORTED_EXTENSIONS
            ):
                raise ValueError(
                    f"Manifest line {line_number} must name a supported image file "
                    "directly inside the evaluation folder."
                )
            if filename in filenames:
                raise ValueError(f"Duplicate filename in evaluation manifest: {filename}")
            filenames.add(filename)

            source = (raw.get("source") or "").strip()
            rights_basis = (raw.get("rights_basis") or "").strip()
            rights_reference = (raw.get("rights_reference") or "").strip()
            rights_verified = (raw.get("rights_verified") or "").strip().lower()
            if not source or not rights_basis or not rights_reference:
                raise ValueError(
                    f"Manifest line {line_number} needs source, rights_basis, "
                    "and rights_reference."
                )
            if rights_verified != "true":
                raise ValueError(
                    f"Manifest line {line_number} is not marked rights_verified=true. "
                    "Review the actual terms or consent before evaluation."
                )

            ground_truth: dict[str, int | None] = {}
            for label in SUPPORTED_LABELS:
                value = (raw.get(label) or "").strip().lower()
                if value == "1":
                    ground_truth[label] = 1
                elif value == "0":
                    ground_truth[label] = 0
                elif value == "unknown":
                    ground_truth[label] = None
                else:
                    raise ValueError(
                        f"Manifest line {line_number} label {label!r} must be "
                        "'1', '0', or 'unknown'."
                    )

            image_path = images_root / filename
            if not image_path.is_file() or image_path.resolve().parent != images_root:
                raise FileNotFoundError(
                    f"Evaluation image is missing or outside its folder: {filename}"
                )
            image_hash = _sha256(image_path)
            if image_hash in training_hashes:
                raise ValueError(
                    f"Evaluation image overlaps the classifier training/validation/test "
                    f"data: {filename}"
                )
            if image_hash in image_hashes:
                raise ValueError(
                    f"Evaluation images must be distinct by content: {filename}"
                )
            image_hashes.add(image_hash)

            perceptual_hash: int | None = None
            preflight_decode_failed = False
            try:
                with Image.open(image_path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    image.load()
                    perceptual_hash = _perceptual_hash(image)
            except (OSError, UnidentifiedImageError, ValueError):
                preflight_decode_failed = True
            if perceptual_hash is not None:
                if any(
                    (perceptual_hash ^ training_hash).bit_count()
                    <= DUPLICATE_HAMMING_DISTANCE
                    for training_hash in training_perceptual_hashes
                ):
                    raise ValueError(
                        "Evaluation image is a perceptual near-duplicate of "
                        f"training/validation/test data: {filename}"
                    )
                for prior_filename, prior_hash in evaluation_perceptual_hashes:
                    if (
                        (perceptual_hash ^ prior_hash).bit_count()
                        <= DUPLICATE_HAMMING_DISTANCE
                    ):
                        raise ValueError(
                            "Evaluation images must not contain perceptual "
                            f"near-duplicates: {prior_filename} and {filename}"
                        )
                evaluation_perceptual_hashes.append((filename, perceptual_hash))
            rows.append(
                {
                    "filename": filename,
                    "path": image_path,
                    "preflight_decode_failed": preflight_decode_failed,
                    "source": source,
                    "rights_basis": rights_basis,
                    "rights_reference": rights_reference,
                    "ground_truth": ground_truth,
                    "diversity": {
                        column: (raw.get(column) or "").strip() or "unknown"
                        for column in DIVERSITY_COLUMNS
                    },
                }
            )

    if len(rows) < MINIMUM_IMAGES:
        raise ValueError(
            f"At least {MINIMUM_IMAGES} distinct, authorized images are required; "
            f"manifest contains {len(rows)}."
        )
    return rows


def _load_face_detector() -> FaceDetector:
    from reconstruction import detect_face_landmarks

    return detect_face_landmarks


def _validate_predictions(
    predictions: list[dict[str, float | str]],
    labels: list[str],
) -> tuple[str, float, dict[str, float]]:
    scores: dict[str, float] = {}
    for row in predictions:
        category = row.get("category")
        score = row.get("probability")
        if (
            not isinstance(category, str)
            or category not in labels
            or not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not 0.0 <= score <= 1.0
        ):
            raise ValueError("Classifier returned an invalid category score.")
        scores[category] = float(score)
    if set(scores) != set(labels):
        raise ValueError("Classifier output categories do not match checkpoint labels.")
    top_category = max(scores, key=scores.__getitem__)
    return top_category, scores[top_category], scores


def _class_metrics(
    processed_rows: list[dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    true_positive = false_positive = false_negative = true_negative = 0
    known_count = positive_support = negative_support = 0
    for row in processed_rows:
        actual = row["ground_truth"][label]
        if actual is None:
            continue
        predicted = int(row["predicted_category"] == label)
        known_count += 1
        if actual:
            positive_support += 1
            if predicted:
                true_positive += 1
            else:
                false_negative += 1
        else:
            negative_support += 1
            if predicted:
                false_positive += 1
            else:
                true_negative += 1

    confusion_matrix = {
        "labels": ["absent", "present"],
        "rows_actual_columns_predicted": [
            [true_negative, false_positive],
            [false_negative, true_positive],
        ],
    }
    if not positive_support or not negative_support:
        return {
            "status": "insufficient_labeled_positives_and_negatives",
            "known_labels": known_count,
            "positive_support": positive_support,
            "negative_support": negative_support,
            "confusion_matrix": confusion_matrix,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = true_positive / positive_support
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "status": "measured",
        "known_labels": known_count,
        "positive_support": positive_support,
        "negative_support": negative_support,
        "confusion_matrix": confusion_matrix,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_external_dataset(
    images_directory: Path,
    manifest_path: Path,
    *,
    training_manifest: Path = DEFAULT_TRAINING_MANIFEST,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    model: nn.Module | None = None,
    labels: list[str] | None = None,
    face_detector: FaceDetector | None = None,
    predictor: Predictor = predict_category,
) -> dict[str, Any]:
    """Run a leakage-checked, rights-attested evaluation without training."""
    rows = _read_external_manifest(
        images_directory,
        manifest_path,
        training_manifest,
    )
    metadata: Mapping[str, Any] = {}
    if (model is None) != (labels is None):
        raise ValueError("Provide both an injected model and labels, or neither.")
    if model is None and labels is None:
        model, labels, metadata = load_checkpoint(checkpoint_path)
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Checkpoint labels must be a unique non-empty list.")
    if model is None:
        raise ValueError("Classifier model could not be loaded.")
    if set(labels) != set(SUPPORTED_LABELS):
        raise ValueError("Checkpoint labels do not match the evaluation manifest classes.")
    if face_detector is None:
        face_detector = _load_face_detector()

    image_results: list[dict[str, Any]] = []
    for row in rows:
        result: dict[str, Any] = {
            "filename": row["filename"],
            "source": row["source"],
            "rights_basis": row["rights_basis"],
            "rights_reference": row["rights_reference"],
            "rights_verified_by_manifest": True,
            "ground_truth": row["ground_truth"],
            "diversity": row["diversity"],
            "image_decoded": False,
            "face_detected": None,
            "prediction_succeeded": False,
            "processing_status": "not_processed",
        }
        if row["preflight_decode_failed"]:
            result["processing_status"] = "image_decode_failed"
            result["error"] = "Image could not be decoded."
            image_results.append(result)
            continue
        try:
            with Image.open(row["path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
        except (OSError, UnidentifiedImageError, ValueError):
            result["processing_status"] = "image_decode_failed"
            result["error"] = "Image could not be decoded."
            image_results.append(result)
            continue
        result["image_decoded"] = True

        try:
            landmarks = face_detector(image)
        except (RuntimeError, ValueError) as exc:
            result["processing_status"] = "face_detection_failed"
            result["error"] = str(exc)
            image_results.append(result)
            continue
        if not landmarks:
            result["processing_status"] = "face_not_detected"
            result["face_detected"] = False
            result["error"] = "No face was detected."
            image_results.append(result)
            continue
        result["face_detected"] = True

        try:
            predictions = predictor(image, model, labels)
            top_category, top_score, scores = _validate_predictions(
                predictions, labels
            )
        except (RuntimeError, ValueError) as exc:
            result["processing_status"] = "inference_failed"
            result["error"] = str(exc)
            image_results.append(result)
            continue

        result["prediction_succeeded"] = True
        result["processing_status"] = "processed"
        result["predicted_category"] = top_category
        result["top_category_score"] = round(top_score, 6)
        result["category_scores"] = {
            label: round(scores[label], 6) for label in labels
        }
        image_results.append(result)

    processed_rows = [
        row for row in image_results if row["processing_status"] == "processed"
    ]
    per_class = {
        label: _class_metrics(processed_rows, label)
        for label in labels
    }
    strict_rows = [
        row
        for row in processed_rows
        if all(value is not None for value in row["ground_truth"].values())
        and sum(row["ground_truth"].values()) == 1
    ]
    multiclass_confusion = None
    if strict_rows:
        matrix = [[0 for _ in labels] for _ in labels]
        label_indices = {label: index for index, label in enumerate(labels)}
        for row in strict_rows:
            actual_label = next(
                label
                for label, value in row["ground_truth"].items()
                if value == 1
            )
            matrix[label_indices[actual_label]][
                label_indices[row["predicted_category"]]
            ] += 1
        multiclass_confusion = {
            "labels": labels,
            "rows_actual_columns_predicted": matrix,
            "samples": len(strict_rows),
        }
        strict_accuracy = round(
            sum(matrix[index][index] for index in range(len(labels)))
            / len(strict_rows),
            4,
        )
    else:
        strict_accuracy = None

    diversity_summary = {
        column: dict(
            sorted(
                Counter(row["diversity"][column] for row in rows).items()
            )
        )
        for column in DIVERSITY_COLUMNS
    }
    diversity_metadata_complete = all(
        row["diversity"][column] != "unknown"
        for row in rows
        for column in DIVERSITY_COLUMNS
    )
    return {
        "task": "single-label image-category top-1 evaluation",
        "checkpoint": checkpoint_path.name if metadata else "injected test model",
        "checkpoint_best_epoch": metadata.get("best_epoch"),
        "checkpoint_labels": labels,
        "score_semantics": (
            "Uncalibrated mutually exclusive category scores; not skin coverage "
            "or confirmed clinical findings."
        ),
        "rights_check": (
            "Every row supplied rights_verified=true, a source, a rights basis, "
            "and a verification reference. This is an auditable submitter "
            "attestation; the evaluator does not independently adjudicate licenses."
        ),
        "leakage_check": {
            "training_manifest": training_manifest.name,
            "training_content_hash_overlap": 0,
            "training_near_duplicate_overlap": 0,
            "near_duplicate_hamming_distance_threshold": DUPLICATE_HAMMING_DISTANCE,
        },
        "input_images": len(rows),
        "minimum_successful_images": MINIMUM_IMAGES,
        "meets_minimum_successful_images": len(processed_rows) >= MINIMUM_IMAGES,
        "processing": {
            "succeeded": len(processed_rows),
            "failed": len(rows) - len(processed_rows),
            "success_rate": round(len(processed_rows) / len(rows), 4),
            "face_detected": sum(row["face_detected"] is True for row in image_results),
            "image_decode_failures": sum(
                row["processing_status"] == "image_decode_failed"
                for row in image_results
            ),
            "face_detection_failures": sum(
                row["processing_status"] in {
                    "face_detection_failed",
                    "face_not_detected",
                }
                for row in image_results
            ),
            "inference_failures": sum(
                row["processing_status"] == "inference_failed"
                for row in image_results
            ),
        },
        "diversity_metadata_counts": diversity_summary,
        "diversity_metadata_complete": diversity_metadata_complete,
        "classification_metrics": {
            "scoring_rule": "Predicted presence for a category means it was the model's top-1 class.",
            "per_class": per_class,
            "strict_single_label_confusion_matrix": multiclass_confusion,
            "strict_single_label_samples": len(strict_rows),
            "strict_single_label_accuracy": strict_accuracy,
        },
        "images": image_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the active classifier on a separate, rights-attested face set."
    )
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--training-manifest",
        type=Path,
        default=DEFAULT_TRAINING_MANIFEST,
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = evaluate_external_dataset(
        args.images,
        args.manifest,
        training_manifest=args.training_manifest,
        checkpoint_path=args.checkpoint,
    )
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is None:
        print(serialized, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(args.output)
        logger.info("Wrote external evaluation report to %s", args.output)


if __name__ == "__main__":
    main()
