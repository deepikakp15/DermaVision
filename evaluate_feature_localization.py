"""Evaluate appearance-candidate maps against manually labeled face masks.

Manifest CSV columns: ``feature,image_path,mask_path``. Paths may be absolute
or relative to the manifest. The evaluator uses soft Dice on the existing
[0, 1] candidate response, so it does not tune or apply a held-out threshold.
With no annotation manifest it reports that localization quality is unverified.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from reconstruction import detect_face_landmarks
from skin_map import build_skin_map

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "feature-localization" / "annotations.csv"
FEATURE_MAP_FIELDS = {
    "pigmentation": "dark_spots",
    "pores": "pores",
    "wrinkles": "wrinkles",
    "redness": "redness",
}


def soft_dice_score(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    """Calculate soft pixel Dice for a [0, 1] response and binary mask."""
    predicted = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(ground_truth, dtype=np.float64)
    if predicted.shape != truth.shape or predicted.ndim != 2:
        raise ValueError("Prediction and ground-truth mask must be equal-sized 2D arrays.")
    if (
        not np.isfinite(predicted).all()
        or not np.isfinite(truth).all()
        or np.any(predicted < 0)
        or np.any(predicted > 1)
        or np.any(truth < 0)
        or np.any(truth > 1)
    ):
        raise ValueError("Soft Dice inputs must be finite and within [0, 1].")
    denominator = float(predicted.sum() + truth.sum())
    if denominator == 0:
        return 1.0
    return float(2.0 * np.sum(predicted * truth) / denominator)


def _resolve_path(value: str, manifest_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (manifest_dir / path).resolve()


def evaluate_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {
            "status": "blocked_missing_ground_truth",
            "metric": "soft_dice",
            "threshold": None,
            "target": 0.70,
            "target_met": None,
            "sample_count": 0,
            "classes": {
                feature: {"sample_count": 0, "mean_soft_dice": None}
                for feature in FEATURE_MAP_FIELDS
            },
            "reason": (
                f"No manually labeled facial feature masks were found at {manifest_path}. "
                "Create a CSV with feature,image_path,mask_path rows; masks must be "
                "binary PNGs in the same EXIF-oriented image coordinates."
            ),
        }

    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"feature", "image_path", "mask_path"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must contain columns: {sorted(required)}")

    results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        feature = row["feature"].strip().lower()
        if feature not in FEATURE_MAP_FIELDS:
            raise ValueError(f"Unsupported feature in manifest: {feature}")
        image_path = _resolve_path(row["image_path"], manifest_path.parent)
        mask_path = _resolve_path(row["mask_path"], manifest_path.parent)
        sample: dict[str, Any] = {"image": str(image_path), "mask": str(mask_path)}
        try:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            with Image.open(mask_path) as source:
                truth_image = ImageOps.exif_transpose(source).convert("L")
            truth = (np.asarray(truth_image) >= 128).astype(np.float32)
            if truth.shape != (image.height, image.width):
                raise ValueError("Mask dimensions must match the EXIF-oriented photo.")
            landmarks = detect_face_landmarks(image)
            output = build_skin_map(np.asarray(image), landmarks)
            encoded = output["maps"][FEATURE_MAP_FIELDS[feature]]
            decoded = cv2.imdecode(
                np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8),
                cv2.IMREAD_GRAYSCALE,
            )
            if decoded is None:
                raise ValueError("The candidate map PNG could not be decoded.")
            prediction = cv2.resize(
                decoded.astype(np.float32) / 255.0,
                (image.width, image.height),
                interpolation=cv2.INTER_LINEAR,
            )
            sample["soft_dice"] = soft_dice_score(prediction, truth)
        except Exception as exc:
            sample["error"] = str(exc)
        results[feature].append(sample)

    classes: dict[str, Any] = {}
    all_scores: list[float] = []
    for feature in FEATURE_MAP_FIELDS:
        samples = results[feature]
        scores = [sample["soft_dice"] for sample in samples if "soft_dice" in sample]
        all_scores.extend(scores)
        classes[feature] = {
            "sample_count": len(scores),
            "failed_count": len(samples) - len(scores),
            "mean_soft_dice": float(np.mean(scores)) if scores else None,
            "samples": samples,
        }
    mean_score = float(np.mean(all_scores)) if all_scores else None
    return {
        "status": "evaluated" if all_scores else "no_evaluable_samples",
        "metric": "soft_dice",
        "threshold": None,
        "target": 0.70,
        "target_met": mean_score >= 0.70 if mean_score is not None else None,
        "sample_count": len(all_scores),
        "classes": classes,
        "reason": (
            "Soft Dice compares the unthresholded appearance response to manual masks. "
            "This measures the candidate filter only, not classifier accuracy or clinical validity."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    print(json.dumps(evaluate_manifest(args.manifest.expanduser().resolve()), indent=2))


if __name__ == "__main__":
    main()
