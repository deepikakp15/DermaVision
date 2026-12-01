"""Evaluate image-class scores and unannotated Grad-CAM behavior.

Run from the project root with:
    python diagnose_feature_cams.py --samples-per-class 4

The validation split is used only to summarize score-gate behavior. The test
split is reported separately and is never used to select a threshold. CAM
statistics describe attention maps, not spatial accuracy: these datasets have
no pixel-level feature annotations.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from pigmentation_inference import (
    DEFAULT_CHECKPOINT,
    FEATURE_CAM_ACTIVATION_THRESHOLD,
    FEATURE_CAM_CLASSES,
    FEATURE_CAM_DIFFUSE_THRESHOLD,
    FEATURE_CAM_MAX_ACTIVE_FRACTION,
    FEATURE_CAM_SCORE_THRESHOLD,
    IMAGE_SIZE,
    inference_transform,
    load_checkpoint,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PROJECT_ROOT / "runs/pigmentation_training/manifest.csv"
DEFAULT_REPORT = PROJECT_ROOT / "runs/pigmentation_training/cam_diagnostics.json"
SCORE_THRESHOLDS = (0.50, 0.80, 0.90, 0.95, 0.99)


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    required = {"split", "label", "path", "relative_path"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must contain columns: {sorted(required)}")
    return rows


def _validation_threshold_summary(
    rows: list[dict[str, str]],
    model: torch.nn.Module,
    labels: list[str],
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Measure class score precision/recall on labeled validation data."""
    validation = [row for row in rows if row["split"] == "validation"]
    if not validation:
        raise ValueError("The manifest has no validation split.")
    transform = inference_transform()
    all_probabilities: list[np.ndarray] = []
    all_truth: list[str] = []
    model.eval()
    for start in range(0, len(validation), batch_size):
        batch_rows = validation[start : start + batch_size]
        tensors = []
        for row in batch_rows:
            with Image.open(row["path"]) as source:
                tensors.append(transform(ImageOps.exif_transpose(source).convert("RGB")))
        batch = torch.stack(tensors).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(batch), dim=1).cpu().numpy()
        all_probabilities.extend(probabilities)
        all_truth.extend(row["label"] for row in batch_rows)

    probabilities = np.asarray(all_probabilities, dtype=np.float64)
    predictions = np.asarray(labels)[probabilities.argmax(axis=1)]
    summary: dict[str, Any] = {
        "source_split": "validation",
        "sample_count": len(validation),
        "calibration_rule": "one-vs-rest score threshold; descriptive only, not probability calibration",
        "classes": {},
    }
    for label in FEATURE_CAM_CLASSES:
        if label not in labels:
            summary["classes"][label] = {"supported": False}
            continue
        column = probabilities[:, labels.index(label)]
        positive = np.asarray(all_truth) == label
        score_percentiles = {
            "positive": {
                str(p): (float(np.percentile(column[positive], p)) if positive.any() else None)
                for p in (10, 25, 50, 75, 90)
            },
            "negative": {
                str(p): (float(np.percentile(column[~positive], p)) if (~positive).any() else None)
                for p in (10, 25, 50, 75, 90)
            },
        }
        thresholds = {}
        for threshold in SCORE_THRESHOLDS:
            selected = column >= threshold
            true_positive = int(np.count_nonzero(selected & positive))
            false_positive = int(np.count_nonzero(selected & ~positive))
            support = int(np.count_nonzero(positive))
            thresholds[str(threshold)] = {
                "selected_count": int(selected.sum()),
                "true_positive": true_positive,
                "false_positive": false_positive,
                "precision": true_positive / max(1, true_positive + false_positive),
                "recall": true_positive / max(1, support),
            }
        summary["classes"][label] = {
            "supported": True,
            "positive_support": int(positive.sum()),
            "top_class_correct_count": int(np.count_nonzero((predictions == label) & positive)),
            "score_percentiles": score_percentiles,
            "score_gate_metrics": thresholds,
        }
    return summary


def _raw_cam_diagnostics(
    model: torch.nn.Module,
    labels: list[str],
    image: Image.Image,
    device: torch.device,
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, dict[str, Any]],
    tuple[int, ...],
    dict[str, np.ndarray],
]:
    """Compute all requested class CAMs before display score/diffuse gates."""
    activation: dict[str, torch.Tensor] = {}
    layer = model.features[-1]
    handle = layer.register_forward_hook(
        lambda _module, _inputs, output: activation.__setitem__("features", output)
    )
    try:
        model.zero_grad(set_to_none=True)
        tensor = inference_transform()(ImageOps.exif_transpose(image).convert("RGB"))
        logits = model(tensor.unsqueeze(0).to(device))
        probabilities = torch.softmax(logits, dim=1)[0]
        feature_tensor = activation["features"]
        scores = {label: float(probabilities[labels.index(label)].detach().cpu()) for label in FEATURE_CAM_CLASSES if label in labels}
        logits_by_class = {
            label: float(logits[0, labels.index(label)].detach().cpu())
            for label in FEATURE_CAM_CLASSES
            if label in labels
        }
        results: dict[str, dict[str, Any]] = {}
        normalized_maps: dict[str, np.ndarray] = {}
        for label in FEATURE_CAM_CLASSES:
            if label not in labels:
                results[label] = {"status": "unsupported_class", "rejection_reason": "Checkpoint has no output for this class."}
                continue
            gradient = torch.autograd.grad(
                logits[0, labels.index(label)],
                feature_tensor,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if gradient is None:
                results[label] = {"status": "attention_unavailable", "rejection_reason": "Target logit has no gradient at the hooked feature tensor."}
                continue
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            raw_cam = F.relu((weights * feature_tensor).sum(dim=1, keepdim=True))
            raw_cam = F.interpolate(
                raw_cam,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )[0, 0].detach().float().cpu().numpy()
            maximum = float(raw_cam.max())
            gradient_values = gradient.detach().float().cpu().numpy()
            row: dict[str, Any] = {
                "target_output_index": labels.index(label),
                "target_logit": logits_by_class[label],
                "gradient_target": f"logits[0, {labels.index(label)}] with respect to model.features[-1] output",
                "raw_cam": {
                    "min": float(raw_cam.min()),
                    "max": maximum,
                    "mean": float(raw_cam.mean()),
                    "std": float(raw_cam.std()),
                },
                "gradient": {
                    "min": float(gradient_values.min()),
                    "max": float(gradient_values.max()),
                    "mean": float(gradient_values.mean()),
                    "std": float(gradient_values.std()),
                    "mean_absolute": float(np.abs(gradient_values).mean()),
                },
                "activation_shape": list(feature_tensor.shape[1:]),
            }
            if not np.isfinite(raw_cam).all() or maximum <= 1e-8:
                row.update(status="insufficient_attention", rejection_reason="No finite positive Grad-CAM activation.")
                results[label] = row
                continue
            normalized = np.clip(raw_cam / maximum, 0.0, 1.0)
            normalized_maps[label] = normalized
            concentration = float(np.mean(normalized >= FEATURE_CAM_DIFFUSE_THRESHOLD))
            score = scores[label]
            if score < FEATURE_CAM_SCORE_THRESHOLD:
                status = "insufficient_evidence"
                reason = f"Class score {score:.6f} is below configured threshold {FEATURE_CAM_SCORE_THRESHOLD:.2f}."
            elif concentration > FEATURE_CAM_MAX_ACTIVE_FRACTION:
                status = "diffuse_attention"
                reason = (
                    f"{concentration:.4f} of crop pixels have normalized CAM >= "
                    f"{FEATURE_CAM_DIFFUSE_THRESHOLD:.2f}; limit is {FEATURE_CAM_MAX_ACTIVE_FRACTION:.2f}."
                )
            else:
                status = "approximate_attention"
                reason = None
            row.update(
                status=status,
                rejection_reason=reason,
                normalized_cam={
                    "min": float(normalized.min()),
                    "max": float(normalized.max()),
                    "mean": float(normalized.mean()),
                    "std": float(normalized.std()),
                },
                activation_concentration={
                    "fraction_ge_0_2": concentration,
                    "fraction_ge_0_8": float(np.mean(normalized >= FEATURE_CAM_ACTIVATION_THRESHOLD)),
                    "fraction_ge_0_99": float(np.mean(normalized >= 0.99)),
                },
            )
            results[label] = row
        return scores, logits_by_class, results, tuple(feature_tensor.shape[1:]), normalized_maps
    finally:
        handle.remove()


def _select_examples(
    rows: list[dict[str, str]],
    split: str,
    samples_per_class: int,
    seed: int,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    selected = []
    for label in FEATURE_CAM_CLASSES:
        candidates = sorted(
            (row for row in rows if row["split"] == split and row["label"] == label),
            key=lambda row: row["relative_path"],
        )
        if not candidates:
            continue
        chosen = rng.sample(candidates, min(samples_per_class, len(candidates)))
        if split == "test" and label == "wrinkles":
            fixture = next(
                (row for row in candidates if row["relative_path"] == "wrinkles/wrinkles41.png"),
                None,
            )
            if fixture is not None and fixture not in chosen:
                chosen[-1] = fixture
        selected.extend(chosen)
    return selected


def run_diagnostics(
    manifest_path: Path = DEFAULT_MANIFEST,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    report_path: Path = DEFAULT_REPORT,
    samples_per_class: int = 4,
    seed: int = 2026,
) -> dict[str, Any]:
    rows = _read_manifest(manifest_path)
    model, labels, checkpoint = load_checkpoint(checkpoint_path, "cpu")
    device = torch.device("cpu")
    threshold_summary = _validation_threshold_summary(rows, model, labels, device)
    examples = []
    maps_by_true_class: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for split in ("validation", "test"):
        for row in _select_examples(rows, split, samples_per_class, seed):
            with Image.open(row["path"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            scores, logits_by_class, cams, layer_shape, normalized_maps = _raw_cam_diagnostics(
                model, labels, image, device
            )
            for feature, values in normalized_maps.items():
                maps_by_true_class[row["label"]][feature].append(values)
            examples.append(
                {
                    "split": split,
                    "relative_path": row["relative_path"],
                    "ground_truth_class": row["label"],
                    "predicted_class": max(scores, key=scores.get),
                    "class_scores": scores,
                    "class_logits": logits_by_class,
                    "cam_layer": "model.features[-1]",
                    "cam_layer_output_shape": list(layer_shape),
                    "class_cam_diagnostics": cams,
                }
            )
    cam_variation: dict[str, Any] = {}
    cam_summary: dict[str, Any] = {}
    for feature in FEATURE_CAM_CLASSES:
        positive_samples = maps_by_true_class.get(feature, {}).get(feature, [])
        pairwise_correlations = []
        pairwise_mae = []
        for left_index in range(len(positive_samples)):
            left = positive_samples[left_index].ravel()
            for right_index in range(left_index + 1, len(positive_samples)):
                right = positive_samples[right_index].ravel()
                if left.std() > 1e-8 and right.std() > 1e-8:
                    pairwise_correlations.append(float(np.corrcoef(left, right)[0, 1]))
                pairwise_mae.append(float(np.mean(np.abs(left - right))))
        cam_variation[feature] = {
            "ground_truth_class": feature,
            "sample_count": len(positive_samples),
            "mean_pairwise_pearson": (
                float(np.mean(pairwise_correlations)) if pairwise_correlations else None
            ),
            "mean_pairwise_absolute_difference": (
                float(np.mean(pairwise_mae)) if pairwise_mae else None
            ),
            "interpretation": "Same-folder-label spatial variation descriptor only; not evidence of correct localization.",
        }
        by_split: dict[str, Any] = {}
        for split in ("validation", "test"):
            feature_rows = [
                row for row in examples
                if row["split"] == split and row["ground_truth_class"] == feature
            ]
            feature_details = [row["class_cam_diagnostics"][feature] for row in feature_rows]
            by_split[split] = {
                "sample_count": len(feature_rows),
                "status_counts": {
                    status: sum(detail.get("status") == status for detail in feature_details)
                    for status in sorted({detail.get("status") for detail in feature_details})
                },
                "mean_raw_cam_std": (
                    float(np.mean([detail["raw_cam"]["std"] for detail in feature_details if "raw_cam" in detail]))
                    if any("raw_cam" in detail for detail in feature_details) else None
                ),
                "mean_normalized_cam_std": (
                    float(np.mean([detail["normalized_cam"]["std"] for detail in feature_details if "normalized_cam" in detail]))
                    if any("normalized_cam" in detail for detail in feature_details) else None
                ),
                "mean_fraction_ge_0_2": (
                    float(np.mean([detail["activation_concentration"]["fraction_ge_0_2"] for detail in feature_details if "activation_concentration" in detail]))
                    if any("activation_concentration" in detail for detail in feature_details) else None
                ),
                "mean_fraction_ge_0_99": (
                    float(np.mean([detail["activation_concentration"]["fraction_ge_0_99"] for detail in feature_details if "activation_concentration" in detail]))
                    if any("activation_concentration" in detail for detail in feature_details) else None
                ),
            }
        cam_summary[feature] = by_split
    report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_metadata": {
            "labels": labels,
            "architecture": checkpoint.get("architecture"),
            "best_epoch": checkpoint.get("best_epoch"),
            "image_size": checkpoint.get("image_size"),
            "mean": checkpoint.get("mean"),
            "std": checkpoint.get("std"),
            "validation_metrics": checkpoint.get("validation_metrics"),
        },
        "method": {
            "target": "each output logit independently; all four classes evaluated for every sampled image",
            "target_layer": "model.features[-1]",
            "display_score_threshold": FEATURE_CAM_SCORE_THRESHOLD,
            "diffuse_threshold": FEATURE_CAM_DIFFUSE_THRESHOLD,
            "max_active_fraction": FEATURE_CAM_MAX_ACTIVE_FRACTION,
            "activation_threshold": FEATURE_CAM_ACTIVATION_THRESHOLD,
            "threshold_calibration": "score gate summarized on labeled validation split only; no spatial calibration is possible without pixel labels",
        },
        "validation_score_gate": threshold_summary,
        "cam_examples_per_class_per_split": samples_per_class,
        "cam_examples": examples,
        "cam_variation_by_target_class": cam_variation,
        "cam_summary_by_ground_truth_and_split": cam_summary,
        "localization_limit": "The manifest supplies image-level folder labels only. CAM concentration and image-to-image variation do not validate feature location.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--samples-per-class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.samples_per_class < 1:
        parser.error("--samples-per-class must be at least 1")
    report = run_diagnostics(
        args.manifest, args.checkpoint, args.output, args.samples_per_class, args.seed
    )
    print(f"Wrote diagnostic report: {args.output}")
    print(f"Validation images scored: {report['validation_score_gate']['sample_count']}")
    print(f"Sampled image CAM reports: {len(report['cam_examples'])}")
    for label, result in report["validation_score_gate"]["classes"].items():
        if result.get("supported"):
            at_gate = result["score_gate_metrics"][str(FEATURE_CAM_SCORE_THRESHOLD)]
            print(
                f"{label}: validation gate precision={at_gate['precision']:.3f} "
                f"recall={at_gate['recall']:.3f} selected={at_gate['selected_count']}"
            )


if __name__ == "__main__":
    main()
