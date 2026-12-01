#!/usr/bin/env python3
"""Evaluate a candidate on an independent set and optionally promote it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluate_skin_classifier import MINIMUM_IMAGES, evaluate_external_dataset
from pigmentation_inference import DEFAULT_CHECKPOINT, load_checkpoint
from photo_storage import PhotoStorageError, _metadata_rows, _request_supabase
from training_dataset import EXPORT_ROOT, RUN_ROOT

MIN_PER_CLASS_F1_TOLERANCE = 0.02
PROJECT_ROOT = Path(__file__).resolve().parent
RELEASE_ARCHIVE = PROJECT_ROOT / "runs" / "model_release_archive"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_record(dataset_version: str) -> dict[str, Any]:
    try:
        response = _request_supabase(
            "GET",
            "/rest/v1/dermavision_training_datasets",
            params={
                "select": "dataset_version,manifest_sha256,revoked_at",
                "dataset_version": f"eq.{dataset_version}",
            },
        )
        rows = _metadata_rows(response)
    except PhotoStorageError as exc:
        raise RuntimeError("Dataset release metadata could not be verified.") from exc
    if not rows or rows[0].get("revoked_at") is not None:
        raise ValueError("Dataset version is missing or revoked.")
    manifest_path = EXPORT_ROOT / dataset_version / "manifest.csv"
    if not manifest_path.is_file() or _sha256(manifest_path) != rows[0].get(
        "manifest_sha256"
    ):
        raise ValueError("Dataset manifest does not match its registered version.")
    return rows[0]


def _successful_evaluation(report: dict[str, Any]) -> bool:
    processing = report.get("processing", {})
    metrics = report.get("classification_metrics", {})
    per_class = metrics.get("per_class", {})
    return (
        report.get("meets_minimum_successful_images") is True
        and processing.get("failed") == 0
        and processing.get("succeeded", 0) >= MINIMUM_IMAGES
        and metrics.get("strict_single_label_samples", 0) >= MINIMUM_IMAGES
        and isinstance(metrics.get("strict_single_label_accuracy"), (int, float))
        and bool(per_class)
        and all(metric.get("support", 0) > 0 for metric in per_class.values())
    )


def _performance_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not _successful_evaluation(baseline):
        reasons.append("The active model did not complete the required held-out evaluation.")
    if not _successful_evaluation(candidate):
        reasons.append("The candidate did not complete the required held-out evaluation.")
    baseline_metrics = baseline.get("classification_metrics", {})
    candidate_metrics = candidate.get("classification_metrics", {})
    baseline_accuracy = baseline_metrics.get("strict_single_label_accuracy")
    candidate_accuracy = candidate_metrics.get("strict_single_label_accuracy")
    if (
        isinstance(baseline_accuracy, (int, float))
        and isinstance(candidate_accuracy, (int, float))
        and candidate_accuracy < baseline_accuracy
    ):
        reasons.append("Candidate strict accuracy is below the active model.")
    baseline_classes = baseline_metrics.get("per_class", {})
    candidate_classes = candidate_metrics.get("per_class", {})
    if set(baseline_classes) != set(candidate_classes):
        reasons.append("Candidate and active model class metrics do not match.")
    else:
        for label in sorted(baseline_classes):
            old_f1 = baseline_classes[label].get("f1")
            new_f1 = candidate_classes[label].get("f1")
            if (
                isinstance(old_f1, (int, float))
                and isinstance(new_f1, (int, float))
                and new_f1 < old_f1 - MIN_PER_CLASS_F1_TOLERANCE
            ):
                reasons.append(
                    f"Candidate per-class F1 for {label!r} regresses by more than "
                    f"{MIN_PER_CLASS_F1_TOLERANCE:.2f}."
                )
    return not reasons, reasons


def evaluate_candidate(
    *,
    dataset_version: str,
    candidate_checkpoint: Path,
    candidate_training_manifest: Path,
    images: Path,
    manifest: Path,
) -> dict[str, Any]:
    _dataset_record(dataset_version)
    candidate_checkpoint = candidate_checkpoint.expanduser().resolve()
    candidate_run = candidate_checkpoint.parent
    expected_run_dir = (RUN_ROOT / dataset_version).resolve()
    if candidate_run != expected_run_dir or candidate_checkpoint.name != "best.pt":
        raise ValueError("Candidate checkpoint must come from this version's isolated training run.")
    if candidate_training_manifest.expanduser().resolve() != (
        candidate_run / "manifest.csv"
    ).resolve():
        raise ValueError("Candidate training manifest must come from the same isolated run.")
    run_summary_path = candidate_run / "run_summary.json"
    if not run_summary_path.is_file():
        raise ValueError("Candidate training run summary is missing.")
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    if Path(run_summary.get("dataset_root", "")).resolve() != (
        EXPORT_ROOT / dataset_version
    ).resolve():
        raise ValueError("Candidate was not trained from the registered opt-in dataset.")
    candidate_report_path = candidate_run / "evaluation_report.json"
    if not candidate_report_path.is_file():
        raise ValueError("Candidate held-out training evaluation is missing.")
    candidate_training_report = json.loads(
        candidate_report_path.read_text(encoding="utf-8")
    )
    if candidate_training_report.get("test_metrics", {}).get("samples", 0) <= 0:
        raise ValueError("Candidate has no held-out test results.")

    _, active_labels, _ = load_checkpoint(DEFAULT_CHECKPOINT)
    _, candidate_labels, _ = load_checkpoint(candidate_checkpoint)
    if set(active_labels) != set(candidate_labels):
        raise ValueError("Candidate and active model class mappings differ.")

    baseline = evaluate_external_dataset(
        images,
        manifest,
        training_manifest=DEFAULT_CHECKPOINT.with_name("manifest.csv"),
        checkpoint_path=DEFAULT_CHECKPOINT,
    )
    candidate = evaluate_external_dataset(
        images,
        manifest,
        training_manifest=candidate_training_manifest,
        checkpoint_path=candidate_checkpoint,
    )
    passed, reasons = _performance_gate(baseline, candidate)
    return {
        "dataset_version": dataset_version,
        "candidate_sha256": _sha256(candidate_checkpoint),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "checks": {
            "minimum_successful_images": MINIMUM_IMAGES,
            "candidate_accuracy_must_not_regress": True,
            "maximum_per_class_f1_regression": MIN_PER_CLASS_F1_TOLERANCE,
            "same_class_mapping": True,
            "independent_rights_attested_set": True,
        },
        "passed": passed,
        "reasons": reasons,
        "baseline": baseline,
        "candidate": candidate,
    }


def _promote(candidate_checkpoint: Path, dataset_version: str, report: dict[str, Any]) -> None:
    if not report["passed"]:
        raise ValueError("Candidate failed release checks and cannot be promoted.")
    candidate_checkpoint = candidate_checkpoint.resolve()
    active_checkpoint = DEFAULT_CHECKPOINT.resolve()
    candidate_evaluation = candidate_checkpoint.with_name("evaluation_report.json")
    candidate_manifest = candidate_checkpoint.with_name("manifest.csv")
    candidate_mapping = candidate_checkpoint.with_name("class_mapping.json")
    active_evaluation = active_checkpoint.with_name("evaluation_report.json")
    active_manifest = active_checkpoint.with_name("manifest.csv")
    active_mapping = active_checkpoint.with_name("class_mapping.json")
    if not all(
        path.is_file()
        for path in (candidate_evaluation, candidate_manifest, candidate_mapping)
    ):
        raise FileNotFoundError("Candidate run metadata is incomplete.")

    model_version = f"{active_checkpoint.name}:{report['candidate_sha256']}"
    if _sha256(active_checkpoint) == report["candidate_sha256"]:
        raise ValueError("Candidate checkpoint is already the active model.")
    RELEASE_ARCHIVE.mkdir(parents=True, exist_ok=True)
    release_stem = model_version.replace(":", "-")
    backup_checkpoint = RELEASE_ARCHIVE / f"{release_stem}.previous.pt"
    backup_evaluation = RELEASE_ARCHIVE / f"{release_stem}.previous.json"
    backup_manifest = RELEASE_ARCHIVE / f"{release_stem}.previous.manifest.csv"
    backup_mapping = RELEASE_ARCHIVE / f"{release_stem}.previous.class_mapping.json"
    shutil.copy2(active_checkpoint, backup_checkpoint)
    had_active_evaluation = active_evaluation.exists()
    if had_active_evaluation:
        shutil.copy2(active_evaluation, backup_evaluation)
    shutil.copy2(active_manifest, backup_manifest)
    shutil.copy2(active_mapping, backup_mapping)
    replacements = (
        (candidate_checkpoint, active_checkpoint),
        (candidate_evaluation, active_evaluation),
        (candidate_manifest, active_manifest),
        (candidate_mapping, active_mapping),
    )
    pending_paths = [
        destination.with_name(destination.name + ".pending")
        for _, destination in replacements
    ]
    for (source, _), pending in zip(replacements, pending_paths, strict=True):
        shutil.copy2(source, pending)
    try:
        for (_, destination), pending in zip(
            replacements, pending_paths, strict=True
        ):
            os.replace(pending, destination)
        _request_supabase(
            "POST",
            "/rest/v1/dermavision_model_releases",
            headers={"Prefer": "return=minimal"},
            json_body={
                "model_version": model_version,
                "dataset_version": dataset_version,
                "checkpoint_sha256": report["candidate_sha256"],
                "previous_checkpoint_path": backup_checkpoint.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
                "previous_evaluation_path": (
                    backup_evaluation.relative_to(PROJECT_ROOT).as_posix()
                    if had_active_evaluation
                    else None
                ),
                "previous_training_manifest_path": backup_manifest.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
                "previous_class_mapping_path": backup_mapping.relative_to(
                    PROJECT_ROOT
                ).as_posix(),
                "evaluation": {
                    "strict_single_label_accuracy": report["candidate"][
                        "classification_metrics"
                    ]["strict_single_label_accuracy"],
                    "per_class": report["candidate"]["classification_metrics"][
                        "per_class"
                    ],
                    "checks": report["checks"],
                },
            },
        )
    except Exception:
        backups = (
            (backup_checkpoint, active_checkpoint, True),
            (backup_evaluation, active_evaluation, had_active_evaluation),
            (backup_manifest, active_manifest, True),
            (backup_mapping, active_mapping, True),
        )
        for backup, destination, existed in backups:
            if existed and backup.exists():
                shutil.copy2(backup, destination.with_name(destination.name + ".restore"))
                os.replace(
                    destination.with_name(destination.name + ".restore"),
                    destination,
                )
            elif not existed:
                destination.unlink(missing_ok=True)
        raise
    finally:
        for pending in pending_paths:
            pending.unlink(missing_ok=True)
    print(
        f"Promoted {model_version}; restart the backend to load it. "
        "A previous checkpoint backup was retained."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--candidate-checkpoint", required=True, type=Path)
    parser.add_argument("--candidate-training-manifest", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    report = evaluate_candidate(
        dataset_version=args.dataset_version,
        candidate_checkpoint=args.candidate_checkpoint,
        candidate_training_manifest=args.candidate_training_manifest,
        images=args.images,
        manifest=args.manifest,
    )
    report_path = args.candidate_checkpoint.resolve().parent / "promotion-gate.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"passed": report["passed"], "reasons": report["reasons"]}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)
    if args.promote:
        _promote(args.candidate_checkpoint, args.dataset_version, report)
    else:
        print(f"Gate passed. Review {report_path}; use --promote to activate it.")


if __name__ == "__main__":
    main()
