#!/usr/bin/env python3
"""Manage separately consented, human-verified photo datasets on the backend."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from photo_storage import (
    IMAGE_FORMATS,
    PhotoStorageError,
    _metadata_rows,
    _request_supabase,
    _storage_object_path,
    _supabase_settings,
)

PROJECT_ROOT = Path(__file__).resolve().parent
EXPORT_ROOT = PROJECT_ROOT / "runs" / "optin_training_datasets"
RUN_ROOT = PROJECT_ROOT / "runs" / "optin_training_runs"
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
VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _validate_version(version: str) -> str:
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError("Dataset version must be a short alphanumeric identifier.")
    return version


def _rows(path: str, params: dict[str, str]) -> list[dict[str, object]]:
    try:
        return _metadata_rows(_request_supabase("GET", path, params=params))
    except PhotoStorageError as exc:
        raise RuntimeError("Supabase dataset metadata is unavailable.") from exc


def _find_consented_photo(photo_id: uuid.UUID) -> dict[str, object]:
    rows = _rows(
        "/rest/v1/dermavision_photos",
        {
            "select": "id,owner_session_hash,storage_path,content_type,training_consent_at",
            "id": f"eq.{photo_id}",
            "training_consent_at": "not.is.null",
        },
    )
    if not rows or rows[0].get("training_consent_at") is None:
        raise ValueError("Photo is missing or has no separate model-development opt-in.")
    return rows[0]


def add_verified_label(
    photo_id: uuid.UUID,
    dataset_version: str,
    label: str,
    verified_by: str,
    verification_reference: str,
) -> None:
    _validate_version(dataset_version)
    if label not in SUPPORTED_LABELS:
        raise ValueError("Label must match one of the model's existing category names.")
    if not verified_by.strip() or not verification_reference.strip():
        raise ValueError("A reviewer and independent verification reference are required.")
    _find_consented_photo(photo_id)
    try:
        _request_supabase(
            "POST",
            "/rest/v1/dermavision_verified_labels",
            headers={"Prefer": "return=minimal"},
            json_body={
                "photo_id": str(photo_id),
                "dataset_version": dataset_version,
                "verified_category_label": label,
                "verified_by": verified_by.strip(),
                "verification_reference": verification_reference.strip(),
            },
        )
    except PhotoStorageError as exc:
        raise RuntimeError(
            "Verified label could not be recorded; check the migration and duplicate label entries."
        ) from exc


def _existing_dataset(version: str) -> list[dict[str, object]]:
    return _rows(
        "/rest/v1/dermavision_training_datasets",
        {
            "select": "dataset_version,revoked_at",
            "dataset_version": f"eq.{version}",
        },
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_dataset(dataset_version: str) -> dict[str, object]:
    version = _validate_version(dataset_version)
    if _existing_dataset(version):
        raise ValueError("Dataset version already exists; choose a new immutable version.")
    labels = _rows(
        "/rest/v1/dermavision_verified_labels",
        {
            "select": "photo_id,verified_category_label,verified_by,verification_reference",
            "dataset_version": f"eq.{version}",
            "order": "created_at.asc",
        },
    )
    if not labels:
        raise ValueError("No independently verified, opted-in photos exist for this version.")

    export_dir = EXPORT_ROOT / version
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    if export_dir.exists():
        raise FileExistsError("The versioned export directory already exists.")
    export_dir.mkdir()
    _, _, bucket = _supabase_settings()
    manifest_path = export_dir / "manifest.csv"
    fields = (
        "filename",
        "photo_id",
        "category_label",
        "verified_by",
        "verification_reference",
        "training_consent_at",
        "sha256",
    )
    manifest_rows: list[dict[str, str]] = []
    try:
        for label_row in labels:
            photo_id = uuid.UUID(str(label_row["photo_id"]))
            photo = _find_consented_photo(photo_id)
            content_type = photo.get("content_type")
            storage_path = photo.get("storage_path")
            owner_hash = photo.get("owner_session_hash")
            if (
                content_type not in IMAGE_FORMATS
                or not isinstance(storage_path, str)
                or not isinstance(owner_hash, str)
            ):
                raise ValueError("Consented photo metadata is invalid.")
            image_response = _request_supabase(
                "GET", _storage_object_path(bucket, storage_path)
            )
            extension = IMAGE_FORMATS[content_type][1]
            filename = f"{owner_hash[:16]}_{photo_id}.{extension}"
            class_dir = export_dir / str(label_row["verified_category_label"])
            class_dir.mkdir(exist_ok=True)
            image_path = class_dir / filename
            image_path.write_bytes(image_response.content)
            manifest_rows.append(
                {
                    "filename": filename,
                    "photo_id": str(photo_id),
                    "category_label": str(label_row["verified_category_label"]),
                    "verified_by": str(label_row["verified_by"]),
                    "verification_reference": str(label_row["verification_reference"]),
                    "training_consent_at": str(photo["training_consent_at"]),
                    "sha256": hashlib.sha256(image_response.content).hexdigest(),
                }
            )
        with manifest_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(manifest_rows)
        manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        dataset_info: dict[str, object] = {
            "dataset_version": version,
            "manifest_sha256": manifest_digest,
            "image_count": len(manifest_rows),
        }
        manifest_json = export_dir / "dataset-version.json"
        manifest_json.write_text(
            json.dumps(
                {
                    **dataset_info,
                    "exported_at": datetime.now(timezone.utc).isoformat(),
                    "split_policy": (
                        "Existing train_pigmentation_pipeline.py grouped split; "
                        "opt-in owner hash prefixes keep one browser session in one split."
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _request_supabase(
            "POST",
            "/rest/v1/dermavision_training_datasets",
            headers={"Prefer": "return=minimal"},
            json_body=dataset_info,
        )
        return {**dataset_info, "export_dir": str(export_dir)}
    except Exception:
        shutil.rmtree(export_dir)
        raise


def purge_photo_exports(photo_id: uuid.UUID) -> dict[str, object]:
    affected_versions: set[str] = set()
    if not EXPORT_ROOT.is_dir():
        return {"purged": True, "dataset_versions": [], "restart_required": False}

    for manifest_path in EXPORT_ROOT.glob("*/manifest.csv"):
        version_dir = manifest_path.parent.resolve()
        if version_dir.parent != EXPORT_ROOT.resolve():
            continue
        with manifest_path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        if any(row.get("photo_id") == str(photo_id) for row in rows):
            affected_versions.add(version_dir.name)

    revoked_at = datetime.now(timezone.utc).isoformat()
    restart_required = False
    for dataset_version in sorted(affected_versions):
        _request_supabase(
            "PATCH",
            "/rest/v1/dermavision_training_datasets",
            params={"dataset_version": f"eq.{dataset_version}"},
            headers={"Prefer": "return=minimal"},
            json_body={"revoked_at": revoked_at},
        )
        _request_supabase(
            "PATCH",
            "/rest/v1/dermavision_model_releases",
            params={"dataset_version": f"eq.{dataset_version}"},
            headers={"Prefer": "return=minimal"},
            json_body={"withdrawn_at": revoked_at},
        )
        releases = _rows(
            "/rest/v1/dermavision_model_releases",
            {
                "select": "checkpoint_sha256,previous_checkpoint_path,previous_evaluation_path,previous_training_manifest_path,previous_class_mapping_path",
                "dataset_version": f"eq.{dataset_version}",
            },
        )
        from pigmentation_inference import DEFAULT_CHECKPOINT

        active_checkpoint = DEFAULT_CHECKPOINT.resolve()
        active_evaluation = active_checkpoint.with_name("evaluation_report.json")
        active_manifest = active_checkpoint.with_name("manifest.csv")
        active_mapping = active_checkpoint.with_name("class_mapping.json")
        for release in releases:
            if (
                not active_checkpoint.is_file()
                or _file_sha256(active_checkpoint) != release.get("checkpoint_sha256")
            ):
                continue
            archive_root = (PROJECT_ROOT / "runs" / "model_release_archive").resolve()
            backups = (
                (
                    release.get("previous_checkpoint_path"),
                    active_checkpoint,
                    True,
                ),
                (
                    release.get("previous_training_manifest_path"),
                    active_manifest,
                    True,
                ),
                (
                    release.get("previous_class_mapping_path"),
                    active_mapping,
                    True,
                ),
                (
                    release.get("previous_evaluation_path"),
                    active_evaluation,
                    release.get("previous_evaluation_path") is not None,
                ),
            )
            resolved_backups: list[tuple[Path | None, Path, bool]] = []
            for relative_path, destination, required in backups:
                backup = (
                    (PROJECT_ROOT / str(relative_path)).resolve()
                    if relative_path
                    else None
                )
                if required and (
                    backup is None
                    or archive_root not in backup.parents
                    or not backup.is_file()
                ):
                    raise RuntimeError(
                        "A withdrawn model backup is unavailable; manual rollback is required."
                    )
                resolved_backups.append((backup, destination, required))
            for backup, destination, existed in resolved_backups:
                if backup is not None and existed:
                    restore_path = destination.with_name(destination.name + ".restore")
                    shutil.copy2(backup, restore_path)
                    os.replace(restore_path, destination)
                elif not existed:
                    destination.unlink(missing_ok=True)
            restart_required = True
        export_dir = (EXPORT_ROOT / dataset_version).resolve()
        if export_dir.parent != EXPORT_ROOT.resolve():
            raise ValueError("Dataset export path is outside the configured export directory.")
        if export_dir.is_dir():
            shutil.rmtree(export_dir)
        run_dir = (RUN_ROOT / dataset_version).resolve()
        if run_dir.parent != RUN_ROOT.resolve():
            raise ValueError("Training run path is outside the configured run directory.")
        if run_dir.is_dir():
            shutil.rmtree(run_dir)

    return {
        "purged": True,
        "dataset_versions": sorted(affected_versions),
        "restart_required": restart_required,
        "notice": "Restart the backend after any active-model rollback.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    label_parser = commands.add_parser("add-label")
    label_parser.add_argument("--photo-id", required=True, type=uuid.UUID)
    label_parser.add_argument("--dataset-version", required=True)
    label_parser.add_argument("--label", required=True, choices=SUPPORTED_LABELS)
    label_parser.add_argument("--verified-by", required=True)
    label_parser.add_argument("--verification-reference", required=True)

    export_parser = commands.add_parser("export")
    export_parser.add_argument("--dataset-version", required=True)

    purge_parser = commands.add_parser("purge-photo")
    purge_parser.add_argument("--photo-id", required=True, type=uuid.UUID)

    args = parser.parse_args()
    if args.command == "add-label":
        add_verified_label(
            args.photo_id,
            args.dataset_version,
            args.label,
            args.verified_by,
            args.verification_reference,
        )
        print("Verified label recorded for an opted-in photo.")
    elif args.command == "export":
        print(json.dumps(export_dataset(args.dataset_version), indent=2))
    elif args.command == "purge-photo":
        print(json.dumps(purge_photo_exports(args.photo_id), indent=2))


if __name__ == "__main__":
    main()
