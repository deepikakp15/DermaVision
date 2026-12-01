import unittest
import uuid
import csv
import tempfile
from unittest.mock import patch
from pathlib import Path

from photo_storage import PhotoStorageError
import training_dataset


PHOTO_ID = uuid.UUID("d5316f15-c973-4c93-971b-0ca8b6494a7a")


class TrainingDatasetTests(unittest.TestCase):
    def test_verified_labels_require_separate_photo_training_opt_in(self):
        with patch.object(
            training_dataset,
            "_find_consented_photo",
            side_effect=ValueError(
                "Photo is missing or has no separate model-development opt-in."
            ),
        ), patch.object(training_dataset, "_request_supabase") as request:
            with self.assertRaisesRegex(ValueError, "no separate model-development opt-in"):
                training_dataset.add_verified_label(
                    PHOTO_ID,
                    "optin-v1",
                    "Redness",
                    "reviewer",
                    "review-record",
                )
        request.assert_not_called()

    def test_predictions_cannot_be_submitted_as_labels(self):
        with patch.object(training_dataset, "_find_consented_photo") as photo:
            with self.assertRaisesRegex(ValueError, "existing category names"):
                training_dataset.add_verified_label(
                    PHOTO_ID,
                    "optin-v1",
                    "model-prediction",
                    "reviewer",
                    "review-record",
                )
        photo.assert_not_called()

    def test_label_creation_stores_only_reviewer_supplied_verification(self):
        with patch.object(
            training_dataset,
            "_find_consented_photo",
            return_value={"training_consent_at": "2026-10-29T00:00:00Z"},
        ), patch.object(training_dataset, "_request_supabase") as request:
            training_dataset.add_verified_label(
                PHOTO_ID,
                "optin-v1",
                "Redness",
                "reviewer-12",
                "verified-review-91",
            )
        stored_label = request.call_args.kwargs["json_body"]
        self.assertEqual(stored_label["photo_id"], str(PHOTO_ID))
        self.assertEqual(stored_label["verified_category_label"], "Redness")
        self.assertNotIn("predictions", stored_label)

    def test_dataset_export_reports_failed_database_insert(self):
        with patch.object(training_dataset, "_existing_dataset", return_value=[]), patch.object(
            training_dataset,
            "_rows",
            return_value=[
                {
                    "photo_id": str(PHOTO_ID),
                    "verified_category_label": "Redness",
                    "verified_by": "reviewer",
                    "verification_reference": "verified",
                }
            ],
        ), patch.object(
            training_dataset,
            "_find_consented_photo",
            return_value={
                "content_type": "image/jpeg",
                "storage_path": f"0123456789abcdef/{PHOTO_ID}.jpg",
                "owner_session_hash": "0123456789abcdef" + "0" * 48,
                "training_consent_at": "2026-10-29T00:00:00Z",
            },
        ), patch.object(
            training_dataset, "_supabase_settings", return_value=("https://p.test", "key", "bucket")
        ), patch.object(
            training_dataset,
            "_request_supabase",
            side_effect=[
                type("Response", (), {"content": b"image"})(),
                PhotoStorageError("metadata insert failed"),
            ],
        ), patch.object(training_dataset, "EXPORT_ROOT") as export_root:
            export_root.__truediv__.return_value = training_dataset.PROJECT_ROOT / "runs" / "temporary-export"
            export_root.resolve.return_value = export_root.__truediv__.return_value.resolve()
            with self.assertRaises(PhotoStorageError):
                training_dataset.export_dataset("optin-v1")

    def test_photo_deletion_revokes_and_removes_versioned_training_copies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export_root = root / "exports"
            run_root = root / "runs"
            version_dir = export_root / "optin-v1"
            (version_dir / "Redness").mkdir(parents=True)
            (version_dir / "Redness" / f"{PHOTO_ID}.jpg").write_bytes(b"private")
            run_dir = run_root / "optin-v1"
            run_dir.mkdir(parents=True)
            (run_dir / "best.pt").write_bytes(b"candidate")
            with (version_dir / "manifest.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=("photo_id", "filename", "category_label")
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "photo_id": str(PHOTO_ID),
                        "filename": f"{PHOTO_ID}.jpg",
                        "category_label": "Redness",
                    }
                )
            with (
                patch.object(training_dataset, "EXPORT_ROOT", export_root),
                patch.object(training_dataset, "RUN_ROOT", run_root),
                patch.object(training_dataset, "_rows", return_value=[]),
                patch.object(training_dataset, "_request_supabase") as request,
            ):
                result = training_dataset.purge_photo_exports(PHOTO_ID)

            self.assertEqual(result["dataset_versions"], ["optin-v1"])
            self.assertFalse(version_dir.exists())
            self.assertFalse(run_dir.exists())
            self.assertEqual(request.call_count, 2)


if __name__ == "__main__":
    unittest.main()
