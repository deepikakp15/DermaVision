import unittest
import hashlib
import tempfile
from pathlib import Path
from unittest.mock import patch

from photo_storage import PhotoStorageError
from promote_feature_model import _performance_gate, _promote


def report(accuracy, f1):
    return {
        "meets_minimum_successful_images": True,
        "processing": {"failed": 0, "succeeded": 30},
        "classification_metrics": {
            "strict_single_label_samples": 30,
            "strict_single_label_accuracy": accuracy,
            "per_class": {
                "Redness": {"support": 15, "f1": f1},
                "pigmentation": {"support": 15, "f1": f1},
            },
        },
    }


class ModelReleaseGateTests(unittest.TestCase):
    def _promotion_fixture(self, root):
        active = root / "runs" / "active" / "best.pt"
        candidate = root / "runs" / "candidate" / "best.pt"
        active.parent.mkdir(parents=True)
        candidate.parent.mkdir(parents=True)
        active.write_bytes(b"active-checkpoint")
        candidate.write_bytes(b"candidate-checkpoint")
        for directory, prefix in ((active.parent, "active"), (candidate.parent, "candidate")):
            (directory / "evaluation_report.json").write_text(prefix + "-report")
            (directory / "manifest.csv").write_text(prefix + "-manifest")
            (directory / "class_mapping.json").write_text(prefix + "-mapping")
        result = {
            "passed": True,
            "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
            "checks": {"minimum_successful_images": 25},
            "candidate": {
                "classification_metrics": {
                    "strict_single_label_accuracy": 0.8,
                    "per_class": {"Redness": {"f1": 0.8}},
                }
            },
        }
        return active, candidate, result

    def test_promotion_atomically_updates_model_and_training_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            active, candidate, result = self._promotion_fixture(root)
            with (
                patch("promote_feature_model.DEFAULT_CHECKPOINT", active),
                patch("promote_feature_model.PROJECT_ROOT", root),
                patch(
                    "promote_feature_model.RELEASE_ARCHIVE",
                    root / "runs" / "model_release_archive",
                ),
                patch("promote_feature_model._request_supabase") as request,
            ):
                _promote(candidate, "optin-v1", result)

            self.assertEqual(active.read_bytes(), candidate.read_bytes())
            self.assertEqual(
                active.with_name("manifest.csv").read_text(),
                (candidate.parent / "manifest.csv").read_text(),
            )
            stored = request.call_args.kwargs["json_body"]
            self.assertEqual(stored["dataset_version"], "optin-v1")
            self.assertTrue(
                (root / stored["previous_checkpoint_path"]).is_file()
            )

    def test_database_release_failure_restores_every_active_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            active, candidate, result = self._promotion_fixture(root)
            with (
                patch("promote_feature_model.DEFAULT_CHECKPOINT", active),
                patch("promote_feature_model.PROJECT_ROOT", root),
                patch(
                    "promote_feature_model.RELEASE_ARCHIVE",
                    root / "runs" / "model_release_archive",
                ),
                patch(
                    "promote_feature_model._request_supabase",
                    side_effect=PhotoStorageError("database unavailable"),
                ),
            ):
                with self.assertRaises(PhotoStorageError):
                    _promote(candidate, "optin-v1", result)

            self.assertEqual(active.read_bytes(), b"active-checkpoint")
            self.assertEqual(
                active.with_name("evaluation_report.json").read_text(),
                "active-report",
            )
            self.assertEqual(
                active.with_name("manifest.csv").read_text(), "active-manifest"
            )
            self.assertEqual(
                active.with_name("class_mapping.json").read_text(), "active-mapping"
            )

    def test_candidate_passes_when_accuracy_and_class_f1_are_preserved(self):
        passed, reasons = _performance_gate(report(0.8, 0.75), report(0.8, 0.74))

        self.assertTrue(passed)
        self.assertEqual(reasons, [])

    def test_candidate_fails_if_accuracy_regresses(self):
        passed, reasons = _performance_gate(report(0.8, 0.75), report(0.79, 0.75))

        self.assertFalse(passed)
        self.assertTrue(any("accuracy" in reason for reason in reasons))

    def test_candidate_fails_if_a_class_f1_regresses_beyond_tolerance(self):
        passed, reasons = _performance_gate(report(0.8, 0.75), report(0.8, 0.72))

        self.assertFalse(passed)
        self.assertTrue(any("per-class F1" in reason for reason in reasons))

    def test_candidate_fails_when_held_out_evaluation_is_incomplete(self):
        incomplete = report(0.8, 0.75)
        incomplete["processing"]["failed"] = 1
        passed, reasons = _performance_gate(report(0.8, 0.75), incomplete)

        self.assertFalse(passed)
        self.assertTrue(any("held-out evaluation" in reason for reason in reasons))


if __name__ == "__main__":
    unittest.main()
