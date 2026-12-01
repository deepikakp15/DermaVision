import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from torch import nn

from evaluate_skin_classifier import (
    SUPPORTED_LABELS,
    evaluate_external_dataset,
)
from train_pigmentation_pipeline import _perceptual_hash


class ExternalClassifierEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.images_directory = self.root / "external-images"
        self.images_directory.mkdir()
        self.manifest_path = self.root / "external.csv"
        self.training_manifest = self.root / "training.csv"
        self.records = []
        rng = np.random.default_rng(173)

        for index in range(25):
            filename = f"image-{index:02}.png"
            pixels = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            pixels[0, 0] = (index, 0, 0)
            pixels[1, 0] = (0, 1 if index == 1 else 0, 2 if index == 2 else 0)
            image_path = self.images_directory / filename
            Image.fromarray(pixels).save(image_path)

            category_index = index % len(SUPPORTED_LABELS)
            record = {
                "filename": filename,
                "source": "synthetic-test-fixture",
                "rights_basis": "generated test pixels",
                "rights_reference": "test-fixture-only",
                "rights_verified": "true",
                **{
                    label: "1" if category_index == label_index else "0"
                    for label_index, label in enumerate(SUPPORTED_LABELS)
                },
                "skin_tone_group": "not-applicable",
                "lighting": "synthetic",
                "view_angle": "synthetic",
                "image_quality": "synthetic",
            }
            self.records.append(record)

        self._write_external_manifest(self.records)
        self._write_training_manifest()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _write_external_manifest(self, records):
        fields = [
            "filename",
            "source",
            "rights_basis",
            "rights_reference",
            "rights_verified",
            *SUPPORTED_LABELS,
            "skin_tone_group",
            "lighting",
            "view_angle",
            "image_quality",
        ]
        with self.manifest_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)

    def _write_training_manifest(self, fingerprints=None):
        fingerprints = fingerprints or [
            ("train", "0" * 64, "0000000000000000"),
            ("validation", "1" * 64, "0000000000000000"),
            ("test", "2" * 64, "0000000000000000"),
        ]
        with self.training_manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=("split", "sha256", "phash"),
            )
            writer.writeheader()
            writer.writerows(
                {
                    "split": split,
                    "sha256": digest,
                    "phash": perceptual_hash,
                }
                for split, digest, perceptual_hash in fingerprints
            )

    @staticmethod
    def _face_detector(image):
        if image.getpixel((0, 1))[1] == 1:
            return []
        return [[0.0, 0.0, 0.0]]

    @staticmethod
    def _predictor(image, _model, labels):
        marker = image.getpixel((0, 1))[2]
        if marker == 2:
            raise RuntimeError("synthetic inference failure")
        category = labels[image.getpixel((0, 0))[0] % len(labels)]
        return [
            {
                "category": label,
                "probability": 0.65 if label == category else 0.05,
            }
            for label in labels
        ]

    def _evaluate(self):
        return evaluate_external_dataset(
            self.images_directory,
            self.manifest_path,
            training_manifest=self.training_manifest,
            model=nn.Identity(),
            labels=list(SUPPORTED_LABELS),
            face_detector=self._face_detector,
            predictor=self._predictor,
        )

    def test_reports_processing_failures_separately_from_metrics(self):
        (self.images_directory / "image-24.png").write_bytes(b"not an image")

        report = self._evaluate()

        self.assertEqual(report["input_images"], 25)
        self.assertEqual(report["processing"]["succeeded"], 22)
        self.assertEqual(report["processing"]["failed"], 3)
        self.assertEqual(report["processing"]["image_decode_failures"], 1)
        self.assertEqual(report["processing"]["face_detection_failures"], 1)
        self.assertEqual(report["processing"]["inference_failures"], 1)
        self.assertEqual(
            report["classification_metrics"]["strict_single_label_samples"],
            22,
        )
        self.assertEqual(
            report["classification_metrics"]["strict_single_label_accuracy"],
            1.0,
        )
        for metrics in report["classification_metrics"]["per_class"].values():
            self.assertEqual(metrics["status"], "measured")
            self.assertEqual(metrics["precision"], 1.0)
            self.assertEqual(metrics["recall"], 1.0)
            self.assertEqual(metrics["f1"], 1.0)

    def test_unknown_labels_are_excluded_from_metrics(self):
        for record in self.records:
            for label in SUPPORTED_LABELS:
                record[label] = "unknown"
        self._write_external_manifest(self.records)

        report = self._evaluate()

        self.assertIsNone(
            report["classification_metrics"]["strict_single_label_confusion_matrix"]
        )
        self.assertIsNone(
            report["classification_metrics"]["strict_single_label_accuracy"]
        )
        self.assertTrue(
            all(
                values["status"]
                == "insufficient_labeled_positives_and_negatives"
                and values["known_labels"] == 0
                for values in report["classification_metrics"]["per_class"].values()
            )
        )

    def test_rights_must_be_explicitly_verified(self):
        self.records[0]["rights_verified"] = "false"
        self._write_external_manifest(self.records)

        with self.assertRaisesRegex(ValueError, "rights_verified=true"):
            self._evaluate()

    def test_rejects_exact_training_overlap_and_duplicate_external_images(self):
        image_path = self.images_directory / "image-00.png"
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        self._write_training_manifest(
            [
                ("train", digest, "0000000000000000"),
                ("validation", "1" * 64, "0000000000000000"),
                ("test", "2" * 64, "0000000000000000"),
            ]
        )
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self._evaluate()

        self._write_training_manifest()
        duplicate = self.images_directory / "image-01.png"
        duplicate.write_bytes(image_path.read_bytes())
        with self.assertRaisesRegex(ValueError, "distinct by content"):
            self._evaluate()

    def test_rejects_perceptual_near_duplicate_of_training_image(self):
        with Image.open(self.images_directory / "image-00.png") as image:
            perceptual_hash = _perceptual_hash(image)
        self._write_training_manifest(
            [
                ("train", "0" * 64, f"{perceptual_hash:016x}"),
                ("validation", "1" * 64, "0000000000000000"),
                ("test", "2" * 64, "0000000000000000"),
            ]
        )

        with self.assertRaisesRegex(ValueError, "near-duplicate"):
            self._evaluate()

    def test_requires_at_least_25_distinct_manifest_images(self):
        self._write_external_manifest(self.records[:24])

        with self.assertRaisesRegex(ValueError, "At least 25"):
            self._evaluate()


if __name__ == "__main__":
    unittest.main()
