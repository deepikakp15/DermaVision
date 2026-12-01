import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageOps

from pigmentation_inference import (
    FEATURE_CAM_CLASSES,
    class_attention_maps,
    build_model,
    inference_transform,
    load_checkpoint,
    predict_category,
    restore_attention_to_source,
)
from train_pigmentation_pipeline import (
    inference_transform as training_inference_transform,
    _find_duplicate_groups,
    _metrics_from_confusion,
    _read_manifest,
    _source_group,
    scan_dataset,
    _split_class_groups,
)


class PigmentationPipelineTests(unittest.TestCase):
    def test_opted_in_photos_from_one_session_share_a_split_group(self):
        first = Path(
            "0123456789abcdef_11111111-2222-4333-8444-555555555555.jpg"
        )
        second = Path(
            "0123456789abcdef_aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee.webp"
        )
        other_session = Path(
            "fedcba9876543210_11111111-2222-4333-8444-555555555555.jpg"
        )

        self.assertEqual(_source_group(first), _source_group(second))
        self.assertNotEqual(_source_group(first), _source_group(other_session))

    def test_split_keeps_duplicate_groups_together_and_reproducible(self):
        groups = [
            [
                {"label": "pigmentation", "path": f"image-{i}-{j}"}
                for j in range(size)
            ]
            for i, size in enumerate([3, 2, 2, 1, 1, 1, 1, 1, 1])
        ]
        first = _split_class_groups(groups, 23)
        second = _split_class_groups(groups, 23)
        self.assertEqual(
            {
                name: sorted(row["path"] for row in rows)
                for name, rows in first.items()
            },
            {
                name: sorted(row["path"] for row in rows)
                for name, rows in second.items()
            },
        )
        split_for_group = {}
        for split_name, rows in first.items():
            for row in rows:
                group_id = row["path"].split("-")[1]
                previous_split = split_for_group.setdefault(group_id, split_name)
                self.assertEqual(previous_split, split_name)
        self.assertTrue(all(first[name] for name in ("train", "validation", "test")))

    def test_exact_and_near_duplicate_components_connect(self):
        records = [
            {"label": "pigmentation", "source_group": "", "sha256": "same", "phash": 0},
            {"label": "pigmentation", "source_group": "", "sha256": "same-copy", "phash": 0},
            {"label": "pigmentation", "source_group": "", "sha256": "near", "phash": 1},
            {"label": "dark spots", "source_group": "", "sha256": "other", "phash": (1 << 63) - 1},
        ]
        groups = _find_duplicate_groups(records, max_hamming_distance=2)
        normalized = {frozenset(group) for group in groups}
        self.assertIn(frozenset({0, 1, 2}), normalized)
        self.assertIn(frozenset({3}), normalized)

    def test_metrics_include_named_pigmentation_and_dark_spots(self):
        labels = ["dark spots", "pigmentation"]
        metrics = _metrics_from_confusion(
            np.asarray([[8, 2], [3, 7]], dtype=np.int64),
            labels,
            loss=8.0,
        )
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], 0.7492, places=3)
        self.assertEqual(metrics["per_class"]["pigmentation"]["support"], 10)
        self.assertEqual(metrics["per_class"]["dark spots"]["support"], 10)

    def test_model_and_inference_preprocessing_shapes(self):
        model = build_model(class_count=8)
        logits = model(torch.zeros((1, 3, 224, 224)))
        self.assertEqual(tuple(logits.shape), (1, 8))
        self.assertEqual(
            tuple(inference_transform()(Image.new("RGB", (400, 200))).shape),
            (3, 224, 224),
        )

    def test_category_scores_use_checkpoint_label_order_and_single_label_softmax(self):
        class FixedLogitModel(torch.nn.Module):
            def forward(self, value):
                return value.new_tensor([[0.0, 2.0, 1.0]])

        predictions = predict_category(
            Image.new("RGB", (320, 240), (140, 110, 100)),
            FixedLogitModel(),
            ["Redness", "wrinkles", "dark spots"],
        )

        self.assertEqual(predictions[0]["category"], "wrinkles")
        self.assertEqual(set(predictions[0]), {"category", "probability"})
        self.assertAlmostEqual(
            sum(row["probability"] for row in predictions), 1.0, places=3
        )
        self.assertGreater(predictions[1]["probability"], 0.0)

    def test_category_scores_keep_small_nonzero_softmax_probabilities(self):
        class SaturatedLogitModel(torch.nn.Module):
            def forward(self, value):
                return value.new_tensor([[0.0, 15.0, -4.0]])

        labels = ["Redness", "wrinkles", "dark spots"]
        predictions = predict_category(
            Image.new("RGB", (320, 240), (140, 110, 100)),
            SaturatedLogitModel(),
            labels,
        )
        scores = {row["category"]: row["probability"] for row in predictions}

        self.assertEqual(predictions[0]["category"], "wrinkles")
        self.assertLess(scores["wrinkles"], 1.0)
        self.assertGreater(scores["dark spots"], 0.0)
        self.assertLess(scores["dark spots"], 1e-6)
        self.assertAlmostEqual(sum(scores.values()), 1.0)

    def test_category_softmax_uses_sufficient_precision_for_small_scores(self):
        class WideLogitModel(torch.nn.Module):
            def forward(self, value):
                return value.new_tensor([[0.0, 100.0, -10.0]])

        predictions = predict_category(
            Image.new("RGB", (320, 240), (140, 110, 100)),
            WideLogitModel(),
            ["Redness", "wrinkles", "dark spots"],
        )
        scores = {row["category"]: row["probability"] for row in predictions}

        self.assertEqual(predictions[0]["category"], "wrinkles")
        self.assertGreater(scores["wrinkles"], 0.9999)
        self.assertAlmostEqual(sum(scores.values()), 1.0)
        self.assertGreater(scores["dark spots"], 0.0)
        self.assertAlmostEqual(scores["dark spots"], 1.6889e-48, delta=1e-51)
        self.assertEqual(scores["wrinkles"], 1.0)

    def test_category_scores_reject_invalid_model_outputs_and_mappings(self):
        class InvalidModel(torch.nn.Module):
            def __init__(self, logits):
                super().__init__()
                self.logits = logits

            def forward(self, value):
                return self.logits.to(value.device)

        image = Image.new("RGB", (320, 240), (140, 110, 100))
        labels = ["Redness", "wrinkles", "dark spots"]
        invalid_outputs = (
            torch.tensor([[0.0, float("nan"), 1.0]]),
            torch.tensor([[0.0, float("inf"), 1.0]]),
            torch.tensor([[0.0, 1.0]]),
            torch.tensor([0.0, 1.0, 2.0]),
        )
        for logits in invalid_outputs:
            with self.subTest(logits=logits):
                with self.assertRaises(ValueError):
                    predict_category(image, InvalidModel(logits), labels)

        with self.assertRaisesRegex(ValueError, "unique"):
            predict_category(image, torch.nn.Identity(), ["wrinkles", "wrinkles"])

    def test_active_checkpoint_mapping_and_eval_preprocessing_match_training(self):
        root = Path(__file__).resolve().parents[1]
        _, labels, checkpoint = load_checkpoint(
            root / "runs/pigmentation_training/best.pt"
        )
        mapping = json.loads(
            (root / "runs/pigmentation_training/class_mapping.json").read_text()
        )
        image = Image.new("RGB", (511, 327), (123, 67, 201))

        self.assertEqual(labels, mapping["classes"])
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(
            mapping["class_to_id"],
            {label: index for index, label in enumerate(labels)},
        )
        self.assertEqual(checkpoint["labels"], labels)
        self.assertEqual(mapping["class_to_id"]["wrinkles"], 7)
        torch.testing.assert_close(
            inference_transform()(image),
            training_inference_transform()(image),
        )

    def test_checkpoint_loader_rejects_mismatched_output_index_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "mismatched.pt"
            checkpoint_path.touch()
            checkpoint = {
                "labels": ["wrinkles", "dark spots"],
                "class_mapping": {
                    "classes": ["dark spots", "wrinkles"],
                    "class_to_id": {"dark spots": 0, "wrinkles": 1},
                },
            }
            with patch(
                "pigmentation_inference.torch.load",
                return_value=checkpoint,
            ):
                with self.assertRaisesRegex(ValueError, "output-index mapping"):
                    load_checkpoint(checkpoint_path)

    def test_gradcam_uses_actual_checkpoint_for_each_feature_and_gates_absence(self):
        root = Path(__file__).resolve().parents[1]
        model, labels, _ = load_checkpoint(root / "runs/pigmentation_training/best.pt")
        self.assertTrue(set(FEATURE_CAM_CLASSES).issubset(labels))
        checkpoint = torch.load(
            root / "runs/pigmentation_training/best.pt", map_location="cpu", weights_only=True
        )
        self.assertEqual(checkpoint["image_size"], 224)
        self.assertEqual(tuple(checkpoint["mean"]), (0.485, 0.456, 0.406))
        self.assertEqual(tuple(checkpoint["std"]), (0.229, 0.224, 0.225))
        prediction_rows = json.loads(
            (root / "runs/pigmentation_training/test_predictions.json").read_text()
        )
        for target in FEATURE_CAM_CLASSES:
            target_index = labels.index(target)
            candidates = [
                row
                for row in prediction_rows
                if row["label"] == target and row["predicted_label"] == target
            ]
            sample = Path(
                max(candidates, key=lambda row: row["probabilities"][target_index])["path"]
            )
            with Image.open(sample) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            maps, states = class_attention_maps(model, labels, image)
            self.assertGreaterEqual(states[target]["score"], 0.95)
            if states[target]["status"] == "approximate_attention":
                self.assertEqual(set(maps), {target})
                self.assertEqual(maps[target].shape, (224, 224))
            else:
                self.assertEqual(states[target]["status"], "diffuse_attention")
                self.assertNotIn(target, maps)

        unrelated_rows = [
            row
            for row in prediction_rows
            if row["label"] == "inflammatory acne"
            and row["predicted_label"] == "inflammatory acne"
        ]
        unrelated = Path(
            max(unrelated_rows, key=lambda row: max(row["probabilities"]))["path"]
        )
        with Image.open(unrelated) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        low_maps, low_states = class_attention_maps(model, labels, image)
        self.assertEqual(low_maps, {})
        self.assertTrue(all(not state["available"] for state in low_states.values()))

    def test_missing_checkpoint_class_is_reported_independently(self):
        model = build_model(class_count=2)
        image = Image.new("RGB", (256, 256), (140, 110, 100))
        maps, states = class_attention_maps(model, ["wrinkles", "other"], image)
        self.assertNotIn("pores", maps)
        self.assertEqual(states["pores"]["status"], "unsupported_class")
        self.assertFalse(states["pores"]["available"])

    def test_missing_checkpoint_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_checkpoint(Path(directory) / "missing.pt")

    def test_diffuse_gradcam_is_rejected_before_normalization_display(self):
        class UniformAttentionModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = torch.nn.Sequential(torch.nn.Conv2d(3, 1, 1))
                torch.nn.init.zeros_(self.features[0].weight)
                torch.nn.init.ones_(self.features[0].bias)

            def forward(self, value):
                pooled = self.features(value).mean((2, 3))
                return torch.cat((pooled * 100, torch.zeros_like(pooled).repeat(1, 7)), dim=1)

        labels = ["wrinkles", "other1", "other2", "other3", "other4", "other5", "other6", "other7"]
        maps, states = class_attention_maps(
            UniformAttentionModel(), labels, Image.new("RGB", (256, 256), "white")
        )
        self.assertNotIn("wrinkles", maps)
        self.assertEqual(states["wrinkles"]["status"], "diffuse_attention")

    def test_attention_inverse_crop_restores_source_coordinates(self):
        attention = np.zeros((224, 224), dtype=np.float32)
        attention[112, 112] = 1.0

        restored = restore_attention_to_source(attention, (448, 224))

        self.assertEqual(restored.shape, (224, 448))
        self.assertTrue(np.isfinite(restored).all())
        self.assertGreater(float(restored[112, 224]), 0.8)
        self.assertEqual(float(restored.min()), 0.0)

    def test_manifest_rejects_duplicate_group_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for index, split in enumerate(("train", "validation", "test")):
                image_path = root / f"{index}.jpg"
                image_path.write_bytes(f"image-{index}".encode())
                records.append(
                    {
                        "path": str(image_path),
                        "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                        "class_id": 0,
                        "label": "pigmentation",
                        "phash": "0000000000000000",
                        "split": split,
                        "duplicate_group_id": (
                            "shared" if index < 2 else "test-only"
                        ),
                    }
                )
            manifest = root / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
            with self.assertRaisesRegex(ValueError, "leaks across prepared splits"):
                _read_manifest(manifest, ["pigmentation"])

    def test_dataset_scan_distinguishes_metadata_from_unsupported_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label in ("pigmentation", "dark spots"):
                class_dir = root / label
                class_dir.mkdir()
                Image.new("RGB", (32, 32), color="beige").save(
                    class_dir / "sample.jpg"
                )
            (root / ".DS_Store").write_bytes(b"metadata")
            (root / "pigmentation" / "labels.csv").write_text(
                "filename,label\nsample.jpg,pigmentation\n"
            )
            (root / "dark spots" / "desktop.ini").write_text("metadata")
            _, _, report = scan_dataset(root)
            unsupported_paths = {
                item["path"] for item in report["unsupported_files"]
            }
            self.assertEqual(
                unsupported_paths,
                {".DS_Store", "dark spots/desktop.ini"},
            )
            self.assertEqual(len(report["csv_metadata"]), 1)
            self.assertEqual(
                report["csv_metadata"][0]["matched_image_filenames"], 1
            )


if __name__ == "__main__":
    unittest.main()
