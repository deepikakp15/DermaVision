from __future__ import annotations

import json
from io import BytesIO
import inspect
from pathlib import Path
import tempfile
import unittest
from PIL import ImageEnhance
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from PIL import Image

import main
from acne_detector import AcneDetector
from main import _acne_marker_uv_texture
from prepare_acne_dataset import (
    pixel_box_to_yolo,
    prepare_dataset,
    prepare_hf_dataset,
    resplit_prepared_dataset,
    validate_hf_record,
    validate_label_file,
    validate_prepared_dataset,
)


class FakeTensor:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def detach(self) -> "FakeTensor":
        return self

    def cpu(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.value


class FakeModel:
    names = {0: "acne_lesion"}

    def __init__(self) -> None:
        self.predict_args: dict[str, object] = {}

    def predict(self, **kwargs: object) -> list[object]:
        self.predict_args = kwargs
        boxes = FakeBoxes(
            np.asarray([[10, 20, 30, 40], [60, 5, 80, 25]], dtype=float),
            np.asarray([0.91, 0.75], dtype=float),
            np.asarray([0, 0], dtype=float),
        )
        return [SimpleNamespace(boxes=boxes)]


class FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = FakeTensor(xyxy)
        self.conf = FakeTensor(conf)
        self.cls = FakeTensor(cls)

    def __len__(self) -> int:
        return len(self.xyxy.value)


class AcneDetectorTests(unittest.TestCase):
    def test_detector_default_confidence_uses_validation_operating_point(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "acne.pt"
            checkpoint.touch()
            model = FakeModel()
            detector = AcneDetector(str(checkpoint))
            detector.initialize(yolo_factory=lambda _: model)

            self.assertEqual(detector.capability()["default_confidence"], 0.15)
            detector.predict(Image.new("RGB", (100, 100)))

        self.assertEqual(model.predict_args["conf"], 0.15)

    def test_detection_endpoint_uses_detector_default_confidence(self):
        confidence = inspect.signature(main.acne_detections_endpoint).parameters[
            "confidence"
        ].default

        self.assertEqual(confidence.default, 0.15)

    def test_project_local_trained_checkpoint_is_default_when_present(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "best.pt"
            checkpoint.touch()
            with (
                patch.dict("os.environ", {}, clear=True),
                patch("acne_detector.DEFAULT_CHECKPOINT_PATH", checkpoint),
            ):
                detector = AcneDetector()

        self.assertEqual(detector.checkpoint_path, str(checkpoint))

    def test_detector_stays_unavailable_without_checkpoint(self):
        detector = AcneDetector(checkpoint_path="")

        detector.initialize(yolo_factory=lambda _: self.fail("Must not load implicit weights"))

        capability = detector.capability()
        self.assertFalse(capability["available"])
        self.assertEqual(capability["status"], "unavailable")
        self.assertIn("not configured", capability["reason"])
        self.assertEqual(capability["class_mapping"], {"0": "acne_lesion"})

    def test_detector_requires_existing_checkpoint(self):
        detector = AcneDetector("/missing/acne.pt")
        detector.initialize(yolo_factory=lambda _: self.fail("Missing checkpoint must not load"))
        self.assertFalse(detector.capability()["available"])
        self.assertIn("does not exist", detector.capability()["reason"])

    def test_generic_or_multiclass_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "generic.pt"
            checkpoint.touch()
            detector = AcneDetector(str(checkpoint))
            detector.initialize(yolo_factory=lambda _: SimpleNamespace(names={0: "person"}))

        capability = detector.capability()
        self.assertFalse(capability["available"])
        self.assertEqual(capability["status"], "incompatible")
        self.assertIn("0=acne_lesion", capability["reason"])

    def test_loaded_detector_returns_stable_source_image_boxes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "acne.pt"
            checkpoint.touch()
            model = FakeModel()
            detector = AcneDetector(str(checkpoint))
            detector.initialize(yolo_factory=lambda _: model)
            detections = detector.predict(Image.new("RGB", (100, 100)), 0.4)

        self.assertEqual([item["id"] for item in detections], ["acne_lesion-0001", "acne_lesion-0002"])
        self.assertEqual(detections[0]["bbox_xyxy"], [60.0, 5.0, 80.0, 25.0])
        self.assertEqual(detections[0]["center_xy_normalized"], [0.7, 0.15])
        self.assertEqual(detections[1]["class_id"], 0)
        self.assertEqual(model.predict_args["conf"], 0.4)

    def test_detection_endpoint_preserves_model_boxes_threshold_and_coordinate_space(self):
        image_buffer = BytesIO()
        Image.new("RGB", (160, 160), "white").save(image_buffer, format="JPEG")
        detection = {
            "id": "acne_lesion-0001",
            "class_id": 0,
            "class_name": "acne_lesion",
            "confidence": 0.82,
            "bbox_xyxy": [40.0, 50.0, 60.0, 70.0],
            "bbox_xyxy_normalized": [0.25, 0.3125, 0.375, 0.4375],
            "center_xy_normalized": [0.3125, 0.375],
        }

        class ReadyDetector:
            def capability(self):
                return {"available": True}

            def predict(self, image, confidence):
                self.received_confidence = confidence
                return [detection]

        detector = ReadyDetector()
        upload = SimpleNamespace(
            content_type="image/jpeg",
            file=BytesIO(image_buffer.getvalue()),
        )
        with patch.object(main, "acne_detector", detector):
            result = main.acne_detections_endpoint(
                image=upload,
                confidence=0.55,
                projection=None,
            )

        self.assertEqual(detector.received_confidence, 0.55)
        self.assertEqual(result["confidence_threshold"], 0.55)
        self.assertEqual(result["coordinate_space"], "EXIF-oriented uploaded image pixels")
        self.assertEqual(result["detections"], [detection])
        self.assertEqual(result["detection_count"], 1)
        self.assertEqual(result["avi"]["status"], "unavailable")
        self.assertIsNone(result["avi"]["score"])
        self.assertEqual(
            result["avi"]["method"]["id"],
            "experimental_weighted_skin_index_v1",
        )
        self.assertEqual(
            result["avi"]["missing_inputs"],
            [
                "redness",
                "lesion_density",
                "surface_roughness",
                "hydration",
                "pigmentation",
            ],
        )
        self.assertIsNone(result["uv_overlay_png"])

    def test_detection_endpoint_returns_zero_index_for_empty_model_output(self):
        class ReadyDetector:
            def capability(self):
                return {"available": True}

            def predict(self, image, confidence):
                return []

        image_buffer = BytesIO()
        Image.new("RGB", (160, 160), "white").save(image_buffer, format="JPEG")
        upload = SimpleNamespace(
            content_type="image/jpeg",
            file=BytesIO(image_buffer.getvalue()),
        )
        with patch.object(main, "acne_detector", ReadyDetector()):
            result = main.acne_detections_endpoint(
                image=upload,
                confidence=0.15,
                projection=None,
            )

        self.assertTrue(result["success"])
        self.assertEqual(result["detections"], [])
        self.assertEqual(result["detection_count"], 0)
        self.assertEqual(result["avi"]["status"], "unavailable")
        self.assertIsNone(result["avi"]["score"])

    def test_detection_endpoint_rejects_invalid_detector_output(self):
        class ReadyDetector:
            def capability(self):
                return {"available": True}

            def predict(self, image, confidence):
                return [{"class_id": 0, "confidence": float("nan")}]

        image_buffer = BytesIO()
        Image.new("RGB", (160, 160), "white").save(image_buffer, format="JPEG")
        upload = SimpleNamespace(
            content_type="image/jpeg",
            file=BytesIO(image_buffer.getvalue()),
        )
        with patch.object(main, "acne_detector", ReadyDetector()):
            with self.assertRaises(HTTPException) as raised:
                main.acne_detections_endpoint(
                    image=upload,
                    confidence=0.15,
                    projection=None,
                )

        self.assertEqual(raised.exception.status_code, 500)
        self.assertEqual(raised.exception.detail, "The acne detector returned invalid boxes.")

    def test_acne_detector_failure_does_not_create_an_avi_value(self):
        class FailingDetector:
            def capability(self):
                return {"available": True}

            def predict(self, image, confidence):
                raise RuntimeError("test detector failure")

        image_buffer = BytesIO()
        Image.new("RGB", (160, 160), "white").save(image_buffer, format="JPEG")
        upload = SimpleNamespace(
            content_type="image/jpeg",
            file=BytesIO(image_buffer.getvalue()),
        )
        with patch.object(main, "acne_detector", FailingDetector()):
            with self.assertRaises(HTTPException) as raised:
                main.acne_detections_endpoint(
                    image=upload,
                    confidence=0.15,
                    projection=None,
                )

        self.assertEqual(raised.exception.status_code, 503)

    def test_detection_endpoint_rejects_invalid_image_before_inference(self):
        class ReadyDetector:
            def capability(self):
                return {"available": True}

            def predict(self, image, confidence):
                self.fail("Invalid images must not reach inference.")

        upload = SimpleNamespace(
            content_type="image/jpeg",
            file=BytesIO(b"not an image"),
        )
        with patch.object(main, "acne_detector", ReadyDetector()):
            with self.assertRaises(HTTPException) as raised:
                main.acne_detections_endpoint(
                    image=upload,
                    confidence=0.15,
                    projection=None,
                )

        self.assertEqual(raised.exception.status_code, 422)
        self.assertEqual(raised.exception.detail, "Invalid image data.")

    def test_empty_model_output_returns_no_fabricated_detections(self):
        class EmptyModel:
            names = {0: "acne_lesion"}

            def predict(self, **_: object) -> list[object]:
                return [SimpleNamespace(boxes=None)]

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "acne.pt"
            checkpoint.touch()
            detector = AcneDetector(str(checkpoint))
            detector.initialize(yolo_factory=lambda _: EmptyModel())
            self.assertEqual(detector.predict(Image.new("RGB", (160, 160))), [])

    def _acne04_record(
        self,
        file_name: str = "face.jpg",
        split: str = "train",
        image: Image.Image | None = None,
        boxes: dict[str, list[int]] | None = None,
        count: int = 1,
    ) -> dict[str, object]:
        return {
            "file_name": file_name,
            "split": split,
            "fold_0_split": split,
            "image": image or Image.new("RGB", (100, 80), "white"),
            "lesion_boxes": boxes
            or {"xmin": [10], "ymin": [20], "xmax": [30], "ymax": [40]},
            "num_lesions_annotated": count,
        }

    def test_pixel_box_conversion_uses_actual_image_dimensions(self):
        values = pixel_box_to_yolo((223, 290, 251, 306), 525, 700)

        np.testing.assert_allclose(
            values,
            (237 / 525, 298 / 700, 28 / 525, 16 / 700),
        )

    def test_hf_record_accepts_empty_annotations(self):
        record = validate_hf_record(
            self._acne04_record(
                boxes={"xmin": [], "ymin": [], "xmax": [], "ymax": []},
                count=0,
            )
        )

        self.assertEqual((record.width, record.height), (100, 80))
        self.assertEqual(record.boxes, ())
        record.image.close()

    def test_hf_record_rejects_missing_images_malformed_boxes_and_count_mismatch(self):
        missing_image = self._acne04_record()
        missing_image["image"] = None
        with self.assertRaisesRegex(ValueError, "image is missing"):
            validate_hf_record(missing_image)

        mismatched = self._acne04_record(
            boxes={"xmin": [10], "ymin": [], "xmax": [30], "ymax": [40]},
            count=1,
        )
        with self.assertRaisesRegex(ValueError, "mismatched lengths"):
            validate_hf_record(mismatched)

        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_hf_record(self._acne04_record(count=2))

        invalid_box = self._acne04_record(
            boxes={"xmin": [90], "ymin": [20], "xmax": [101], "ymax": [40]},
            count=1,
        )
        with self.assertRaisesRegex(ValueError, "Invalid pixel box"):
            validate_hf_record(invalid_box)

    @staticmethod
    def _fake_acne04_rows() -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for index in range(12):
            split = "test" if index >= 10 else "train"
            rows.append(
                {
                    "image": Image.new("RGB", (32, 24), (index * 10, 0, 0)),
                    "file_name": f"face-{index}.jpg",
                    "split": split,
                    "fold_0_split": split,
                    "num_lesions_annotated": 0 if index == 0 else 1,
                    "lesion_boxes": (
                        {"xmin": [], "ymin": [], "xmax": [], "ymax": []}
                        if index == 0
                        else {"xmin": [3], "ymin": [4], "xmax": [10], "ymax": [12]}
                    ),
                }
            )
        return rows

    def test_hf_preparation_preserves_test_split_and_creates_auditable_yaml(self):
        def fake_loader(*_: object, **__: object) -> list[dict[str, object]]:
            return self._fake_acne04_rows()

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "prepared"
            with patch.dict(
                "sys.modules",
                {"datasets": SimpleNamespace(load_dataset=fake_loader)},
            ):
                counts = prepare_hf_dataset(output, seed=17)
                repeat_counts = prepare_hf_dataset(
                    Path(temp_dir) / "prepared-repeat", seed=17
                )

            self.assertEqual(
                counts,
                {
                    "train": {"images": 8, "boxes": 7},
                    "val": {"images": 2, "boxes": 2},
                    "test": {"images": 2, "boxes": 2},
                },
            )
            yaml_text = (output / "acne_dataset.yaml").read_text(encoding="utf-8")
            self.assertIn("test: images/test", yaml_text)
            self.assertIn("0: acne_lesion", yaml_text)

            train_names = {path.name for path in (output / "images/train").glob("*.jpg")}
            val_names = {path.name for path in (output / "images/val").glob("*.jpg")}
            test_names = {path.name for path in (output / "images/test").glob("*.jpg")}
            self.assertFalse(train_names & val_names)
            self.assertFalse(train_names & test_names)
            self.assertFalse(val_names & test_names)
            self.assertEqual(test_names, {"face-10.jpg", "face-11.jpg"})
            repeat_train = {
                path.name
                for path in (Path(temp_dir) / "prepared-repeat/images/train").glob("*.jpg")
            }
            repeat_val = {
                path.name
                for path in (Path(temp_dir) / "prepared-repeat/images/val").glob("*.jpg")
            }
            self.assertEqual(repeat_counts, counts)
            self.assertEqual(repeat_train, train_names)
            self.assertEqual(repeat_val, val_names)

            audit = validate_prepared_dataset(output, preview_count=1)
            self.assertEqual(audit, counts)
            self.assertEqual(len(list((output / "previews").glob("*/*.jpg"))), 3)

    def test_hf_preparation_preserves_test_and_excludes_train_duplicate(self):
        def duplicate_split_rows() -> list[dict[str, object]]:
            return [
                self._acne04_record(
                    "train-duplicate.jpg",
                    "train",
                    image=Image.new("RGB", (16, 16), "red"),
                    boxes={"xmin": [], "ymin": [], "xmax": [], "ymax": []},
                    count=0,
                ),
                self._acne04_record(
                    "train-unique-a.jpg",
                    "train",
                    image=Image.new("RGB", (16, 16), "blue"),
                    boxes={"xmin": [], "ymin": [], "xmax": [], "ymax": []},
                    count=0,
                ),
                self._acne04_record(
                    "train-unique-b.jpg",
                    "train",
                    image=Image.new("RGB", (16, 16), "green"),
                    boxes={"xmin": [], "ymin": [], "xmax": [], "ymax": []},
                    count=0,
                ),
                self._acne04_record(
                    "test-duplicate.jpg",
                    "test",
                    image=Image.new("RGB", (16, 16), "red"),
                    boxes={"xmin": [], "ymin": [], "xmax": [], "ymax": []},
                    count=0,
                ),
                self._acne04_record(
                    "test-unique.jpg",
                    "test",
                    image=Image.new("RGB", (16, 16), "white"),
                    boxes={"xmin": [], "ymin": [], "xmax": [], "ymax": []},
                    count=0,
                ),
            ]

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "prepared"
            with patch.dict(
                "sys.modules",
                {"datasets": SimpleNamespace(load_dataset=lambda *_, **__: duplicate_split_rows())},
            ):
                counts = prepare_hf_dataset(output)

            self.assertEqual(
                counts,
                {
                    "train": {"images": 1, "boxes": 0},
                    "val": {"images": 1, "boxes": 0},
                    "test": {"images": 2, "boxes": 0},
                },
            )
            self.assertTrue((output / "images/test/test-duplicate.jpg").is_file())
            self.assertFalse((output / "images/train/train-duplicate.jpg").exists())
            metadata = json.loads(
                (output / "acne_dataset_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                metadata["excluded_train_duplicates_of_test"],
                {"images": 1, "boxes": 0},
            )

    def test_acne_markers_are_rasterized_from_detection_then_uv_projected(self):
        detection = {"bbox_xyxy": [40.0, 30.0, 60.0, 50.0]}
        captured: dict[str, object] = {}

        def fake_project(maps, projection, image_size):
            import base64
            from io import BytesIO

            from PIL import Image

            captured["projection"] = projection
            captured["image_size"] = image_size
            captured["map"] = Image.open(
                BytesIO(base64.b64decode(maps["acne_markers"]))
            ).copy()
            uv_atlas = BytesIO()
            Image.new("L", (4, 4), 255).save(uv_atlas, format="PNG")
            return {
                "acne_markers": base64.b64encode(uv_atlas.getvalue()).decode("ascii")
            }

        with patch("reconstruction.project_skin_maps_to_uv", fake_project):
            texture = _acne_marker_uv_texture(
                [detection],
                "validated-projection",
                (100, 80),
            )

        marker_map = captured["map"]
        self.assertTrue(texture)
        self.assertEqual(captured["projection"], "validated-projection")
        self.assertEqual(captured["image_size"], (100, 80))
        self.assertGreater(marker_map.getpixel((50, 40)), 0)
        self.assertEqual(marker_map.getpixel((5, 5)), 0)

    def test_acne_marker_projection_uses_only_corresponding_visible_uv_triangle(self):
        from reconstruction import UV_TEXTURE_SIZE, _encode_uv_projection

        photo_xy = np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        uv_coordinates = np.asarray(
            [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]],
            dtype=np.float32,
        )
        projection = _encode_uv_projection(
            photo_xy,
            np.asarray([[0, 1, 2]], dtype=np.int64),
            uv_coordinates,
            UV_TEXTURE_SIZE,
        )
        mapped = _acne_marker_uv_texture(
            [{"bbox_xyxy": [40.0, 30.0, 60.0, 50.0]}],
            projection,
            (100, 80),
        )
        not_mapped = _acne_marker_uv_texture(
            [{"bbox_xyxy": [75.0, 60.0, 85.0, 70.0]}],
            projection,
            (100, 80),
        )

        import base64
        from io import BytesIO

        from PIL import Image

        self.assertIsNotNone(mapped)
        self.assertIsNone(not_mapped)
        with Image.open(BytesIO(base64.b64decode(mapped))) as atlas:
            self.assertIsNotNone(atlas.convert("L").getbbox())

    def test_label_file_requires_normalized_single_class_boxes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            label = Path(temp_dir) / "sample.txt"
            label.write_text("0 0.5 0.5 0.2 0.1\n", encoding="utf-8")
            validate_label_file(label)
            label.write_text("1 0.5 0.5 0.2 0.1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "class ID 0"):
                validate_label_file(label)
            label.write_text("0 0.99 0.5 0.2 0.1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "normalized image bounds"):
                validate_label_file(label)

    def test_prepare_dataset_creates_repeatable_train_validation_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "source" / "images"
            labels = root / "source" / "labels"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for index in range(5):
                image_path = images / f"face-{index}.jpg"
                Image.new("RGB", (32, 32), (index, index, index)).save(image_path)
                (labels / f"face-{index}.txt").write_text(
                    "" if index == 0 else "0 0.5 0.5 0.1 0.1\n",
                    encoding="utf-8",
                )
            output = root / "prepared"
            train_count, val_count = prepare_dataset(images, labels, output, seed=7)

            self.assertEqual((train_count, val_count), (4, 1))
            self.assertTrue((output / "acne_dataset.yaml").is_file())
            self.assertEqual(len(list((output / "images" / "train").rglob("*.jpg"))), 4)
            self.assertEqual(len(list((output / "images" / "val").rglob("*.jpg"))), 1)
            self.assertEqual(
                len(list((output / "labels" / "train").rglob("*.txt")))
                + len(list((output / "labels" / "val").rglob("*.txt"))),
                5,
            )
            counts = validate_prepared_dataset(output, preview_count=1)
            self.assertEqual(counts["train"]["images"], 4)
            self.assertEqual(counts["val"]["images"], 1)
            self.assertEqual(len(list((output / "previews").rglob("*.jpg"))), 2)

    def test_prepare_dataset_rejects_missing_label_pair(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            images = root / "images"
            labels = root / "labels"
            images.mkdir()
            labels.mkdir()
            for name in ("one", "two"):
                Image.new("RGB", (16, 16)).save(images / f"{name}.jpg")
            (labels / "one.txt").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing YOLO annotation"):
                prepare_dataset(images, labels, root / "output")

    def test_resplit_is_repeatable_groups_near_duplicates_and_preserves_test(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            split_images = {
                split: source / "images" / split for split in ("train", "val", "test")
            }
            split_labels = {
                split: source / "labels" / split for split in ("train", "val", "test")
            }
            for directory in (*split_images.values(), *split_labels.values()):
                directory.mkdir(parents=True)

            def texture(seed: int) -> Image.Image:
                pixels = np.random.default_rng(seed).integers(
                    0, 256, size=(128, 128, 3), dtype=np.uint8
                )
                return Image.fromarray(pixels)

            test_base = texture(100)
            held_out_test = texture(101)
            candidates = {
                "train": [
                    ("train-near-a.jpg", texture(1)),
                    ("train-near-b.jpg", ImageEnhance.Brightness(texture(1)).enhance(1.02)),
                    ("train-unique-a.jpg", texture(2)),
                    ("train-unique-b.jpg", texture(3)),
                ],
                "val": [
                    ("val-unique.jpg", texture(4)),
                    ("val-near-test.jpg", ImageEnhance.Brightness(test_base).enhance(1.02)),
                ],
                "test": [
                    ("test-base.jpg", test_base),
                    ("test-unique.jpg", held_out_test),
                ],
            }
            for split, images in candidates.items():
                for filename, image in images:
                    image_path = split_images[split] / filename
                    image.save(image_path, format="JPEG", quality=95)
                    image.close()
                    (split_labels[split] / Path(filename).with_suffix(".txt")).write_text(
                        "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
                    )
            (source / "acne_dataset.yaml").write_text(
                f'path: "{source.as_posix()}"\n'
                "train: images/train\nval: images/val\ntest: images/test\n"
                "names:\n  0: acne_lesion\n",
                encoding="utf-8",
            )

            first_output = root / "resplit-first"
            second_output = root / "resplit-second"
            first_counts = resplit_prepared_dataset(source, first_output, seed=23)
            second_counts = resplit_prepared_dataset(source, second_output, seed=23)

            self.assertEqual(first_counts, second_counts)
            self.assertEqual(first_counts["train"]["images"], 2)
            self.assertEqual(first_counts["val"]["images"], 3)
            self.assertEqual(first_counts["test"]["images"], 2)
            for output in (first_output, second_output):
                counts = validate_prepared_dataset(output, preview_count=0)
                self.assertEqual(counts, first_counts)
                self.assertTrue(
                    (output / "images/test/test-base.jpg").is_file()
                )
                self.assertTrue(
                    (output / "images/test/test-unique.jpg").is_file()
                )
                self.assertFalse(
                    (output / "images/train/val-near-test.jpg").exists()
                )
                self.assertFalse(
                    (output / "images/val/val-near-test.jpg").exists()
                )
                metadata = json.loads(
                    (output / "acne_dataset_metadata.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(
                    metadata["excluded_near_duplicates_of_test"]["images"], 1
                )
                train_names = {
                    path.name for path in (output / "images/train").glob("*.jpg")
                }
                val_names = {
                    path.name for path in (output / "images/val").glob("*.jpg")
                }
                self.assertEqual(
                    train_names | val_names,
                    {"train-near-a.jpg", "train-near-b.jpg", "train-unique-a.jpg",
                     "train-unique-b.jpg", "val-unique.jpg"},
                )
                self.assertTrue(
                    {"train-near-a.jpg", "train-near-b.jpg"} <= train_names
                    or {"train-near-a.jpg", "train-near-b.jpg"} <= val_names
                )


if __name__ == "__main__":
    unittest.main()
