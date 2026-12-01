from __future__ import annotations

import base64
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import main
from skin_five_classifier import (
    EXPECTED_CATEGORIES,
    predict_skin_categories,
    validate_model,
)


class FakeProbabilities:
    def __init__(self, values=None) -> None:
        self.data = np.asarray(
            values or [0.02, 0.08, 0.1, 0.75, 0.05],
            dtype=np.float32,
        )


class FakeClassificationModel:
    task = "classify"
    names = dict(enumerate(EXPECTED_CATEGORIES))

    def __init__(self, probabilities=None) -> None:
        self.predict_args: dict[str, object] = {}
        self.probabilities = FakeProbabilities(probabilities)

    def predict(self, **kwargs: object) -> list[object]:
        self.predict_args = kwargs
        return [
            SimpleNamespace(
                names=self.names,
                probs=self.probabilities,
            )
        ]


class SkinFiveClassifierTests(unittest.TestCase):
    def test_checkpoint_class_mapping_must_match_expected_categories(self) -> None:
        self.assertEqual(
            validate_model(FakeClassificationModel()),
            dict(enumerate(EXPECTED_CATEGORIES)),
        )
        incompatible = SimpleNamespace(
            task="classify",
            names={0: "acne_lesion"},
        )
        with self.assertRaisesRegex(ValueError, "exactly the five"):
            validate_model(incompatible)

    def test_predict_returns_ranked_five_class_scores_from_model(self) -> None:
        model = FakeClassificationModel()
        result = predict_skin_categories(Image.new("RGB", (80, 60)), model=model)

        self.assertEqual(result["predicted_category"], "redness")
        self.assertEqual(result["confidence"], 0.75)
        self.assertEqual(set(result["class_scores"]), set(EXPECTED_CATEGORIES))
        self.assertEqual(model.predict_args["imgsz"], 224)
        mps_backend = getattr(torch.backends, "mps", None)
        expected_device = (
            "mps"
            if mps_backend is not None and mps_backend.is_available()
            else "cpu"
        )
        self.assertEqual(model.predict_args["device"], expected_device)
        self.assertEqual(result["model_type"], "image_classification")
        self.assertEqual(result["task"], "single_label_image_classification")
        self.assertFalse(result["scores_calibrated"])
        self.assertIn("mutually_exclusive", result["score_semantics"])

    def test_five_category_scores_preserve_model_precision(self) -> None:
        model = FakeClassificationModel(
            [0.02, 0.08, 0.1, 0.74996, 0.05004]
        )

        result = predict_skin_categories(Image.new("RGB", (80, 60)), model=model)

        self.assertEqual(result["class_scores"]["redness"], float(np.float32(0.74996)))
        self.assertEqual(result["confidence"], float(np.float32(0.74996)))

    def test_five_category_classifier_rejects_invalid_probability_outputs(self) -> None:
        invalid_scores = (
            [float("nan"), 0.0, 0.0, 0.0, 0.0],
            [-0.1, 0.3, 0.3, 0.3, 0.2],
            [1.1, 0.0, 0.0, 0.0, 0.0],
            [0.1, 0.1, 0.1, 0.1, 0.1],
            [0.2, 0.2, 0.2, 0.2],
        )
        for scores in invalid_scores:
            with self.subTest(scores=scores):
                with self.assertRaises(RuntimeError):
                    predict_skin_categories(
                        Image.new("RGB", (80, 60)),
                        model=FakeClassificationModel(scores),
                    )

    def test_analysis_keeps_existing_predictions_and_adds_five_class_result(self) -> None:
        image_bytes = BytesIO()
        Image.new("RGB", (16, 16)).save(image_bytes, format="JPEG")
        encoded_image = base64.b64encode(image_bytes.getvalue()).decode("ascii")
        expected_five_class_result = {
            "predicted_category": "redness",
            "confidence": 0.75,
            "class_scores": {"redness": 0.75},
            "model_type": "image_classification",
            "task": "single_label_image_classification",
            "score_semantics": (
                "uncalibrated_mutually_exclusive_class_probabilities; "
                "not independent feature-presence or severity scores"
            ),
            "scores_calibrated": False,
        }
        with (
            patch.object(main, "skin_classifier", object()),
            patch.object(main, "skin_labels", ["existing-label"]),
            patch.object(main, "skin_five_model", object()),
            patch.object(
                main,
                "predict_category",
                return_value=[{"category": "existing-label", "probability": 1.0}],
            ),
            patch.object(
                main,
                "predict_skin_categories",
                return_value=expected_five_class_result,
            ),
        ):
            response = main.analyze(
                main.AnalyzeRequest(
                    image=encoded_image,
                    mediaType="image/jpeg",
                )
            )

        self.assertEqual(
            response["predictions"],
            [{"category": "existing-label", "probability": 1.0}],
        )
        self.assertTrue(response["five_category_classification"]["available"])
        self.assertIn(
            "mutually_exclusive",
            response["five_category_classification"]["score_semantics"],
        )
        self.assertEqual(
            response["five_category_classification"]["class_scores"],
            expected_five_class_result["class_scores"],
        )
        self.assertTrue(
            any(
                "do not provide detection coordinates" in limitation
                for limitation in response["five_category_classification"]["limitations"]
            )
        )


if __name__ == "__main__":
    unittest.main()
