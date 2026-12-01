import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from diagnose_feature_cams import _raw_cam_diagnostics, _validation_threshold_summary
from pigmentation_inference import FEATURE_CAM_CLASSES


class SmallSpatialClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(4, len(FEATURE_CAM_CLASSES), bias=False)
        with torch.no_grad():
            weights = torch.zeros_like(self.features[0].weight)
            weights[:3, :3, 0, 0] = torch.eye(3)
            weights[3, :, 0, 0] = 1.0 / 3.0
            self.features[0].weight.copy_(weights)
            self.features[0].bias.fill_(0.5)
            self.classifier.weight.copy_(torch.eye(4))

    def forward(self, image):
        return self.classifier(self.pool(self.features(image)).flatten(1))


class FeatureCamDiagnosticTests(unittest.TestCase):
    def test_raw_diagnostics_include_all_class_scores_cam_stats_and_reasons(self):
        labels = list(FEATURE_CAM_CLASSES)
        model = SmallSpatialClassifier()
        scores, logits, cams, layer_shape, _ = _raw_cam_diagnostics(
            model,
            labels,
            Image.new("RGB", (256, 256), (130, 110, 90)),
            torch.device("cpu"),
        )
        self.assertEqual(set(scores), set(FEATURE_CAM_CLASSES))
        self.assertEqual(set(logits), set(FEATURE_CAM_CLASSES))
        self.assertEqual(set(cams), set(FEATURE_CAM_CLASSES))
        self.assertEqual(layer_shape, (4, 224, 224))
        for result in cams.values():
            self.assertEqual(set(result["raw_cam"]), {"min", "max", "mean", "std"})
            self.assertEqual(set(result["gradient"]), {"min", "max", "mean", "std", "mean_absolute"})
            self.assertIn("activation_concentration", result)
            self.assertIn("rejection_reason", result)

    def test_validation_score_summary_ignores_test_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            Image.new("RGB", (256, 256), "gray").save(path)
            rows = [
                {"split": "validation", "label": "pigmentation", "path": str(path)},
                {"split": "validation", "label": "wrinkles", "path": str(path)},
                {"split": "test", "label": "pigmentation", "path": str(path)},
            ]
            model = SmallSpatialClassifier()
            summary = _validation_threshold_summary(
                rows, model, list(FEATURE_CAM_CLASSES), torch.device("cpu"), batch_size=2
            )
        self.assertEqual(summary["source_split"], "validation")
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["classes"]["pigmentation"]["positive_support"], 1)
        self.assertIn("0.95", summary["classes"]["pigmentation"]["score_gate_metrics"])


if __name__ == "__main__":
    unittest.main()
