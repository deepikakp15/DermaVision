import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate_feature_localization import evaluate_manifest, soft_dice_score


class FeatureLocalizationEvaluationTests(unittest.TestCase):
    def test_soft_dice_scores_exact_and_partial_overlap(self):
        truth = np.asarray([[1, 1], [0, 0]], dtype=np.float32)
        self.assertEqual(soft_dice_score(truth, truth), 1.0)
        self.assertAlmostEqual(
            soft_dice_score(np.asarray([[1, 0], [0, 0]], dtype=np.float32), truth),
            2.0 / 3.0,
        )

    def test_soft_dice_rejects_mismatched_or_invalid_maps(self):
        with self.assertRaisesRegex(ValueError, "equal-sized"):
            soft_dice_score(np.zeros((2, 2)), np.zeros((3, 3)))
        with self.assertRaisesRegex(ValueError, r"within \[0, 1\]"):
            soft_dice_score(np.asarray([[2.0]]), np.asarray([[1.0]]))

    def test_missing_manual_masks_are_reported_without_claiming_target(self):
        with tempfile.TemporaryDirectory() as directory:
            result = evaluate_manifest(Path(directory) / "annotations.csv")
        self.assertEqual(result["status"], "blocked_missing_ground_truth")
        self.assertIsNone(result["target_met"])
        self.assertIsNone(result["threshold"])
        self.assertEqual(result["target"], 0.70)
        self.assertEqual(result["sample_count"], 0)


if __name__ == "__main__":
    unittest.main()
