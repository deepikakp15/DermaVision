from __future__ import annotations

import math
import unittest

from acne_volume_index import (
    AVI_FORMULA,
    AVI_METHOD_ID,
    calculate_acne_volume_index,
    validate_acne_detections,
)


def _detection(
    identifier: str,
    box: list[float],
    confidence: float = 0.8,
) -> dict[str, object]:
    return {
        "id": identifier,
        "class_id": 0,
        "class_name": "acne_lesion",
        "confidence": confidence,
        "bbox_xyxy": box,
    }


class AcneVolumeIndexTests(unittest.TestCase):
    def test_missing_measurements_return_unavailable_without_a_score(self) -> None:
        result = calculate_acne_volume_index()

        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["score"])
        self.assertEqual(
            result["missing_inputs"],
            [
                "redness",
                "lesion_density",
                "surface_roughness",
                "hydration",
                "pigmentation",
            ],
        )
        self.assertEqual(result["method"]["id"], AVI_METHOD_ID)
        self.assertEqual(result["method"]["formula"], AVI_FORMULA)

    def test_formula_uses_values_on_the_explicit_zero_to_hundred_scale(self) -> None:
        result = calculate_acne_volume_index(
            {
                "redness": 10,
                "lesion_density": 20,
                "surface_roughness": 30,
                "hydration": 40,
                "pigmentation": 50,
            }
        )

        self.assertEqual(result["status"], "calculated")
        self.assertEqual(result["score"], 27.5)
        self.assertEqual(result["unit"], "experimental_index_0_to_100")
        self.assertEqual(result["inputs"]["hydration"], 40.0)
        self.assertEqual(
            calculate_acne_volume_index(
                {
                    "redness": 100,
                    "lesion_density": 100,
                    "surface_roughness": 100,
                    "hydration": 0,
                    "pigmentation": 100,
                }
            )["score"],
            100.0,
        )
        self.assertEqual(
            calculate_acne_volume_index(
                {
                    "redness": 0,
                    "lesion_density": 0,
                    "surface_roughness": 0,
                    "hydration": 100,
                    "pigmentation": 0,
                }
            )["score"],
            0.0,
        )

    def test_missing_one_required_measurement_returns_unavailable(self) -> None:
        result = calculate_acne_volume_index(
            {
                "redness": 10,
                "lesion_density": 20,
                "surface_roughness": 30,
                "hydration": 40,
            }
        )

        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["score"])
        self.assertEqual(result["missing_inputs"], ["pigmentation"])

    def test_out_of_range_nonfinite_boolean_and_non_numeric_values_are_invalid(self) -> None:
        valid = {
            "redness": 10,
            "lesion_density": 20,
            "surface_roughness": 30,
            "hydration": 40,
            "pigmentation": 50,
        }
        for field, value in (
            ("redness", -0.01),
            ("redness", 100.01),
            ("lesion_density", math.nan),
            ("surface_roughness", math.inf),
            ("hydration", True),
            ("pigmentation", "50"),
            ("redness", 10**1000),
        ):
            with self.subTest(field=field, value=value):
                result = calculate_acne_volume_index(valid | {field: value})
                self.assertEqual(result["status"], "invalid_input")
                self.assertIsNone(result["score"])
                self.assertIn(field, result["reason"])

    def test_unknown_and_non_mapping_inputs_are_invalid(self) -> None:
        unknown = calculate_acne_volume_index(
            {
                "redness": 0,
                "lesion_density": 0,
                "surface_roughness": 0,
                "hydration": 100,
                "pigmentation": 0,
                "detector_box_count": 4,
            }
        )
        not_a_mapping = calculate_acne_volume_index(["not", "measurements"])

        self.assertEqual(unknown["status"], "invalid_input")
        self.assertIsNone(unknown["score"])
        self.assertEqual(not_a_mapping["status"], "invalid_input")
        self.assertIsNone(not_a_mapping["score"])

    def test_non_overlapping_acne_detections_are_preserved_independently(self) -> None:
        detections, validation = validate_acne_detections(
            [
                _detection("first", [5, 5, 15, 15]),
                _detection("second", [35, 25, 50, 40], 0.6),
            ],
            (100, 80),
            0.15,
        )

        self.assertEqual(validation["status"], "valid")
        self.assertEqual(validation["unique_count"], 2)
        self.assertEqual([item["id"] for item in detections], [
            "acne_lesion-0001",
            "acne_lesion-0002",
        ])
        self.assertEqual(detections[0]["center_xy_normalized"], [0.1, 0.125])

    def test_duplicate_boxes_are_suppressed_for_markers_not_indexed(self) -> None:
        detections, validation = validate_acne_detections(
            [
                _detection("lower", [10, 10, 30, 30], 0.65),
                _detection("higher", [11, 11, 29, 29], 0.9),
                _detection("separate", [60, 10, 80, 30], 0.75),
            ],
            (100, 80),
            0.15,
        )

        self.assertEqual(validation["duplicate_count"], 1)
        self.assertEqual(validation["unique_count"], 2)
        self.assertEqual(
            [item["confidence"] for item in detections],
            [0.9, 0.75],
        )
        self.assertEqual(calculate_acne_volume_index()["score"], None)

    def test_below_threshold_and_invalid_boxes_are_excluded(self) -> None:
        detections, validation = validate_acne_detections(
            [
                _detection("below-threshold", [5, 5, 15, 15], 0.1),
                _detection("outside-image", [-1, 5, 15, 15], 0.9),
            ],
            (100, 80),
            0.15,
        )

        self.assertEqual(detections, [])
        self.assertEqual(validation["status"], "valid")
        self.assertEqual(validation["below_threshold_count"], 1)
        self.assertEqual(validation["invalid_count"], 1)

    def test_all_invalid_detector_outputs_are_reported_without_indexing(self) -> None:
        detections, validation = validate_acne_detections(
            [
                _detection("nan-box", [5, 5, math.nan, 15], 0.9),
                _detection("wrong-class", [20, 20, 30, 30], 0.9)
                | {"class_id": 1, "class_name": "other"},
            ],
            (100, 80),
            0.15,
        )

        self.assertEqual(detections, [])
        self.assertEqual(validation["status"], "invalid_output")
        self.assertTrue(validation["reason"])


if __name__ == "__main__":
    unittest.main()
