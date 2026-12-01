import unittest

import numpy as np

from feature_heatmaps import (
    FEATURE_PALETTES,
    blend_feature_overlay,
    colorize_feature_map,
    validate_localized_map,
)


class FeatureHeatmapTests(unittest.TestCase):
    def test_feature_palettes_share_relative_intensity_ramp_and_transparent_zero(self):
        response = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        rendered = {
            feature: colorize_feature_map(response, feature)
            for feature in ("redness", "pigmentation", "pores")
        }
        for feature, rgba in rendered.items():
            self.assertEqual(rgba.shape, (1, 3, 4))
            self.assertEqual(int(rgba[0, 0, 3]), 0)
            self.assertGreater(int(rgba[0, 2, 3]), 0)
            self.assertNotEqual(tuple(rgba[0, 2, :3]), (0, 0, 0))
            self.assertEqual(FEATURE_PALETTES[feature][-1][1], tuple(rgba[0, 2, :3]))
        self.assertEqual(FEATURE_PALETTES["redness"], FEATURE_PALETTES["pigmentation"])
        self.assertEqual(FEATURE_PALETTES["redness"], FEATURE_PALETTES["pores"])

    def test_blend_preserves_texture_and_leaves_non_skin_unchanged(self):
        image = np.full((30, 30, 3), 130, dtype=np.uint8)
        image[10:20, 10:20] = np.arange(300, dtype=np.uint8).reshape(10, 10, 3)
        response = np.zeros((30, 30), dtype=np.float32)
        response[12:18, 12:18] = 0.8
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[5:25, 5:25] = 255
        blended = blend_feature_overlay(image, response, mask, "redness")
        self.assertTrue(np.array_equal(blended[mask == 0], image[mask == 0]))
        self.assertFalse(np.array_equal(blended[14, 14], image[14, 14]))
        self.assertGreater(np.unique(blended[12:18, 12:18]).size, 1)

    def test_colorize_uses_skin_mask_opacity_and_smooth_fixed_scale(self):
        response = np.array(
            [[0.0, 0.1, 0.5, 1.0], [0.0, 0.1, 0.5, 1.0]],
            dtype=np.float32,
        )
        mask = np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=np.uint8)
        rgba = colorize_feature_map(
            response, "pores", skin_mask=mask, opacity=0.4
        )

        self.assertEqual(int(rgba[1].max()), 0)
        self.assertEqual(int(rgba[0, 0, 3]), 0)
        self.assertGreater(int(rgba[0, 1, 3]), 0)
        self.assertGreater(int(rgba[0, 2, 3]), 0)
        self.assertLess(int(rgba[0, 2, 3]), round(0.4 * 255))
        self.assertEqual(int(rgba[0, 3, 3]), round(0.4 * 255))

    def test_blend_hides_responses_outside_skin_even_if_map_contains_them(self):
        image = np.full((20, 20, 3), 140, dtype=np.uint8)
        response = np.zeros((20, 20), dtype=np.float32)
        response[2:8, 2:8] = 0.9
        response[12:18, 12:18] = 0.9
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[1:10, 1:10] = 255

        blended = blend_feature_overlay(image, response, mask, "redness")

        np.testing.assert_array_equal(blended[mask == 0], image[mask == 0])
        self.assertFalse(np.array_equal(blended[4, 4], image[4, 4]))

    def test_colorize_rejects_misaligned_or_non_finite_skin_masks(self):
        response = np.full((4, 4), 0.5, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "aligned"):
            colorize_feature_map(response, "redness", skin_mask=np.ones((3, 3)))
        invalid_mask = np.ones((4, 4), dtype=np.float32)
        invalid_mask[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            colorize_feature_map(response, "redness", skin_mask=invalid_mask)

    def test_quality_gate_rejects_empty_diffuse_invalid_and_misaligned_maps(self):
        mask = np.ones((40, 40), dtype=np.uint8)
        empty = np.zeros((40, 40), dtype=np.float32)
        self.assertFalse(validate_localized_map(empty, mask)[0])
        diffuse = np.full((40, 40), 0.5, dtype=np.float32)
        passed, reason = validate_localized_map(diffuse, mask)
        self.assertFalse(passed)
        self.assertIn("diffuse", reason)
        invalid = empty.copy()
        invalid[10, 10] = np.nan
        self.assertFalse(validate_localized_map(invalid, mask)[0])
        self.assertFalse(validate_localized_map(np.zeros((20, 20)), mask)[0])
        outside = np.zeros((40, 40), dtype=np.float32)
        outside[1, 1] = 0.8
        small_mask = mask.copy()
        small_mask[1, 1] = 0
        outside[10:12, 10:12] = 0.5
        self.assertFalse(validate_localized_map(outside, small_mask)[0])

    def test_map_and_opacity_validation(self):
        with self.assertRaises(ValueError):
            colorize_feature_map(np.array([[np.inf]]), "pores")
        with self.assertRaises(ValueError):
            colorize_feature_map(np.array([[0.5]]), "unknown")
        with self.assertRaises(ValueError):
            colorize_feature_map(np.array([[0.5]]), "pores", opacity=1.5)


if __name__ == "__main__":
    unittest.main()
