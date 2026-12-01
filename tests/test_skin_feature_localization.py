import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from skin_feature_localization import (
    FEATURE_CLASSES,
    _wrinkle_eligible_mask,
    localize_feature_categories,
    localize_skin_features,
)


class FixedCategoryModel(nn.Module):
    def forward(self, batch):
        logits = torch.arange(8, dtype=batch.dtype, device=batch.device)
        return logits.unsqueeze(0).expand(batch.shape[0], -1)


class SkinFeatureLocalizationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(21)
        self.image = np.clip(
            np.full((320, 320, 3), (180, 140, 120), dtype=np.float32)
            + rng.normal(0, 18, (320, 320, 3)),
            0,
            255,
        ).astype(np.uint8)
        self.mask = np.zeros((320, 320), dtype=np.uint8)
        yy, xx = np.ogrid[:320, :320]
        oval = ((xx - 160) / 98) ** 2 + ((yy - 160) / 118) ** 2 <= 1
        self.mask[oval] = 255
        self.labels = [
            "Redness",
            "dark spots",
            "inflammatory acne",
            "non inflammatory acne black heads",
            "non inflammatory acne white heads",
            "pigmentation",
            "pores",
            "wrinkles",
        ]

    def test_all_seven_feature_maps_are_aligned_and_mask_restricted(self):
        result = localize_feature_categories(
            self.image, self.mask, FixedCategoryModel(), self.labels
        )
        self.assertTrue(result["analysis_quality"]["suitable"])
        self.assertEqual(set(result["channels"]), set(FEATURE_CLASSES))
        for feature, channel in result["channels"].items():
            with self.subTest(feature=feature):
                candidate_map = channel["map"]
                self.assertTrue(channel["available"])
                self.assertEqual(channel["status"], "experimental_candidate")
                self.assertEqual(candidate_map.shape, self.image.shape[:2])
                self.assertEqual(candidate_map.dtype, np.float32)
                self.assertTrue(np.isfinite(candidate_map).all())
                self.assertGreaterEqual(float(candidate_map.min()), 0.0)
                self.assertLessEqual(float(candidate_map.max()), 1.0)
                self.assertEqual(float(candidate_map[self.mask == 0].max()), 0.0)
                self.assertGreater(float(candidate_map[self.mask > 0].max()), 0.0)
                self.assertIn(
                    FEATURE_CLASSES[feature], channel["score_semantics"]
                )
                self.assertIn("not a medical probability", channel["score_semantics"])

    def test_empty_or_unreliable_mask_returns_no_maps(self):
        empty = localize_feature_categories(
            self.image,
            np.zeros(self.image.shape[:2], dtype=np.uint8),
            FixedCategoryModel(),
            self.labels,
        )
        for channel in empty["channels"].values():
            self.assertFalse(channel["available"])
            self.assertIsNone(channel["map"])

        blurry = np.full_like(self.image, (170, 130, 110))
        unreliable = localize_feature_categories(
            blurry, self.mask, FixedCategoryModel(), self.labels
        )
        for channel in unreliable["channels"].values():
            self.assertFalse(channel["available"])
            self.assertIsNone(channel["map"])
            self.assertIn("Unable to assess", channel["reason"])

    def test_missing_checkpoint_categories_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing one or more expected"):
            localize_feature_categories(
                self.image,
                self.mask,
                FixedCategoryModel(),
                ["Redness"],
            )

    def _cue_probe(self):
        rng = np.random.default_rng(2)
        image = np.clip(
            np.zeros((480, 480, 3), dtype=np.float32)
            + np.array([180, 145, 125])
            + rng.normal(0, 2, (480, 480, 3)),
            0,
            255,
        ).astype(np.uint8)
        mask = np.zeros((480, 480), dtype=np.uint8)
        import cv2

        cv2.ellipse(mask, (240, 240), (150, 190), 0, 0, 360, 255, -1)
        cv2.circle(image, (190, 230), 3, (80, 70, 60), -1)
        cv2.circle(image, (285, 230), 3, (255, 220, 195), -1)
        cv2.ellipse(image, (220, 190), (15, 10), 0, 0, 360, (120, 65, 35), -1)
        cv2.ellipse(image, (260, 300), (48, 2), 0, 0, 360, (120, 105, 95), -1)
        image[320:350, 180:210] = (190, 125, 120)
        return image, mask

    def test_image_evidence_maps_are_sparse_aligned_and_skin_masked(self):
        image, mask = self._cue_probe()
        result = localize_skin_features(image, mask)
        self.assertTrue(result["analysis_quality"]["suitable"])
        self.assertEqual(set(result["channels"]), set(FEATURE_CLASSES))
        for name, channel in result["channels"].items():
            with self.subTest(feature=name):
                if channel["available"]:
                    candidate_map = channel["map"]
                    self.assertEqual(candidate_map.shape, image.shape[:2])
                    self.assertEqual(candidate_map.dtype, np.float32)
                    self.assertTrue(np.isfinite(candidate_map).all())
                    self.assertGreaterEqual(float(candidate_map.min()), 0)
                    self.assertLessEqual(float(candidate_map.max()), 1)
                    self.assertEqual(float(candidate_map[mask == 0].max()), 0)
                    self.assertLess(
                        np.count_nonzero(candidate_map),
                        np.count_nonzero(mask) * 0.15,
                    )
                    self.assertEqual(
                        channel["status"], "experimental_candidate_regions"
                    )
                    self.assertIn("not a probability", channel["score_semantics"])
                else:
                    self.assertIsNone(channel["map"])
                    if name == "wrinkles":
                        self.assertEqual(channel["status"], "unable_to_assess")
                        self.assertIn("landmarks", channel["reason"])
                    else:
                        self.assertEqual(channel["status"], "no_candidate_found")

    def test_feature_maps_localize_their_corresponding_image_cues(self):
        image, mask = self._cue_probe()
        result = localize_skin_features(image, mask)
        targets = {
            "pigmentation": (220, 190),
            "dark_spots": (220, 190),
            "redness": (195, 335),
            "blackheads": (190, 230),
            "whiteheads": (285, 230),
        }
        for feature, (x, y) in targets.items():
            with self.subTest(feature=feature):
                response = result["channels"][feature]["map"]
                self.assertIsNotNone(response)
                self.assertGreater(float(response[y - 5 : y + 6, x - 5 : x + 6].max()), 0)

    def test_uneven_lighting_keeps_supported_pigmentation_candidates_experimental(self):
        image, mask = self._cue_probe()
        gradient = np.linspace(-35, 35, image.shape[1], dtype=np.float32)
        image = np.clip(
            image.astype(np.float32) + gradient[None, :, None], 0, 255
        ).astype(np.uint8)
        shadow = np.zeros(mask.shape, dtype=np.uint8)
        import cv2

        cv2.ellipse(shadow, (355, 260), (42, 65), 0, 0, 360, 255, -1)
        image[shadow > 0] = (image[shadow > 0].astype(np.float32) * 0.78).astype(
            np.uint8
        )
        quality = {
            "suitable": False,
            "reasons": ["facial illumination is strongly uneven"],
            "global_suitable": True,
            "global_reasons": [],
            "feature_warnings": ["facial illumination is strongly uneven"],
        }
        with patch(
            "skin_feature_localization.assess_face_map_quality",
            return_value=quality,
        ):
            channels = localize_skin_features(image, mask)["channels"]

        pigmentation = channels["pigmentation"]
        self.assertEqual(
            pigmentation["status"], "experimental_candidate_regions"
        )
        self.assertIn(
            "facial illumination is strongly uneven",
            pigmentation["quality_warnings"],
        )
        self.assertGreater(
            float(pigmentation["map"][185:196, 215:226].max()), 0
        )
        self.assertEqual(
            float(pigmentation["map"][235:285, 335:375].max()), 0
        )
        self.assertEqual(float(pigmentation["map"][mask == 0].max()), 0)
        self.assertLess(
            np.count_nonzero(pigmentation["map"]),
            np.count_nonzero(mask) * 0.15,
        )
        self.assertEqual(channels["redness"]["status"], "experimental_candidate_regions")
        self.assertGreater(float(channels["redness"]["map"].max()), 0)
        self.assertNotEqual(channels["pores"]["status"], "unable_to_assess")

    def test_wrinkle_roi_excludes_brows_and_eyelids_but_keeps_outer_eye_skin_at_any_scale(self):
        from skin_map import BROWS, EYES, LIPS

        for size in (320, 640):
            with self.subTest(size=size):
                scale = size / 320
                landmarks = np.full((478, 3), 0.5, dtype=np.float32)

                def assign_ellipse(contour, center, radii):
                    angles = np.linspace(
                        0, 2 * np.pi, len(contour), endpoint=False
                    )
                    coords = np.column_stack(
                        (
                            center[0] + radii[0] * np.cos(angles),
                            center[1] + radii[1] * np.sin(angles),
                        )
                    )
                    landmarks[contour, :2] = coords / (size - 1)

                for center_x in (115, 205):
                    assign_ellipse(
                        BROWS[0] if center_x == 115 else BROWS[1],
                        (center_x * scale, 95 * scale),
                        (30 * scale, 5 * scale),
                    )
                    assign_ellipse(
                        EYES[0] if center_x == 115 else EYES[1],
                        (center_x * scale, 145 * scale),
                        (22 * scale, 11 * scale),
                    )
                assign_ellipse(
                    LIPS,
                    (160 * scale, 230 * scale),
                    (35 * scale, 10 * scale),
                )

                eligible = np.ones((size, size), dtype=bool)
                face_width = round(220 * scale)
                wrinkle_roi = _wrinkle_eligible_mask(
                    eligible, landmarks, face_width
                )
                self.assertFalse(wrinkle_roi[round(95 * scale), round(115 * scale)])
                self.assertFalse(wrinkle_roi[round(145 * scale), round(115 * scale)])
                self.assertFalse(wrinkle_roi[round(132 * scale), round(115 * scale)])
                self.assertFalse(wrinkle_roi[round(125 * scale), round(115 * scale)])
                self.assertFalse(wrinkle_roi[round(165 * scale), round(115 * scale)])
                self.assertTrue(wrinkle_roi[round(145 * scale), round(80 * scale)])
                self.assertFalse(wrinkle_roi[round(230 * scale), round(160 * scale)])
                self.assertFalse(wrinkle_roi[round(250 * scale), round(160 * scale)])
                self.assertTrue(wrinkle_roi[round(270 * scale), round(160 * scale)])

    def test_blur_withholds_spatial_maps_without_becoming_no_candidate(self):
        image, mask = self._cue_probe()
        quality = {
            "suitable": False,
            "reasons": ["the face is blurry"],
            "global_suitable": True,
            "global_reasons": [],
            "feature_warnings": ["the face is blurry"],
        }
        with patch(
            "skin_feature_localization.assess_face_map_quality",
            return_value=quality,
        ):
            channels = localize_skin_features(image, mask)["channels"]

        for name in ("pigmentation", "pores", "redness"):
            self.assertEqual(channels[name]["status"], "unable_to_assess")
            self.assertIsNone(channels[name]["map"])

    def test_empty_or_invalid_skin_mask_never_returns_feature_maps(self):
        image, mask = self._cue_probe()
        empty = localize_skin_features(image, np.zeros_like(mask))
        invalid = localize_skin_features(image, np.full_like(mask, 255))
        for result in (empty, invalid):
            for channel in result["channels"].values():
                self.assertFalse(channel["available"])
                self.assertEqual(channel["status"], "unable_to_assess")
                self.assertIsNone(channel["map"])
                self.assertIn("Unable to assess", channel["reason"])


if __name__ == "__main__":
    unittest.main()
