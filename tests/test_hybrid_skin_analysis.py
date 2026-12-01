import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from hybrid_skin_analysis import (
    CandidateConfig,
    _clip_landmarks_to_image_bounds,
    analyze_hybrid_image,
    assess_face_map_quality,
    build_experimental_candidate_maps,
    build_landmark_skin_mask,
    transfer_maps_to_uv,
    write_debug_preview,
)


class HybridSkinAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((64, 80, 3), (190, 145, 125), dtype=np.uint8)
        self.image[18:36, 16:34] = (95, 65, 55)
        self.image[34:52, 46:66] = (225, 95, 105)
        self.mask = np.zeros((64, 80), dtype=np.uint8)
        self.mask[5:59, 5:75] = 255
        self.config = CandidateConfig(local_sigma=8, smoothing_sigma=0.8)

    def test_experimental_maps_are_aligned_and_zero_outside_mask(self):
        maps = build_experimental_candidate_maps(
            self.image, self.mask, self.config
        )
        self.assertEqual(set(maps), {"pigmentation", "redness"})
        for candidate_map in maps.values():
            self.assertEqual(candidate_map.shape, self.image.shape[:2])
            self.assertEqual(candidate_map.dtype, np.float32)
            self.assertTrue(np.isfinite(candidate_map).all())
            self.assertGreaterEqual(float(candidate_map.min()), 0)
            self.assertLessEqual(float(candidate_map.max()), 1)
            self.assertEqual(float(candidate_map[0, 0]), 0)
        self.assertGreater(float(maps["pigmentation"].max()), 0)
        self.assertGreater(float(maps["redness"].max()), 0)

    def test_empty_mask_returns_unavailable_channels_without_maps(self):
        result = analyze_hybrid_image(
            self.image, np.zeros(self.image.shape[:2], dtype=np.uint8)
        )
        for channel_name in ("pigmentation", "redness"):
            channel = result["channels"][channel_name]
            self.assertFalse(channel["available"])
            self.assertEqual(channel["status"], "unavailable")
            self.assertNotIn("map", channel)

    def test_mask_edge_margin_excludes_boundary_responses(self):
        maps = build_experimental_candidate_maps(
            self.image, self.mask, self.config
        )
        self.assertEqual(float(maps["pigmentation"][5, 40]), 0)
        self.assertEqual(float(maps["redness"][5, 40]), 0)

    def test_missing_image_is_rejected_and_missing_mask_is_unavailable(self):
        with self.assertRaisesRegex(ValueError, "uint8 RGB"):
            analyze_hybrid_image(None, self.mask)
        result = analyze_hybrid_image(self.image, None)
        self.assertFalse(result["channels"]["pigmentation"]["available"])
        self.assertNotIn("map", result["channels"]["redness"])

    def test_invalid_mask_dimensions_are_unavailable_without_maps(self):
        with self.assertRaisesRegex(ValueError, "match the input image"):
            build_experimental_candidate_maps(self.image, np.ones((5, 5), dtype=np.uint8))
        result = analyze_hybrid_image(self.image, np.ones((5, 5), dtype=np.uint8))
        self.assertFalse(result["channels"]["pigmentation"]["available"])
        self.assertFalse(result["channels"]["redness"]["available"])
        self.assertNotIn("map", result["channels"]["pigmentation"])

    def test_non_finite_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be finite"):
            CandidateConfig(local_sigma=float("nan"))

    def test_acne_detections_and_confidence_are_preserved(self):
        detections = [
            {
                "class_id": 0,
                "class_name": "acne_lesion",
                "confidence": 0.83,
                "bbox_xyxy": [10.0, 12.0, 19.0, 24.0],
            }
        ]
        result = analyze_hybrid_image(self.image, self.mask, detections)
        self.assertEqual(result["channels"]["acne"]["detections"], detections)
        self.assertEqual(
            result["channels"]["acne"]["detections"][0]["confidence"], 0.83
        )
        self.assertFalse(
            analyze_hybrid_image(self.image, self.mask)["channels"]["acne"][
                "available"
            ]
        )

    def test_debug_preview_contains_original_mask_and_both_candidate_maps(self):
        channels = analyze_hybrid_image(
            self.image, self.mask, acne_detections=[]
        )["channels"]
        with tempfile.TemporaryDirectory() as directory:
            preview_path = Path(directory) / "hybrid.png"
            write_debug_preview(
                self.image, self.mask, channels, str(preview_path)
            )
            self.assertTrue(preview_path.is_file())
            import cv2

            preview = cv2.imread(str(preview_path))
            self.assertIsNotNone(preview)
            self.assertEqual(preview.shape[0], self.image.shape[0])
            self.assertGreater(preview.shape[1], self.image.shape[1] * 4)
            self.assertEqual(
                int(preview[:, self.image.shape[1] * 2 : self.image.shape[1] * 4].max()),
                255,
            )

    def test_landmark_mask_excludes_features_but_keeps_adjacent_under_eye_skin(self):
        import skin_map

        image = np.full((128, 128, 3), (190, 145, 125), dtype=np.uint8)
        landmarks = np.full((478, 3), 0.5, dtype=np.float32)
        landmarks[234, 0] = 0.1
        landmarks[454, 0] = 0.9
        landmarks[98, :2] = (0.48, 0.58)
        landmarks[327, :2] = (0.52, 0.58)

        def polygons(shape, points, indices, scale):
            mask = np.zeros(shape, dtype=np.uint8)
            if indices is skin_map.FACE_OVAL:
                mask[5:123, 5:123] = 255
            elif indices is skin_map.EYES[0]:
                mask[35:47, 25:43] = 255
            elif indices is skin_map.EYES[1]:
                mask[35:47, 83:101] = 255
            elif indices is skin_map.BROWS[0]:
                mask[25:31, 20:46] = 255
            elif indices is skin_map.BROWS[1]:
                mask[25:31, 80:106] = 255
            elif indices is skin_map.LIPS:
                mask[88:103, 45:83] = 255
            return mask

        with patch("skin_map._polygon_mask", side_effect=polygons):
            mask = build_landmark_skin_mask(image, landmarks)

        for x, y in ((33, 40), (90, 40), (33, 28), (90, 28), (64, 94), (64, 74)):
            self.assertEqual(int(mask[y, x]), 0)
        self.assertGreater(int(mask[56, 33]), 0)
        self.assertGreater(int(mask[72, 76]), 0)
        self.assertEqual(int(mask[0, 0]), 0)

    def test_blurry_and_strongly_uneven_lighting_fail_quality_gate(self):
        mask = np.zeros((160, 160), dtype=np.uint8)
        cv2.ellipse(mask, (80, 80), (52, 68), 0, 0, 360, 255, -1)
        blurry = np.full((160, 160, 3), (175, 135, 115), dtype=np.uint8)
        blur_quality = assess_face_map_quality(blurry, mask)
        self.assertFalse(blur_quality["suitable"])
        self.assertTrue(blur_quality["global_suitable"])
        self.assertEqual(blur_quality["global_reasons"], [])
        self.assertIn("the face is blurry", blur_quality["reasons"])
        self.assertIn("the face is blurry", blur_quality["feature_warnings"])

        texture_size = 224
        texture_rng = np.random.default_rng(41)
        textured = np.clip(
            np.full((texture_size, texture_size, 3), (175, 135, 115), dtype=np.float32)
            + texture_rng.normal(0, 2, (texture_size, texture_size, 1)),
            0,
            255,
        ).astype(np.uint8)
        texture_mask = np.zeros((texture_size, texture_size), dtype=np.uint8)
        cv2.ellipse(
            texture_mask, (112, 112), (78, 96), 0, 0, 360, 255, -1
        )
        sharp_quality = assess_face_map_quality(textured, texture_mask)
        blurred_quality = assess_face_map_quality(
            cv2.GaussianBlur(textured, (0, 0), 0.5), texture_mask
        )
        self.assertNotIn("the face is blurry", sharp_quality["feature_warnings"])
        self.assertIn("the face is blurry", blurred_quality["feature_warnings"])

        gradient = np.tile(np.linspace(35, 235, 160, dtype=np.uint8), (160, 1))
        uneven = np.repeat(gradient[:, :, None], 3, axis=2)
        uneven_quality = assess_face_map_quality(uneven, mask)
        self.assertFalse(uneven_quality["suitable"])
        self.assertTrue(uneven_quality["global_suitable"])
        self.assertEqual(uneven_quality["global_reasons"], [])
        self.assertIn(
            "facial illumination is strongly uneven", uneven_quality["reasons"]
        )
        self.assertIn(
            "facial illumination is strongly uneven",
            uneven_quality["feature_warnings"],
        )

    def test_blur_quality_is_stable_across_resized_versions_of_the_same_face(self):
        size = 224
        rng = np.random.default_rng(41)
        image = np.clip(
            np.full((size, size, 3), (175, 135, 115), dtype=np.float32)
            + rng.normal(0, 8, (size, size, 1)),
            0,
            255,
        ).astype(np.uint8)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(mask, (112, 112), (78, 96), 0, 0, 360, 255, -1)

        for scale in (1, 2, 3, 4):
            with self.subTest(scale=scale):
                dimensions = (size * scale, size * scale)
                resized_image = cv2.resize(
                    image, dimensions, interpolation=cv2.INTER_CUBIC
                )
                resized_mask = cv2.resize(
                    mask, dimensions, interpolation=cv2.INTER_NEAREST
                )
                quality = assess_face_map_quality(resized_image, resized_mask)
                self.assertNotIn("the face is blurry", quality["feature_warnings"])

    def test_small_landmark_edge_overshoot_is_clipped_but_large_overshoot_fails(self):
        landmarks = np.full((478, 3), 0.5, dtype=np.float32)
        landmarks[0, 1] = -0.02
        landmarks[1, 1] = 1.02
        clipped = _clip_landmarks_to_image_bounds(landmarks)
        self.assertEqual(float(clipped[0, 1]), 0.0)
        self.assertEqual(float(clipped[1, 1]), 1.0)
        self.assertLess(float(landmarks[0, 1]), 0.0)

        landmarks[2, 0] = 1.06
        with self.assertRaisesRegex(ValueError, "too far outside"):
            _clip_landmarks_to_image_bounds(landmarks)

    def test_underexposed_face_remains_a_global_quality_failure(self):
        mask = np.zeros((160, 160), dtype=np.uint8)
        cv2.ellipse(mask, (80, 80), (52, 68), 0, 0, 360, 255, -1)
        dark = np.full((160, 160, 3), (35, 30, 25), dtype=np.uint8)
        quality = assess_face_map_quality(dark, mask)
        self.assertFalse(quality["global_suitable"])
        self.assertIn("the face is too dark", quality["global_reasons"])

    def test_shadow_skin_tones_and_uneven_lighting_never_return_findings(self):
        height, width = 160, 160
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(mask, (80, 80), (52, 68), 0, 0, 360, 255, -1)
        noise = np.random.default_rng(17).normal(0, 8, (height, width, 1))
        for base in ((205, 165, 145), (150, 105, 85), (105, 75, 65)):
            image = np.empty((height, width, 3), dtype=np.float32)
            image[:] = base
            image[48:70, 45:115] -= 35
            image += np.linspace(-35, 35, width, dtype=np.float32)[None, :, None]
            image += noise
            rgb = np.clip(image, 0, 255).astype(np.uint8)
            channels = analyze_hybrid_image(rgb, mask)["channels"]
            for name in ("pigmentation", "redness"):
                self.assertFalse(channels[name]["available"])
                self.assertEqual(channels[name]["status"], "unavailable")
                self.assertNotIn("map", channels[name])

    def test_uv_transfer_requires_projection_and_pixel_aligned_maps(self):
        candidate = np.zeros(self.image.shape[:2], dtype=np.float32)
        candidate[20:30, 20:30] = 1
        with self.assertRaisesRegex(ValueError, "DECA photo-to-UV projection"):
            transfer_maps_to_uv({"pigmentation": candidate}, None, (80, 64))
        with self.assertRaisesRegex(ValueError, "source image dimensions"):
            transfer_maps_to_uv(
                {"pigmentation": np.zeros((5, 5), dtype=np.float32)},
                "unused",
                (80, 64),
            )

    def test_uv_transfer_uses_existing_projection_correspondences(self):
        import cv2
        from reconstruction import UV_TEXTURE_SIZE, _encode_uv_projection

        photo_xy = np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        uv_coordinates = np.asarray(
            [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32
        )
        projection = _encode_uv_projection(
            photo_xy,
            np.asarray([[0, 1, 2]], dtype=np.int64),
            uv_coordinates,
            UV_TEXTURE_SIZE,
        )
        candidate = np.zeros((16, 16), dtype=np.float32)
        candidate[2:8, 2:8] = 1

        atlas = transfer_maps_to_uv(
            {"pigmentation": candidate},
            projection,
            (16, 16),
        )["pigmentation"]

        self.assertEqual(atlas.shape, (UV_TEXTURE_SIZE, UV_TEXTURE_SIZE))
        self.assertEqual(atlas.dtype, np.uint8)
        self.assertGreater(int(atlas.max()), 0)


if __name__ == "__main__":
    unittest.main()
