import base64
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch
import uuid

import httpx
import torch
import cv2
import numpy as np
from fastapi import UploadFile
from fastapi.testclient import TestClient
from PIL import Image
from starlette.datastructures import Headers

import main
import photo_storage
from reconstruction import UV_TEXTURE_SIZE, _encode_uv_projection
from skin_map import (
    BROWS,
    EYES,
    FACE_OVAL,
    LIPS,
    build_lip_region_mask,
)


class AnalyzeEndpointTests(TestCase):
    def _request(self, image_bytes=None, media_type="image/jpeg"):
        if image_bytes is None:
            buffer = BytesIO()
            Image.new("RGB", (320, 320), (180, 140, 120)).save(
                buffer, format="JPEG"
            )
            image_bytes = buffer.getvalue()
        return main.AnalyzeRequest(
            image=base64.b64encode(image_bytes).decode("ascii"),
            mediaType=media_type,
        )

    def test_category_model_keeps_the_api_prediction_schema(self):
        class EqualScoreModel(torch.nn.Module):
            def forward(self, image):
                return image.new_zeros((image.shape[0], 8))

        labels = [
            "Redness",
            "dark spots",
            "inflammatory acne",
            "non inflammatory acne black heads",
            "non inflammatory acne white heads",
            "pigmentation",
            "pores",
            "wrinkles",
        ]
        buffer = BytesIO()
        Image.new("RGB", (320, 320), (180, 140, 120)).save(buffer, format="JPEG")
        previous = (main.skin_classifier, main.skin_labels)
        main.skin_classifier = EqualScoreModel()
        main.skin_labels = labels
        try:
            result = main.analyze(
                main.AnalyzeRequest(
                    image=base64.b64encode(buffer.getvalue()).decode("ascii"),
                    mediaType="image/jpeg",
                )
            )
        finally:
            main.skin_classifier, main.skin_labels = previous

        self.assertEqual(
            set(result),
            {
                "task",
                "score_semantics",
                "scores_calibrated",
                "predicted_category",
                "predictions",
                "five_category_classification",
                "limitations",
            },
        )
        self.assertFalse(result["scores_calibrated"])
        self.assertEqual(result["predicted_category"], result["predictions"][0]["category"])
        self.assertIn("mutually exclusive", result["score_semantics"])
        self.assertIn("not independent estimates", result["score_semantics"])
        self.assertEqual(
            {row["category"] for row in result["predictions"]}, set(labels)
        )
        self.assertTrue(
            all(set(row) == {"category", "probability"} for row in result["predictions"])
        )
        self.assertTrue(
            any("not percentages of affected skin" in item for item in result["limitations"])
        )

    def test_stored_photo_analysis_uses_and_persists_the_same_image(self):
        class EqualScoreModel(torch.nn.Module):
            def forward(self, image):
                return image.new_zeros((image.shape[0], 2))

        buffer = BytesIO()
        Image.new("RGB", (320, 320), (110, 150, 190)).save(buffer, format="JPEG")
        image_bytes = buffer.getvalue()
        photo_id = uuid.uuid4()
        previous = (
            main.skin_classifier,
            main.skin_labels,
            main.skin_five_model,
            main.feature_attention_model_version,
        )
        main.skin_classifier = EqualScoreModel()
        main.skin_labels = ["Redness", "pigmentation"]
        main.skin_five_model = None
        main.feature_attention_model_version = "best.pt:test-sha256"
        try:
            with (
                patch.object(
                    main,
                    "get_photo_bytes_for_analysis",
                    return_value=(image_bytes, "image/jpeg"),
                ) as read_photo,
                patch.object(
                    main,
                    "persist_photo_analysis",
                    return_value={
                        "id": str(photo_id),
                        "analysis_saved": True,
                        "model_version": "best.pt:test-sha256",
                        "analyzed_at": "2026-10-29T00:00:00+00:00",
                    },
                ) as save_analysis,
            ):
                result = main.analyze_stored_photo(photo_id, "s" * 43)
        finally:
            (
                main.skin_classifier,
                main.skin_labels,
                main.skin_five_model,
                main.feature_attention_model_version,
            ) = previous

        read_photo.assert_called_once_with(photo_id, "s" * 43)
        self.assertTrue(result["photo"]["analysis_saved"])
        self.assertEqual(result["predictions"][0]["category"], "pigmentation")
        self.assertEqual(save_analysis.call_args.args[0:2], (photo_id, "s" * 43))
        self.assertEqual(save_analysis.call_args.args[2]["predictions"], result["predictions"])
        self.assertNotIn("photo", save_analysis.call_args.args[2])
        self.assertEqual(save_analysis.call_args.args[3], "best.pt:test-sha256")

    def test_photo_selection_upload_metadata_and_stored_analysis_flow(self):
        image_buffer = BytesIO()
        Image.new("RGB", (320, 320), (110, 150, 190)).save(
            image_buffer, format="JPEG"
        )
        image_bytes = image_buffer.getvalue()
        session_id = "s" * 43
        objects = {}
        records = {}
        storage_uploads = []
        persistence_order = []
        photo_id = None

        def supabase_request(method, path, **kwargs):
            nonlocal photo_id
            if path.startswith("/storage/"):
                if method == "POST":
                    persistence_order.append("storage")
                    storage_uploads.append(path)
                    objects[path] = kwargs["content"]
                    return httpx.Response(200)
                return httpx.Response(200, content=objects[path])

            params = kwargs.get("params", {})
            if method == "POST":
                persistence_order.append("metadata")
                record = {**kwargs["json_body"], "created_at": "created"}
                records[record["id"]] = record
                photo_id = record["id"]
                return httpx.Response(201, json=[record])
            if method == "GET":
                record_id = params["id"].removeprefix("eq.")
                record = records.get(record_id)
                return httpx.Response(200, json=[record] if record else [])
            if method == "PATCH":
                record_id = params["id"].removeprefix("eq.")
                records[record_id].update(kwargs["json_body"])
                return httpx.Response(200, json=[records[record_id]])
            self.fail(f"Unexpected Supabase method: {method}")

        analysis = {
            "predicted_category": "pigmentation",
            "predictions": [{"category": "pigmentation", "probability": 0.5}],
        }
        previous_model_version = main.feature_attention_model_version
        main.feature_attention_model_version = "model:test"
        client = TestClient(main.app)
        try:
            with (
                patch.object(
                    photo_storage,
                    "_supabase_settings",
                    return_value=(
                        "https://project.supabase.co",
                        "test-server-key",
                        "dermavision-photos",
                    ),
                ),
                patch.object(
                    photo_storage, "_request_supabase", side_effect=supabase_request
                ),
                patch.object(main, "_analyze_decoded_image", return_value=analysis),
            ):
                upload = client.post(
                    "/api/photos",
                    headers={"X-DermaVision-Session": session_id},
                    files={"image": ("portrait.jpg", image_bytes, "image/jpeg")},
                )
                self.assertEqual(upload.status_code, 200, upload.text)
                photo = upload.json()["photo"]

                result = client.post(
                    f"/api/photos/{photo['id']}/analysis",
                    headers={"X-DermaVision-Session": session_id},
                )
        finally:
            main.feature_attention_model_version = previous_model_version

        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(len(storage_uploads), 1)
        self.assertEqual(len(records), 1)
        self.assertEqual(persistence_order, ["storage", "metadata"])
        self.assertEqual(objects[storage_uploads[0]], image_bytes)
        stored_metadata = records[photo_id]
        self.assertEqual(stored_metadata["owner_session_hash"], photo_storage._session_owner(session_id))
        self.assertIsNone(stored_metadata["training_consent_at"])
        self.assertIsNone(stored_metadata["consented_at"])
        self.assertEqual(result.json()["predictions"], analysis["predictions"])
        self.assertTrue(result.json()["photo"]["analysis_saved"])
        self.assertEqual(
            records[photo_id]["analysis_result"]["predictions"],
            analysis["predictions"],
        )

    def test_reconstruction_endpoint_surfaces_actual_dependency_failure(self):
        image_buffer = BytesIO()
        Image.new("RGB", (320, 320), (180, 140, 120)).save(
            image_buffer, format="JPEG"
        )
        landmarks = [[0.5, 0.5, 0.0] for _ in range(478)]
        with (
            patch("reconstruction.detect_face_landmarks", return_value=landmarks),
            patch(
                "reconstruction.reconstruct_face",
                side_effect=RuntimeError(
                    "Python dependency yacs failed in /opt/conda/bin/python"
                ),
            ),
        ):
            response = TestClient(main.app).post(
                "/api/reconstruct-face",
                files={
                    "image": (
                        "portrait.jpg",
                        image_buffer.getvalue(),
                        "image/jpeg",
                    )
                },
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("Python dependency yacs", response.json()["detail"])
        self.assertIn("/opt/conda/bin/python", response.json()["detail"])

    def test_category_api_preserves_raw_small_softmax_scores(self):
        class SaturatedLogitModel(torch.nn.Module):
            def forward(self, image):
                logits = image.new_tensor(
                    [[0.0, 1.0, -2.0, -3.0, -4.0, -1.0, 0.5, 15.0]]
                )
                return logits.expand(image.shape[0], -1)

        labels = [
            "Redness",
            "dark spots",
            "inflammatory acne",
            "non inflammatory acne black heads",
            "non inflammatory acne white heads",
            "pigmentation",
            "pores",
            "wrinkles",
        ]
        previous = (main.skin_classifier, main.skin_labels)
        main.skin_classifier = SaturatedLogitModel()
        main.skin_labels = labels
        try:
            result = main.analyze(self._request())
        finally:
            main.skin_classifier, main.skin_labels = previous

        predictions = {
            row["category"]: row["probability"] for row in result["predictions"]
        }
        self.assertEqual(result["predictions"][0]["category"], "wrinkles")
        self.assertLess(predictions["wrinkles"], 1.0)
        self.assertGreater(predictions["dark spots"], 0.0)
        self.assertAlmostEqual(sum(predictions.values()), 1.0)
        self.assertEqual(result["predicted_category"], "wrinkles")
        self.assertIn("not independent estimates", result["score_semantics"])

    def test_category_api_reports_actual_primary_model_inference_error(self):
        previous = (main.skin_classifier, main.skin_labels)
        main.skin_classifier = object()
        main.skin_labels = ["Redness"]
        try:
            with patch(
                "main.predict_category",
                side_effect=RuntimeError("test model inference failure"),
            ):
                response = TestClient(main.app).post(
                    "/api/analyze",
                    json=self._request().model_dump(),
                )
        finally:
            main.skin_classifier, main.skin_labels = previous

        self.assertEqual(response.status_code, 503)
        self.assertIn("RuntimeError", response.json()["detail"])
        self.assertIn("test model inference failure", response.json()["detail"])

    def test_category_api_rejects_invalid_image_before_model_inference(self):
        with patch.object(main, "predict_category") as predict:
            with self.assertRaises(main.HTTPException) as raised:
                main.analyze(self._request(b"not an image"))

        self.assertEqual(raised.exception.status_code, 422)
        predict.assert_not_called()

    def test_category_api_reports_missing_model_as_service_unavailable(self):
        with patch.object(main, "skin_classifier", None):
            with self.assertRaises(main.HTTPException) as raised:
                main.analyze(self._request())

        self.assertEqual(raised.exception.status_code, 503)


class HybridSkinMapsEndpointTests(TestCase):
    def _upload(self, image=None):
        buffer = BytesIO()
        (image or Image.new("RGB", (320, 320), (180, 140, 120))).save(
            buffer, format="JPEG", quality=96
        )
        buffer.seek(0)
        return UploadFile(
            file=buffer,
            filename="portrait.jpg",
            headers=Headers({"content-type": "image/jpeg"}),
        )

    def _projection(self, size):
        width, height = size
        return _encode_uv_projection(
            np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
            np.asarray([[0, 1, 2]], dtype=np.int64),
            np.asarray([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32),
            UV_TEXTURE_SIZE,
        )

    def _cue_portrait(self):
        rng = np.random.default_rng(24)
        size = 640
        point = lambda value: round(value * size / 480)
        image = np.clip(
            np.full((size, size, 3), (180, 145, 125), dtype=np.float32)
            + rng.normal(0, 7, (size, size, 1)),
            0,
            255,
        ).astype(np.uint8)
        background = np.full_like(image, (65, 70, 75))
        face = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(
            face,
            (point(240), point(240)),
            (point(150), point(190)),
            0,
            0,
            360,
            255,
            -1,
        )
        image[face == 0] = background[face == 0]
        cv2.ellipse(image, (point(205), point(195)), (point(18), point(12)), 0, 0, 360, (120, 65, 35), -1)
        cv2.circle(image, (point(188), point(270)), point(5), (75, 65, 60), -1)
        cv2.circle(image, (point(290), point(270)), point(5), (75, 65, 60), -1)
        lip_center = (point(240), point(335))
        lip_radii = (point(36), point(12))
        cv2.ellipse(image, lip_center, lip_radii, 0, 0, 360, (188, 92, 102), -1)
        cv2.ellipse(
            image,
            (lip_center[0], lip_center[1] + point(2)),
            (point(30), point(5)),
            0,
            0,
            360,
            (220, 138, 150),
            -1,
        )

        landmarks = np.full((478, 3), 0.5, dtype=np.float32)

        def ellipse_points(indices, center, radii):
            angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
            for index, angle in zip(indices, angles, strict=True):
                landmarks[index, :2] = (
                    point(center[0] + radii[0] * np.cos(angle)) / (size - 1),
                    point(center[1] + radii[1] * np.sin(angle)) / (size - 1),
                )

        for offset, index in enumerate(FACE_OVAL):
            angle = -np.pi / 2 + 2 * np.pi * offset / len(FACE_OVAL)
            landmarks[index, :2] = (
                point(240 + 150 * np.cos(angle)) / (size - 1),
                point(240 + 190 * np.sin(angle)) / (size - 1),
            )
        landmarks[234, :2] = (point(90) / (size - 1), point(240) / (size - 1))
        landmarks[454, :2] = (point(390) / (size - 1), point(240) / (size - 1))
        ellipse_points(EYES[0], (180, 195), (22, 9))
        ellipse_points(EYES[1], (300, 195), (22, 9))
        ellipse_points(BROWS[0], (180, 170), (28, 6))
        ellipse_points(BROWS[1], (300, 170), (28, 6))
        ellipse_points(LIPS, (240, 335), (36, 12))
        landmarks[33, :2] = (point(180) / (size - 1), point(195) / (size - 1))
        landmarks[263, :2] = (point(300) / (size - 1), point(195) / (size - 1))
        landmarks[1, :2] = (point(240) / (size - 1), point(250) / (size - 1))
        landmarks[13, :2] = (point(240) / (size - 1), point(335) / (size - 1))
        landmarks[14, :2] = (point(240) / (size - 1), point(335) / (size - 1))
        landmarks[98, :2] = (point(225) / (size - 1), point(265) / (size - 1))
        landmarks[327, :2] = (point(255) / (size - 1), point(265) / (size - 1))
        return Image.fromarray(image), landmarks

    def test_maps_are_withheld_when_no_landmarks_are_available(self):
        with patch("main.acne_detector", None), patch(
            "reconstruction.detect_face_landmarks",
            side_effect=ValueError("No face found."),
        ):
            result = main.hybrid_skin_maps_endpoint(
                image=self._upload(), projection="dvuv1:matching-photo-projection"
            )

        self.assertTrue(result["success"])
        self.assertEqual(
            result["analysis_type"], "experimental_image_evidence_candidates"
        )
        self.assertFalse(result["uv_projection_used"])
        self.assertEqual(set(result["channels"]), {"acne", *main.FEATURE_MAP_NAMES})
        for name in main.FEATURE_MAP_NAMES:
            with self.subTest(feature=name):
                channel = result["channels"][name]
                self.assertFalse(channel["available"])
                self.assertEqual(channel["status"], "unable_to_assess")
                self.assertIsNone(channel["score"])
                self.assertIsNone(channel["classification"]["score"])
                self.assertFalse(channel["spatial_map"]["available"])
                self.assertNotIn("source_map_png", channel)
                self.assertNotIn("uv_map_png", channel)

    def test_real_candidate_maps_are_generated_masked_and_projected(self):
        photo, landmarks = self._cue_portrait()
        with patch("main.acne_detector", None), patch(
            "reconstruction.detect_face_landmarks", return_value=landmarks
        ):
            result = main.hybrid_skin_maps_endpoint(
                image=self._upload(photo),
                projection=self._projection(photo.size),
            )

        self.assertEqual(
            result["analysis_type"], "experimental_image_evidence_candidates"
        )
        self.assertEqual(result["image_size"], {"width": 640, "height": 640})
        self.assertTrue(result["uv_projection_used"])
        lip_mask = build_lip_region_mask((640, 640), landmarks) > 0
        for name in ("redness", "pigmentation", "pores", "wrinkles"):
            with self.subTest(feature=name):
                channel = result["channels"][name]
                self.assertTrue(channel["available"], channel["reason"])
                self.assertEqual(
                    channel["spatial_map"]["coordinate_space"],
                    "EXIF-oriented uploaded image pixels",
                )
                self.assertEqual(channel["uv_size"], UV_TEXTURE_SIZE)
                for field, expected_size in (
                    ("source_map_png", (640, 640)),
                    ("source_overlay_png", (640, 640)),
                    ("uv_map_png", (UV_TEXTURE_SIZE, UV_TEXTURE_SIZE)),
                    ("uv_overlay_png", (UV_TEXTURE_SIZE, UV_TEXTURE_SIZE)),
                ):
                    decoded = Image.open(
                        BytesIO(base64.b64decode(channel[field], validate=True))
                    )
                    self.assertEqual(decoded.size, expected_size)
                    if field.endswith("overlay_png"):
                        self.assertEqual(decoded.mode, "RGBA")
                        self.assertGreater(decoded.getchannel("A").getbbox()[2], 0)
                source = np.asarray(
                    Image.open(
                        BytesIO(base64.b64decode(channel["source_map_png"], validate=True))
                    )
                )
                self.assertTrue(np.isfinite(source).all())
                self.assertGreater(np.count_nonzero(source), 0)
                source_overlay = np.asarray(
                    Image.open(
                        BytesIO(
                            base64.b64decode(
                                channel["source_overlay_png"], validate=True
                            )
                        )
                    )
                )
                self.assertEqual(int(source[lip_mask].max()), 0)
                self.assertEqual(
                    int(source_overlay[lip_mask, 3].max()), 0
                )
                self.assertGreater(int(source[350:380, 235:275].max()), 0)
                visible_alpha = source_overlay[:, :, 3]
                self.assertGreater(int(np.percentile(visible_alpha, 99)), 100)

                uv_map = np.asarray(
                    Image.open(
                        BytesIO(
                            base64.b64decode(channel["uv_map_png"], validate=True)
                        )
                    )
                )
                uv_overlay = np.asarray(
                    Image.open(
                        BytesIO(
                            base64.b64decode(
                                channel["uv_overlay_png"], validate=True
                            )
                        )
                    )
                )
                self.assertTrue(np.all(uv_overlay[uv_map == 0, 3] == 0))
                self.assertEqual(int(source[0, 0]), 0)
                self.assertLess(np.count_nonzero(source), source.size * 0.65)

    def test_no_candidate_signal_is_reported_unavailable(self):
        photo, landmarks = self._cue_portrait()
        photo = Image.new("RGB", photo.size, (180, 145, 125))
        with patch("main.acne_detector", None), patch(
            "reconstruction.detect_face_landmarks", return_value=landmarks
        ):
            result = main.hybrid_skin_maps_endpoint(
                image=self._upload(photo),
                projection=self._projection(photo.size),
            )

        for name in ("redness", "pigmentation", "pores"):
            with self.subTest(feature=name):
                channel = result["channels"][name]
                self.assertFalse(channel["available"])
                self.assertNotIn("uv_overlay_png", channel)

    def test_only_the_acne_detector_can_enable_a_feature_overlay(self):
        class Detector:
            def capability(self):
                return {"available": True}

        with patch("main.acne_detector", Detector()):
            result = main.hybrid_skin_maps_endpoint(
                image=self._upload(), projection="dvuv1:matching-photo-projection"
            )

        self.assertTrue(result["channels"]["acne"]["available"])
        self.assertEqual(result["channels"]["acne"]["endpoint"], "/api/acne-detections")
        self.assertTrue(
            all(not result["channels"][name]["available"] for name in main.FEATURE_MAP_NAMES)
        )


if __name__ == "__main__":
    import unittest
    unittest.main()
