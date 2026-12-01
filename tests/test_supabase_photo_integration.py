from __future__ import annotations

import os
import unittest
from io import BytesIO
from unittest.mock import patch
import uuid

import httpx
from fastapi import HTTPException, UploadFile
from PIL import Image
from starlette.datastructures import Headers

import photo_storage


@unittest.skipUnless(
    os.getenv("DERMAVISION_RUN_SUPABASE_INTEGRATION_TESTS") == "1",
    "Set DERMAVISION_RUN_SUPABASE_INTEGRATION_TESTS=1 to use the configured Supabase project.",
)
class SupabasePhotoIntegrationTests(unittest.TestCase):
    def make_upload(self):
        stream = BytesIO()
        Image.new("RGB", (320, 320), (160, 120, 100)).save(stream, format="JPEG")
        raw = stream.getvalue()
        return (
            UploadFile(
                file=BytesIO(raw),
                filename="integration-portrait.jpg",
                headers=Headers({"content-type": "image/jpeg"}),
            ),
            raw,
        )

    def test_live_storage_and_metadata_round_trip(self):
        session_id = photo_storage.create_photo_session()["session_id"]
        upload, expected_bytes = self.make_upload()
        saved_photo_id = None

        try:
            result = photo_storage.upload_photo(upload, session_id=session_id)
            self.assertTrue(result["saved"])
            photo = result["photo"]
            saved_photo_id = uuid.UUID(photo["id"])
            self.assertEqual(
                photo["owner_session_hash"],
                photo_storage._session_owner(session_id),
            )
            self.assertIsNotNone(photo["created_at"])

            stored_bytes, content_type = photo_storage.get_photo_bytes_for_analysis(
                saved_photo_id, session_id
            )
            self.assertEqual(stored_bytes, expected_bytes)
            self.assertEqual(content_type, "image/jpeg")
        finally:
            if saved_photo_id is not None:
                deletion = photo_storage.delete_photo(saved_photo_id, session_id)
                self.assertTrue(deletion["deleted"])

    def test_live_metadata_failure_removes_just_uploaded_object(self):
        session_id = photo_storage.create_photo_session()["session_id"]
        upload, _ = self.make_upload()
        storage_path = None
        original_request = photo_storage._request_supabase

        def fail_only_metadata_insert(method, path, **kwargs):
            nonlocal storage_path
            if method == "POST" and path == "/rest/v1/dermavision_photos":
                metadata = dict(kwargs["json_body"])
                storage_path = metadata["storage_path"]
                metadata["integration_test_unknown_column"] = True
                kwargs["json_body"] = metadata
            return original_request(method, path, **kwargs)

        with patch.object(
            photo_storage,
            "_request_supabase",
            side_effect=fail_only_metadata_insert,
        ):
            with self.assertRaises(HTTPException) as raised:
                photo_storage.upload_photo(upload, session_id=session_id)

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("PGRST204", raised.exception.detail)
        self.assertIsNotNone(storage_path)
        _, _, bucket = photo_storage._supabase_settings()
        with self.assertRaises(photo_storage.PhotoStorageError):
            original_request(
                "GET",
                photo_storage._storage_object_path(bucket, storage_path),
                acceptable_statuses=(200,),
            )

        photo_id = uuid.UUID(storage_path.rsplit("/", 1)[1].rsplit(".", 1)[0])
        response = original_request(
            "GET",
            "/rest/v1/dermavision_photos",
            params={"select": "id", "id": f"eq.{photo_id}"},
        )
        self.assertEqual(photo_storage._metadata_rows(response), [])


if __name__ == "__main__":
    unittest.main()
