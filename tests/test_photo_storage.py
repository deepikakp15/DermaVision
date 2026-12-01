from __future__ import annotations

from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch
import uuid

import httpx
from fastapi import HTTPException, UploadFile
from PIL import Image
from starlette.datastructures import Headers

import photo_storage

SESSION_ID = "s" * 43
PHOTO_ID = uuid.UUID("d5316f15-c973-4c93-971b-0ca8b6494a7a")


def make_upload(image_format="JPEG", content_type=None, size=(320, 320)):
    stream = BytesIO()
    Image.new("RGB", size, (160, 120, 100)).save(stream, format=image_format)
    return UploadFile(
        file=BytesIO(stream.getvalue()),
        filename="portrait.jpg",
        headers=Headers({"content-type": content_type or f"image/{image_format.lower()}"}),
    )


def fake_response(status_code=200, *, json_body=None, content=b""):
    if json_body is not None:
        return httpx.Response(status_code, json=json_body)
    return httpx.Response(status_code, content=content)


class PhotoStorageTests(unittest.TestCase):
    def setUp(self):
        self.settings = patch.object(
            photo_storage,
            "_supabase_settings",
            return_value=("https://project.supabase.co", "test-server-key", "dermavision-photos"),
        )
        self.settings.start()
        self.addCleanup(self.settings.stop)

    def test_sessions_are_random_and_owner_hashes_are_not_session_tokens(self):
        first = photo_storage.create_photo_session()["session_id"]
        second = photo_storage.create_photo_session()["session_id"]
        self.assertEqual(len(first), 43)
        self.assertNotEqual(first, second)
        self.assertEqual(len(photo_storage._session_owner(first)), 64)

    def test_supabase_requests_use_backend_bearer_auth(self):
        with patch.object(
            photo_storage,
            "_supabase_settings",
            return_value=("https://project.supabase.co", "test-server-key", "dermavision-photos"),
        ), patch.object(
            photo_storage.httpx,
            "request",
            return_value=fake_response(200),
        ) as request:
            photo_storage._request_supabase("GET", "/rest/v1/dermavision_photos")
        headers = request.call_args.kwargs["headers"]
        self.assertEqual(headers["apikey"], "test-server-key")
        self.assertEqual(headers["Authorization"], "Bearer " + "test-server-key")

    def test_repair_migration_preserves_data_and_limits_storage_permissions(self):
        migration = (
            Path(photo_storage.__file__).parent
            / "supabase"
            / "migrations"
            / "20261110000000_restore_private_photo_storage.sql"
        ).read_text(encoding="utf-8").lower()

        self.assertIn("set public = false", migration)
        self.assertIn(
            "array['image/jpeg', 'image/png', 'image/webp']",
            migration,
        )
        self.assertIn("alter column consented_at drop not null", migration)
        self.assertIn("add column if not exists training_consent_at", migration)
        self.assertIn("add column if not exists analysis_result", migration)
        self.assertIn("jsonb_typeof(analysis_result) = 'object'", migration)
        self.assertNotRegex(
            migration,
            r"grant\s+[^;]+\s+on\s+(?:table\s+)?storage\.objects",
        )
        self.assertNotRegex(
            migration,
            r"\b(delete\s+from|truncate|drop\s+table|drop\s+column)\b",
        )

    def test_metadata_insert_migration_repairs_schema_without_rewriting_rows(self):
        migration = (
            Path(photo_storage.__file__).parent
            / "supabase"
            / "migrations"
            / "20261110200000_repair_photo_metadata_insert.sql"
        ).read_text(encoding="utf-8").lower()

        for expected in (
            "('id', 'uuid')",
            "('owner_session_hash', 'text')",
            "('storage_path', 'text')",
            "('content_type', 'text')",
            "('byte_size', 'bigint')",
            "('width', 'integer')",
            "('height', 'integer')",
            "('created_at', 'timestamp with time zone')",
            "add column if not exists training_consent_at timestamptz",
            "alter column consented_at drop not null",
            "alter column training_consent_at drop not null",
            "create unique index dermavision_photos_storage_path_uidx",
            "grant select, insert, update, delete",
            "notify pgrst, 'reload schema'",
        ):
            self.assertIn(expected, migration)
        self.assertNotRegex(
            migration,
            r"\b(delete\s+from|truncate|drop\s+table|drop\s+column|update\s+public\.dermavision_photos)\b",
        )

    def test_training_consent_forward_migration_repairs_column_and_schema_cache(self):
        migration = (
            Path(photo_storage.__file__).parent
            / "supabase"
            / "migrations"
            / "20261111000000_repair_photo_training_consent_column.sql"
        ).read_text(encoding="utf-8").lower()

        self.assertIn("add column if not exists training_consent_at timestamptz", migration)
        self.assertIn("alter column training_consent_at drop not null", migration)
        self.assertIn("notify pgrst, 'reload schema'", migration)
        self.assertNotRegex(
            migration,
            r"\b(delete\s+from|truncate|drop\s+table|drop\s+column|update\s+public\.dermavision_photos)\b",
        )

    def test_invalid_session_is_rejected_before_database_access(self):
        with patch.object(photo_storage, "_request_supabase") as request:
            with self.assertRaises(HTTPException) as raised:
                photo_storage.list_photos("invalid")
        self.assertEqual(raised.exception.status_code, 401)
        request.assert_not_called()

    def test_upload_does_not_require_model_development_consent(self):
        created_at = "2026-10-29T00:00:00+00:00"

        def request(method, path, **kwargs):
            if path.startswith("/storage/"):
                return fake_response(200)
            metadata = kwargs["json_body"]
            return fake_response(
                201,
                json_body=[{**metadata, "created_at": created_at}],
            )

        with patch.object(photo_storage, "_request_supabase", side_effect=request):
            result = photo_storage.upload_photo(
                make_upload(), session_id=SESSION_ID
            )
        self.assertTrue(result["saved"])
        self.assertEqual(result["photo"]["created_at"], created_at)

    def test_upload_rejects_mime_mismatch_and_invalid_image_contents(self):
        with self.assertRaises(HTTPException) as mismatch:
            photo_storage.upload_photo(
                make_upload("PNG", "image/jpeg"), session_id=SESSION_ID
            )
        self.assertEqual(mismatch.exception.status_code, 415)
        invalid = UploadFile(
            file=BytesIO(b"not an image"), filename="portrait.jpg",
            headers=Headers({"content-type": "image/jpeg"}),
        )
        with self.assertRaises(HTTPException) as contents:
            photo_storage.upload_photo(invalid, session_id=SESSION_ID)
        self.assertEqual(contents.exception.status_code, 422)

    def test_upload_rejects_oversized_content_before_storage(self):
        oversized = UploadFile(
            file=BytesIO(b"x" * (photo_storage.MAX_UPLOAD_BYTES + 1)),
            filename="portrait.jpg", headers=Headers({"content-type": "image/jpeg"}),
        )
        with patch.object(photo_storage, "_request_supabase") as request:
            with self.assertRaises(HTTPException) as raised:
                photo_storage.upload_photo(oversized, session_id=SESSION_ID)
        self.assertEqual(raised.exception.status_code, 413)
        request.assert_not_called()

    def test_success_requires_storage_and_metadata_persistence(self):
        def request(method, path, **kwargs):
            if path.startswith("/storage/"):
                return fake_response(200)
            metadata = kwargs["json_body"]
            return fake_response(201, json_body=[{**metadata, "created_at": "created"}])

        with patch.object(photo_storage, "_request_supabase", side_effect=request) as request_mock:
            result = photo_storage.upload_photo(make_upload(), session_id=SESSION_ID)
        self.assertTrue(result["saved"])
        self.assertEqual(request_mock.call_count, 2)
        self.assertEqual(result["photo"]["storage_path"].rsplit(".", 1)[1], "jpg")
        metadata = request_mock.call_args_list[1].kwargs["json_body"]
        self.assertEqual(metadata["owner_session_hash"], photo_storage._session_owner(SESSION_ID))
        self.assertIsNone(metadata["consented_at"])
        self.assertIsNone(metadata["training_consent_at"])
        self.assertEqual(
            request_mock.call_args_list[0].args[1].endswith(
                result["photo"]["storage_path"]
            ),
            True,
        )

    def test_training_opt_in_is_recorded_separately_from_storage_consent(self):
        def request(method, path, **kwargs):
            if path.startswith("/storage/"):
                return fake_response(200)
            metadata = kwargs["json_body"]
            return fake_response(201, json_body=[{**metadata, "created_at": "created"}])

        with patch.object(photo_storage, "_request_supabase", side_effect=request) as request_mock:
            photo_storage.upload_photo(
                make_upload(), session_id=SESSION_ID, training_consent=True
            )
        metadata = request_mock.call_args_list[1].kwargs["json_body"]
        self.assertIsNotNone(metadata["training_consent_at"])
        self.assertIsNone(metadata["consented_at"])

    def test_training_consent_can_be_withdrawn_and_existing_labels_are_removed(self):
        owner_hash = photo_storage._session_owner(SESSION_ID)
        row = {
            "id": str(PHOTO_ID),
            "owner_session_hash": owner_hash,
            "training_consent_at": "2026-10-29T00:00:00Z",
        }
        with (
            patch.object(
                photo_storage,
                "_request_supabase",
                side_effect=[
                    fake_response(200, json_body=[row]),
                    fake_response(200, json_body=[{**row, "training_consent_at": None}]),
                    fake_response(204),
                ],
            ) as request,
            patch(
                "training_dataset.purge_photo_exports",
                return_value={"restart_required": False},
            ) as purge,
        ):
            result = photo_storage.revoke_training_consent(PHOTO_ID, SESSION_ID)

        self.assertTrue(result["revoked"])
        self.assertEqual(request.call_args_list[1].kwargs["json_body"], {
            "training_consent_at": None,
        })
        self.assertEqual(
            request.call_args_list[2].args[1],
            "/rest/v1/dermavision_verified_labels",
        )
        purge.assert_called_once_with(PHOTO_ID)

    def test_optional_training_consent_can_be_granted_after_photo_storage(self):
        owner_hash = photo_storage._session_owner(SESSION_ID)
        row = {
            "id": str(PHOTO_ID),
            "owner_session_hash": owner_hash,
            "training_consent_at": None,
        }

        def request(method, path, **kwargs):
            if method == "GET":
                return fake_response(200, json_body=[row])
            return fake_response(
                200, json_body=[{**row, **kwargs["json_body"]}]
            )

        with patch.object(
            photo_storage,
            "_request_supabase",
            side_effect=request,
        ) as request:
            result = photo_storage.grant_training_consent(PHOTO_ID, SESSION_ID)

        self.assertTrue(result["granted"])
        self.assertEqual(
            request.call_args_list[1].kwargs["json_body"]["training_consent_at"],
            result["training_consent_at"],
        )
        self.assertEqual(
            request.call_args_list[1].kwargs["params"]["owner_session_hash"],
            f"eq.{owner_hash}",
        )

    def test_analysis_bytes_are_loaded_from_the_owned_storage_object(self):
        owner_hash = photo_storage._session_owner(SESSION_ID)
        row = {
            "id": str(PHOTO_ID),
            "owner_session_hash": owner_hash,
            "storage_path": f"{owner_hash[:16]}/{PHOTO_ID}.jpg",
            "content_type": "image/jpeg",
        }
        with patch.object(photo_storage, "_request_supabase", side_effect=[
            fake_response(200, json_body=[row]),
            fake_response(200, content=b"exact-stored-photo"),
        ]) as request:
            content, content_type = photo_storage.get_photo_bytes_for_analysis(
                PHOTO_ID, SESSION_ID
            )
        self.assertEqual(content, b"exact-stored-photo")
        self.assertEqual(content_type, "image/jpeg")
        self.assertIn(row["storage_path"], request.call_args_list[1].args[1])

    def test_analysis_result_requires_a_confirmed_database_update(self):
        row = {"id": str(PHOTO_ID), "analyzed_at": "2026-10-29T00:00:00+00:00"}
        analysis = {"predicted_category": "Redness", "predictions": []}
        with patch.object(
            photo_storage,
            "_request_supabase",
            return_value=fake_response(200, json_body=[row]),
        ) as request:
            result = photo_storage.persist_photo_analysis(
                PHOTO_ID, SESSION_ID, analysis, "model:sha256"
            )
        self.assertTrue(result["analysis_saved"])
        self.assertEqual(result["id"], str(PHOTO_ID))
        self.assertEqual(
            request.call_args.kwargs["json_body"]["analysis_result"], analysis
        )
        self.assertEqual(
            request.call_args.kwargs["json_body"]["analysis_model_version"],
            "model:sha256",
        )

    def test_metadata_failure_cleans_up_object_and_never_reports_success(self):
        def request(method, path, **kwargs):
            if method == "POST" and path.startswith("/storage/"):
                return fake_response(200)
            if method == "POST":
                raise photo_storage.PhotoStorageError(
                    "metadata failed",
                    upstream_diagnostic=(
                        "PGRST204: Could not find training_consent_at"
                    ),
                )
            return fake_response(204)
        with patch.object(photo_storage, "_request_supabase", side_effect=request) as mocked:
            with self.assertRaises(HTTPException) as raised:
                photo_storage.upload_photo(make_upload(), session_id=SESSION_ID)
        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("PGRST204", raised.exception.detail)
        self.assertEqual(mocked.call_count, 4)
        self.assertEqual(
            mocked.call_args_list[2].kwargs["params"]["owner_session_hash"],
            f"eq.{photo_storage._session_owner(SESSION_ID)}",
        )
        self.assertEqual(mocked.call_args_list[-1].args[0], "DELETE")

    def test_upload_reports_when_partial_data_cleanup_cannot_be_confirmed(self):
        def request(method, path, **kwargs):
            if method == "POST" and path.startswith("/storage/"):
                return fake_response(200)
            if method == "POST":
                raise photo_storage.PhotoStorageError("metadata failed")
            raise photo_storage.PhotoStorageError("cleanup failed")

        with patch.object(photo_storage, "_request_supabase", side_effect=request):
            with self.assertRaises(HTTPException) as raised:
                photo_storage.upload_photo(make_upload(), session_id=SESSION_ID)

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("Partial cleanup could not be confirmed", raised.exception.detail)

    def test_other_session_cannot_retrieve_or_delete(self):
        with patch.object(photo_storage, "_request_supabase", return_value=fake_response(200, json_body=[])):
            with self.assertRaises(HTTPException) as retrieve_error:
                photo_storage.retrieve_photo(PHOTO_ID, "t" * 43)
            with self.assertRaises(HTTPException) as delete_error:
                photo_storage.delete_photo(PHOTO_ID, "t" * 43)
        self.assertEqual(retrieve_error.exception.status_code, 404)
        self.assertEqual(delete_error.exception.status_code, 404)

    def test_retrieval_is_private_and_disables_caching(self):
        owner_hash = photo_storage._session_owner(SESSION_ID)
        row = {
            "id": str(PHOTO_ID), "owner_session_hash": owner_hash,
            "storage_path": f"{owner_hash[:16]}/{PHOTO_ID}.jpg", "content_type": "image/jpeg",
        }
        with patch.object(photo_storage, "_request_supabase", side_effect=[
            fake_response(200, json_body=[row]), fake_response(200, content=b"private-image")
        ]):
            result = photo_storage.retrieve_photo(PHOTO_ID, SESSION_ID)
        self.assertEqual(result.body, b"private-image")
        self.assertEqual(result.headers["cache-control"], "private, no-store, max-age=0")
        self.assertEqual(result.headers["x-content-type-options"], "nosniff")

    def test_retrieval_failure_does_not_leak_storage_error_details(self):
        owner_hash = photo_storage._session_owner(SESSION_ID)
        row = {
            "owner_session_hash": owner_hash,
            "storage_path": f"{owner_hash[:16]}/{PHOTO_ID}.jpg",
            "content_type": "image/jpeg",
        }
        with patch.object(photo_storage, "_request_supabase", side_effect=[
            fake_response(200, json_body=[row]),
            photo_storage.PhotoStorageError("private endpoint details"),
        ]):
            with self.assertRaises(HTTPException) as raised:
                photo_storage.retrieve_photo(PHOTO_ID, SESSION_ID)
        self.assertEqual(raised.exception.status_code, 503)
        self.assertNotIn("private endpoint details", raised.exception.detail)

    def test_delete_removes_object_and_owned_metadata(self):
        owner_hash = photo_storage._session_owner(SESSION_ID)
        row = {
            "owner_session_hash": owner_hash,
            "storage_path": f"{owner_hash[:16]}/{PHOTO_ID}.jpg",
        }
        with patch.object(photo_storage, "_request_supabase", side_effect=[
            fake_response(200, json_body=[row]), fake_response(204), fake_response(204)
        ]) as request:
            result = photo_storage.delete_photo(PHOTO_ID, SESSION_ID)
        self.assertEqual(
            result,
            {"deleted": True, "model_rollback_required": False},
        )
        self.assertIn("/storage/v1/object/", request.call_args_list[1].args[1])
        self.assertEqual(
            request.call_args_list[2].kwargs["params"]["owner_session_hash"],
            f"eq.{owner_hash}",
        )

    def test_storage_failure_returns_service_unavailable(self):
        def request(method, path, **kwargs):
            if method == "POST" and path.startswith("/storage/"):
                raise photo_storage.PhotoStorageError("storage unavailable")
            self.fail(f"Unexpected cleanup or metadata request: {method} {path}")

        with patch.object(
            photo_storage, "_request_supabase", side_effect=request
        ) as request_mock:
            with self.assertRaises(HTTPException) as raised:
                photo_storage.upload_photo(make_upload(), session_id=SESSION_ID)
        self.assertEqual(raised.exception.status_code, 503)
        request_mock.assert_called_once()

    def test_uncertain_storage_upload_is_verified_before_cleanup(self):
        uploaded_bytes = None
        calls = []

        def request(method, path, **kwargs):
            nonlocal uploaded_bytes
            calls.append((method, path))
            if method == "POST" and path.startswith("/storage/"):
                uploaded_bytes = kwargs["content"]
                raise photo_storage.PhotoStorageError(
                    "response timed out", outcome_unknown=True
                )
            if method == "GET" and path.startswith("/storage/"):
                return fake_response(200, content=uploaded_bytes)
            if method == "DELETE":
                return fake_response(204)
            self.fail(f"Unexpected Supabase request: {method} {path}")

        with patch.object(photo_storage, "_request_supabase", side_effect=request):
            with self.assertRaises(HTTPException) as raised:
                photo_storage.upload_photo(make_upload(), session_id=SESSION_ID)

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual([method for method, _ in calls], ["POST", "GET", "DELETE", "DELETE"])

    def test_uncertain_upload_preserves_different_existing_storage_object(self):
        calls = []

        def request(method, path, **kwargs):
            calls.append((method, path))
            if method == "POST" and path.startswith("/storage/"):
                raise photo_storage.PhotoStorageError(
                    "response timed out", outcome_unknown=True
                )
            if method == "GET" and path.startswith("/storage/"):
                return fake_response(200, content=b"pre-existing object")
            self.fail(f"Unexpected cleanup of an existing object: {method} {path}")

        with patch.object(photo_storage, "_request_supabase", side_effect=request):
            with self.assertRaises(HTTPException) as raised:
                photo_storage.upload_photo(make_upload(), session_id=SESSION_ID)

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual([method for method, _ in calls], ["POST", "GET"])

    def test_delete_failure_is_not_reported_as_success(self):
        owner_hash = photo_storage._session_owner(SESSION_ID)
        row = {
            "owner_session_hash": owner_hash,
            "storage_path": f"{owner_hash[:16]}/{PHOTO_ID}.jpg",
        }
        with patch.object(photo_storage, "_request_supabase", side_effect=[
            fake_response(200, json_body=[row]),
            photo_storage.PhotoStorageError("delete failed"),
        ]):
            with self.assertRaises(HTTPException) as raised:
                photo_storage.delete_photo(PHOTO_ID, SESSION_ID)
        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
