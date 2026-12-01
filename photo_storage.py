from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx
from dotenv import load_dotenv
from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

load_dotenv(Path(__file__).with_name(".env"), override=False)

logger = logging.getLogger("uvicorn.error")
router = APIRouter(prefix="/api/photos", tags=["photos"])
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MIN_IMAGE_DIMENSION = 160
DEFAULT_BUCKET = "dermavision-photos"
SESSION_PATTERN = re.compile(r"^[A-Za-z0-9_-]{43}$")
STORAGE_PATH_PATTERN = re.compile(
    r"^[a-f0-9]{16}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.(jpg|png|webp)$"
)
IMAGE_FORMATS = {
    "image/jpeg": ("JPEG", "jpg"),
    "image/png": ("PNG", "png"),
    "image/webp": ("WEBP", "webp"),
}


class PhotoStorageError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        outcome_unknown: bool = False,
        upstream_diagnostic: str | None = None,
    ):
        super().__init__(message)
        self.outcome_unknown = outcome_unknown
        self.upstream_diagnostic = upstream_diagnostic


def _supabase_settings() -> tuple[str, str, str]:
    supabase_url = os.getenv("SUPABASE_URL", "").rstrip("/")
    service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
    bucket = os.getenv("SUPABASE_PHOTOS_BUCKET", DEFAULT_BUCKET)
    parsed_url = urlsplit(supabase_url)
    if (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.netloc
        or not service_role_key
        or not re.fullmatch(r"[A-Za-z0-9_-]+", bucket)
    ):
        raise HTTPException(
            status_code=503,
            detail="Private photo storage is not configured on this server.",
        )
    return supabase_url, service_role_key, bucket


def _request_supabase(
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    json_body: dict[str, object] | None = None,
    content: bytes | None = None,
    acceptable_statuses: tuple[int, ...] = (200, 201, 204),
) -> httpx.Response:
    supabase_url, service_role_key, _ = _supabase_settings()
    request_headers = {
        "apikey": service_role_key,
        "Authorization": "Bearer " + service_role_key,
        "Accept": "application/json",
        **(headers or {}),
    }
    try:
        response = httpx.request(
            method,
            f"{supabase_url}{path}",
            headers=request_headers,
            params=params,
            json=json_body,
            content=content,
            timeout=15.0,
        )
    except httpx.HTTPError as exc:
        logger.warning(
            "Supabase request failed before receiving a response (%s).",
            type(exc).__name__,
        )
        raise PhotoStorageError(
            "Supabase photo storage request failed.",
            outcome_unknown=True,
        ) from exc
    if response.status_code not in acceptable_statuses:
        error_code = None
        error_message = None
        try:
            error_payload = response.json()
            if isinstance(error_payload, dict):
                error_code = error_payload.get("code")
                error_message = error_payload.get("message")
        except (ValueError, TypeError):
            pass
        if path.startswith("/storage/"):
            operation = "storage"
        elif path.startswith("/rest/v1/dermavision_photos"):
            operation = "photo_metadata"
        else:
            operation = "supabase_api"
        logger.error(
            "Supabase %s request returned HTTP %d%s%s.",
            operation,
            response.status_code,
            f" (code {error_code})" if isinstance(error_code, str) else "",
            f": {error_message}" if isinstance(error_message, str) else "",
        )
        upstream_diagnostic = None
        if isinstance(error_code, str) and isinstance(error_message, str):
            upstream_diagnostic = re.sub(
                r"\s+",
                " ",
                f"{error_code}: {error_message}",
            )[:500]
        raise PhotoStorageError(
            "Supabase photo storage request failed.",
            outcome_unknown=(
                method == "POST"
                and path.startswith("/storage/")
                and response.status_code >= 500
            ),
            upstream_diagnostic=upstream_diagnostic,
        )
    return response


def _session_owner(session_id: str | None) -> str:
    if session_id is None or not SESSION_PATTERN.fullmatch(session_id):
        raise HTTPException(status_code=401, detail="A valid photo session is required.")
    return hashlib.sha256(session_id.encode("ascii")).hexdigest()


def _validate_photo(image: UploadFile) -> tuple[bytes, str, int, int, str]:
    content_type = image.content_type or ""
    expected_format = IMAGE_FORMATS.get(content_type)
    if expected_format is None:
        raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WEBP portrait.")
    raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 15 MB limit.")
    try:
        with Image.open(BytesIO(raw)) as decoded:
            if decoded.format != expected_format[0]:
                raise HTTPException(
                    status_code=415,
                    detail="The image contents do not match the declared file type.",
                )
            width, height = decoded.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise HTTPException(
                    status_code=422,
                    detail="Portrait must be at least 160 × 160 pixels.",
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=422,
                    detail="Portrait exceeds the 16 megapixel limit.",
                )
            decoded.verify()
        with Image.open(BytesIO(raw)) as decoded:
            decoded.load()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=422, detail="Invalid image data.") from exc
    return raw, content_type, width, height, expected_format[1]


def _storage_object_path(bucket: str, storage_path: str) -> str:
    if not STORAGE_PATH_PATTERN.fullmatch(storage_path):
        raise PhotoStorageError("Stored photo metadata is invalid.")
    return f"/storage/v1/object/{quote(bucket, safe='')}/{quote(storage_path, safe='/')}"


def _metadata_rows(response: httpx.Response) -> list[dict[str, object]]:
    try:
        payload = response.json()
    except (ValueError, TypeError) as exc:
        raise PhotoStorageError("Supabase returned invalid photo metadata.") from exc
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise PhotoStorageError("Supabase returned invalid photo metadata.")
    return payload


def _find_owned_photo(photo_id: uuid.UUID, owner_hash: str) -> dict[str, object]:
    try:
        response = _request_supabase(
            "GET",
            "/rest/v1/dermavision_photos",
            params={
                "select": "id,owner_session_hash,storage_path,content_type,byte_size,width,height,created_at,training_consent_at",
                "id": f"eq.{photo_id}",
                "owner_session_hash": f"eq.{owner_hash}",
            },
        )
        rows = _metadata_rows(response)
    except PhotoStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail="Photo metadata is temporarily unavailable.",
        ) from exc
    if not rows or rows[0].get("owner_session_hash") != owner_hash:
        raise HTTPException(status_code=404, detail="Photo not found.")
    return rows[0]


def get_photo_bytes_for_analysis(
    photo_id: uuid.UUID, session_id: str | None
) -> tuple[bytes, str]:
    owner_hash = _session_owner(session_id)
    _, _, bucket = _supabase_settings()
    photo = _find_owned_photo(photo_id, owner_hash)
    content_type = photo.get("content_type")
    storage_path = photo.get("storage_path")
    if content_type not in IMAGE_FORMATS or not isinstance(storage_path, str):
        raise HTTPException(status_code=503, detail="Stored photo metadata is invalid.")
    try:
        response = _request_supabase(
            "GET", _storage_object_path(bucket, storage_path)
        )
    except PhotoStorageError as exc:
        raise HTTPException(
            status_code=503, detail="Stored photo is temporarily unavailable."
        ) from exc
    return response.content, content_type


def persist_photo_analysis(
    photo_id: uuid.UUID,
    session_id: str | None,
    analysis_result: dict[str, object],
    model_version: str,
) -> dict[str, object]:
    owner_hash = _session_owner(session_id)
    if not model_version:
        raise HTTPException(status_code=503, detail="The analysis model version is unavailable.")
    analyzed_at = datetime.now(timezone.utc).isoformat()
    try:
        response = _request_supabase(
            "PATCH",
            "/rest/v1/dermavision_photos",
            params={
                "id": f"eq.{photo_id}",
                "owner_session_hash": f"eq.{owner_hash}",
            },
            headers={"Prefer": "return=representation"},
            json_body={
                "analysis_result": analysis_result,
                "analysis_model_version": model_version,
                "analyzed_at": analyzed_at,
            },
        )
        rows = _metadata_rows(response)
    except PhotoStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail="Analysis ran, but its result could not be saved with the photo.",
        ) from exc
    if not rows or rows[0].get("id") != str(photo_id):
        raise HTTPException(
            status_code=503,
            detail="Analysis ran, but its result could not be linked to the photo.",
        )
    return {
        "id": str(photo_id),
        "model_version": model_version,
        "analyzed_at": rows[0].get("analyzed_at", analyzed_at),
        "analysis_saved": True,
    }


def _cleanup_failed_upload(
    photo_id: uuid.UUID, storage_path: str, owner_hash: str
) -> bool:
    cleanup_confirmed = True
    try:
        _request_supabase(
            "DELETE",
            "/rest/v1/dermavision_photos",
            params={
                "id": f"eq.{photo_id}",
                "owner_session_hash": f"eq.{owner_hash}",
            },
        )
    except (PhotoStorageError, HTTPException):
        logger.warning("Could not clean up photo metadata after a failed upload.")
        cleanup_confirmed = False
    try:
        _, _, bucket = _supabase_settings()
        _request_supabase(
            "DELETE",
            _storage_object_path(bucket, storage_path),
            acceptable_statuses=(200, 204, 404),
        )
    except (PhotoStorageError, HTTPException):
        logger.warning("Could not clean up a storage object after a failed upload.")
        cleanup_confirmed = False
    return cleanup_confirmed


def _cleanup_uncertain_storage_upload(
    photo_id: uuid.UUID,
    storage_path: str,
    owner_hash: str,
    raw: bytes,
) -> bool:
    try:
        _, _, bucket = _supabase_settings()
        response = _request_supabase(
            "GET",
            _storage_object_path(bucket, storage_path),
            acceptable_statuses=(200, 404),
        )
    except (PhotoStorageError, HTTPException):
        logger.warning("Could not verify an interrupted photo upload.")
        return False

    if response.status_code == 404 or response.content != raw:
        return True
    return _cleanup_failed_upload(photo_id, storage_path, owner_hash)


@router.post("/session")
def create_photo_session() -> dict[str, str]:
    _supabase_settings()
    return {"session_id": secrets.token_urlsafe(32)}


@router.get("")
def list_photos(
    session_id: str | None = Header(default=None, alias="X-DermaVision-Session"),
) -> dict[str, object]:
    owner_hash = _session_owner(session_id)
    _supabase_settings()
    try:
        response = _request_supabase(
            "GET",
            "/rest/v1/dermavision_photos",
            params={
                "select": "id,storage_path,content_type,byte_size,width,height,created_at,analysis_result,analysis_model_version,analyzed_at,training_consent_at",
                "owner_session_hash": f"eq.{owner_hash}",
                "order": "created_at.desc",
            },
        )
        return {"photos": _metadata_rows(response)}
    except PhotoStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail="Saved photos are temporarily unavailable.",
        ) from exc


@router.post("")
def upload_photo(
    image: UploadFile = File(...),
    session_id: str | None = Header(default=None, alias="X-DermaVision-Session"),
    training_consent: bool = Form(default=False),
) -> dict[str, object]:
    owner_hash = _session_owner(session_id)
    raw, content_type, width, height, extension = _validate_photo(image)
    _, _, bucket = _supabase_settings()
    photo_id = uuid.uuid4()
    storage_path = f"{owner_hash[:16]}/{photo_id}.{extension}"
    metadata = {
        "id": str(photo_id),
        "owner_session_hash": owner_hash,
        "storage_path": storage_path,
        "content_type": content_type,
        "byte_size": len(raw),
        "width": width,
        "height": height,
        "consented_at": None,
        "training_consent_at": (
            datetime.now(timezone.utc).isoformat()
            if training_consent is True
            else None
        ),
    }
    try:
        _request_supabase(
            "POST",
            _storage_object_path(bucket, storage_path),
            headers={"Content-Type": content_type, "x-upsert": "false"},
            content=raw,
        )
    except (PhotoStorageError, HTTPException) as exc:
        cleanup_confirmed = True
        if isinstance(exc, PhotoStorageError) and exc.outcome_unknown:
            cleanup_confirmed = _cleanup_uncertain_storage_upload(
                photo_id, storage_path, owner_hash, raw
            )
        cleanup_message = (
            ""
            if cleanup_confirmed
            else " Partial cleanup could not be confirmed; contact the service administrator before retrying."
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "Photo could not be uploaded to Supabase Storage. Check the "
                "network, private bucket, and backend permissions."
                + cleanup_message
            ),
        ) from exc
    try:
        metadata_response = _request_supabase(
            "POST",
            "/rest/v1/dermavision_photos",
            headers={"Prefer": "return=representation"},
            json_body=metadata,
        )
        rows = _metadata_rows(metadata_response)
    except (PhotoStorageError, HTTPException) as exc:
        cleanup_message = (
            ""
            if _cleanup_failed_upload(photo_id, storage_path, owner_hash)
            else " Partial cleanup could not be confirmed; contact the service administrator before retrying."
        )
        diagnostic_message = (
            f" Supabase metadata error: {exc.upstream_diagnostic}."
            if isinstance(exc, PhotoStorageError) and exc.upstream_diagnostic
            else ""
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "The photo reached Storage, but its database record could not "
                "be saved."
                + diagnostic_message
                + " Check the photo migration and database permissions."
                + cleanup_message
            ),
        ) from exc
    if (
        not rows
        or rows[0].get("id") != str(photo_id)
        or rows[0].get("storage_path") != storage_path
        or rows[0].get("owner_session_hash") != owner_hash
    ):
        cleanup_message = (
            ""
            if _cleanup_failed_upload(photo_id, storage_path, owner_hash)
            else " Partial cleanup could not be confirmed; contact the service administrator before retrying."
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "The photo reached Storage, but its database record could not "
                "be confirmed."
                + cleanup_message
            ),
        )
    return {
        "saved": True,
        "photo": {
            "id": str(photo_id),
            "content_type": content_type,
            "byte_size": len(raw),
            "width": width,
            "height": height,
            "created_at": rows[0].get("created_at"),
            "storage_path": storage_path,
        },
    }


@router.delete("/{photo_id}/training-consent")
def revoke_training_consent(
    photo_id: uuid.UUID,
    session_id: str | None = Header(default=None, alias="X-DermaVision-Session"),
) -> dict[str, object]:
    owner_hash = _session_owner(session_id)
    _find_owned_photo(photo_id, owner_hash)
    try:
        response = _request_supabase(
            "PATCH",
            "/rest/v1/dermavision_photos",
            params={
                "id": f"eq.{photo_id}",
                "owner_session_hash": f"eq.{owner_hash}",
            },
            headers={"Prefer": "return=representation"},
            json_body={"training_consent_at": None},
        )
        rows = _metadata_rows(response)
        if not rows or rows[0].get("id") != str(photo_id):
            raise PhotoStorageError("Training consent update was not confirmed.")
    except PhotoStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail="Training consent could not be withdrawn. Please retry.",
        ) from exc
    try:
        _request_supabase(
            "DELETE",
            "/rest/v1/dermavision_verified_labels",
            params={"photo_id": f"eq.{photo_id}"},
        )
        from training_dataset import purge_photo_exports

        dataset_cleanup = purge_photo_exports(photo_id)
    except (PhotoStorageError, RuntimeError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Training consent was withdrawn, but existing dataset copies could not be fully revoked. Contact the service administrator to complete cleanup.",
        ) from exc
    return {
        "revoked": True,
        "model_rollback_required": dataset_cleanup.get("restart_required") is True,
    }


@router.post("/{photo_id}/training-consent")
def grant_training_consent(
    photo_id: uuid.UUID,
    session_id: str | None = Header(default=None, alias="X-DermaVision-Session"),
) -> dict[str, object]:
    owner_hash = _session_owner(session_id)
    _find_owned_photo(photo_id, owner_hash)
    consented_at = datetime.now(timezone.utc).isoformat()
    try:
        response = _request_supabase(
            "PATCH",
            "/rest/v1/dermavision_photos",
            params={
                "id": f"eq.{photo_id}",
                "owner_session_hash": f"eq.{owner_hash}",
            },
            headers={"Prefer": "return=representation"},
            json_body={"training_consent_at": consented_at},
        )
        rows = _metadata_rows(response)
    except PhotoStorageError as exc:
        raise HTTPException(
            status_code=503,
            detail="Optional model-development consent could not be saved.",
        ) from exc
    if (
        not rows
        or rows[0].get("id") != str(photo_id)
        or rows[0].get("training_consent_at") is None
    ):
        raise HTTPException(
            status_code=503,
            detail="Optional model-development consent could not be confirmed.",
        )
    return {"granted": True, "training_consent_at": rows[0]["training_consent_at"]}


@router.get("/{photo_id}")
def retrieve_photo(
    photo_id: uuid.UUID,
    session_id: str | None = Header(default=None, alias="X-DermaVision-Session"),
) -> Response:
    owner_hash = _session_owner(session_id)
    _, _, bucket = _supabase_settings()
    photo = _find_owned_photo(photo_id, owner_hash)
    content_type = photo.get("content_type")
    storage_path = photo.get("storage_path")
    if content_type not in IMAGE_FORMATS or not isinstance(storage_path, str):
        raise HTTPException(status_code=503, detail="Stored photo metadata is invalid.")
    try:
        stored = _request_supabase("GET", _storage_object_path(bucket, storage_path))
    except PhotoStorageError as exc:
        raise HTTPException(status_code=503, detail="Stored photo is temporarily unavailable.") from exc
    extension = IMAGE_FORMATS[content_type][1]
    return Response(
        content=stored.content,
        media_type=content_type,
        headers={
            "Cache-Control": "private, no-store, max-age=0",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
            "Content-Disposition": f'inline; filename="{photo_id}.{extension}"',
        },
    )


@router.delete("/{photo_id}")
def delete_photo(
    photo_id: uuid.UUID,
    session_id: str | None = Header(default=None, alias="X-DermaVision-Session"),
) -> dict[str, object]:
    owner_hash = _session_owner(session_id)
    _, _, bucket = _supabase_settings()
    photo = _find_owned_photo(photo_id, owner_hash)
    storage_path = photo.get("storage_path")
    if not isinstance(storage_path, str):
        raise HTTPException(status_code=503, detail="Stored photo metadata is invalid.")
    try:
        from training_dataset import purge_photo_exports

        dataset_cleanup = purge_photo_exports(photo_id)
    except (PhotoStorageError, RuntimeError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Photo deletion is paused because its opt-in training copies could not be revoked.",
        ) from exc
    try:
        _request_supabase(
            "DELETE",
            _storage_object_path(bucket, storage_path),
            acceptable_statuses=(200, 204, 404),
        )
        _request_supabase(
            "DELETE",
            "/rest/v1/dermavision_photos",
            params={"id": f"eq.{photo_id}", "owner_session_hash": f"eq.{owner_hash}"},
        )
    except (PhotoStorageError, HTTPException) as exc:
        raise HTTPException(status_code=503, detail="Photo could not be deleted. Please retry.") from exc
    return {
        "deleted": True,
        "model_rollback_required": dataset_cleanup.get("restart_required") is True,
    }
