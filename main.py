import base64
import binascii
import hashlib
import json
import logging
from threading import Lock
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any
import uuid

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.datastructures import UploadFile as StarletteUploadFile
import numpy as np
import cv2
from acne_volume_index import (
    calculate_acne_volume_index,
    validate_acne_detections,
)
from acne_detector import DEFAULT_CONFIDENCE
from hybrid_skin_analysis import (
    assess_face_map_quality,
    build_landmark_skin_mask,
    transfer_maps_to_uv,
)
from feature_heatmaps import colorize_feature_map, validate_localized_map
from skin_five_classifier import MODEL_PATH as SKIN_FIVE_MODEL_PATH
from skin_five_classifier import get_model as load_skin_five_model
from skin_five_classifier import predict_skin_categories
from skin_five_classifier import validate_model as validate_skin_five_model
from pigmentation_inference import (
    DEFAULT_CHECKPOINT as FEATURE_ATTENTION_CHECKPOINT,
    FEATURE_CAM_CLASSES,
    FEATURE_CAM_SCORE_THRESHOLD,
    class_attention_maps,
    load_checkpoint as load_feature_attention_checkpoint,
    predict_category,
    restore_attention_to_source,
)
from recommendation_rag import (
    CONCERNS as RECOMMENDATION_CONCERNS,
    RecommendationService,
    get_recommendation_service,
)
from photo_storage import (
    get_photo_bytes_for_analysis,
    persist_photo_analysis,
    router as photo_storage_router,
)
from nearby_clinics import router as nearby_clinics_router
SKIN_MODEL_PATH = FEATURE_ATTENTION_CHECKPOINT
logger = logging.getLogger("uvicorn.error")
logger.setLevel(logging.INFO)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_RECONSTRUCTION_PIXELS = 16_000_000
MAX_FACE_UV_PROJECTION_BYTES = 4 * 1024 * 1024
ACNE_MARKER_MAX_RADIUS_PX = 12
FEATURE_MAP_NAMES = ("pigmentation", "pores", "wrinkles", "redness")
FEATURE_CLASS_MAPPING = {
    "pigmentation": "pigmentation",
    "pores": "pores",
    "wrinkles": "wrinkles",
    "redness": "Redness",
}
FEATURE_CAM_CLASS_TO_CHANNEL = {
    class_name: channel_name
    for channel_name, class_name in FEATURE_CLASS_MAPPING.items()
}
if set(FEATURE_CAM_CLASS_TO_CHANNEL) != set(FEATURE_CAM_CLASSES):
    raise RuntimeError(
        "Feature channel mapping does not match the trained checkpoint classes."
    )
feature_attention_model: Any | None = None
feature_attention_labels: list[str] = []
feature_attention_error = "No trained face-image spatial model is available for approximate attention."
feature_attention_model_version = ""
feature_attention_lock = Lock()
skin_classifier: Any | None = None
skin_labels: list[str] = []
skin_evaluation: dict[str, Any] = {}
acne_detector: Any | None = None
skin_five_model: Any | None = None
skin_five_model_error = "The five-category classifier is not configured."


def _checkpoint_version(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"{path.name}:{digest.hexdigest()}"


@asynccontextmanager
async def lifespan(_: FastAPI):
    global skin_classifier, skin_labels, skin_evaluation, acne_detector
    global skin_five_model, skin_five_model_error
    global feature_attention_model, feature_attention_labels, feature_attention_error
    global feature_attention_model_version

    if SKIN_FIVE_MODEL_PATH.is_file():
        try:
            skin_five_model = load_skin_five_model()
            class_mapping = validate_skin_five_model(skin_five_model)
            skin_five_model_error = ""
            logger.info(
                "Loaded five-category image classifier with labels %s",
                class_mapping,
            )
        except Exception as exc:
            skin_five_model = None
            skin_five_model_error = "The five-category classifier could not be loaded."
            logger.exception("Could not load five-category image classifier: %s", exc)
    else:
        skin_five_model = None
        skin_five_model_error = "The five-category classifier checkpoint is missing."

    if FEATURE_ATTENTION_CHECKPOINT.is_file():
        try:
            (
                feature_attention_model,
                feature_attention_labels,
                checkpoint_metadata,
            ) = load_feature_attention_checkpoint(FEATURE_ATTENTION_CHECKPOINT, "cpu")
            feature_attention_model_version = _checkpoint_version(
                FEATURE_ATTENTION_CHECKPOINT
            )
            skin_classifier = feature_attention_model
            skin_labels = feature_attention_labels
            evaluation_path = FEATURE_ATTENTION_CHECKPOINT.with_name(
                "evaluation_report.json"
            )
            skin_evaluation = {
                "validation": checkpoint_metadata.get("validation_metrics", {}),
                "test": {},
            }
            if evaluation_path.is_file():
                try:
                    evaluation_report = json.loads(
                        evaluation_path.read_text(encoding="utf-8")
                    )
                    skin_evaluation["test"] = evaluation_report.get(
                        "test_metrics", {}
                    )
                except (OSError, json.JSONDecodeError):
                    logger.exception(
                        "Could not load category classifier evaluation report"
                    )
            feature_attention_error = ""
            logger.info(
                "Loaded feature-attention classifier %s with labels %s",
                FEATURE_ATTENTION_CHECKPOINT,
                feature_attention_labels,
            )
            logger.info(
                "Using the same checkpoint for image-category scores with labels %s",
                skin_labels,
            )
            logger.info(
                "Feature-attention classifier best epoch=%s validation metrics=%s",
                checkpoint_metadata.get("best_epoch"),
                checkpoint_metadata.get("validation_metrics"),
            )
        except Exception:
            feature_attention_model = None
            feature_attention_labels = []
            feature_attention_error = "The trained feature-attention checkpoint could not be loaded."
            feature_attention_model_version = ""
            skin_classifier = None
            skin_labels = []
            skin_evaluation = {}
            logger.exception("Could not load feature-attention checkpoint")
    else:
        feature_attention_model = None
        feature_attention_labels = []
        feature_attention_error = "The trained feature-attention checkpoint is missing."
        feature_attention_model_version = ""
        skin_classifier = None
        skin_labels = []
        skin_evaluation = {}

    try:
        from acne_detector import AcneDetector

        acne_detector = AcneDetector()
        acne_detector.initialize()
        status = acne_detector.capability()
        if status["available"]:
            logger.info("Loaded configured acne detector with class mapping %s", status["class_mapping"])
        else:
            logger.info("Acne detector unavailable: %s", status["reason"])
    except Exception:
        acne_detector = None
        logger.exception("Could not initialize optional acne detector")

    yield


app = FastAPI(title="DermaVision API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(photo_storage_router)
app.include_router(nearby_clinics_router)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    _: Request, exc: StarletteHTTPException
) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse(status_code=exc.status_code, content={"detail": detail})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _: Request, __: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request."},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled request error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error."},
    )


class AnalyzeRequest(BaseModel):
    image: str
    mediaType: str


class TreatmentRecommendationRequest(BaseModel):
    concern: str


def _decode_image(image_bytes: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()
            oriented_image = ImageOps.exif_transpose(image)
            if oriented_image.mode in ("RGBA", "LA") or (
                oriented_image.mode == "P" and "transparency" in oriented_image.info
            ):
                rgba_image = oriented_image.convert("RGBA")
                background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
                return Image.alpha_composite(background, rgba_image).convert("RGB")
            return oriented_image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Invalid image data.") from exc


def _decode_analysis_image(encoded_image: str) -> Image.Image:
    if encoded_image.startswith("data:"):
        raise HTTPException(
            status_code=422,
            detail="The image must be base64 without a data URL prefix.",
        )
    if len(encoded_image) > ((MAX_UPLOAD_BYTES + 2) // 3) * 4:
        raise HTTPException(status_code=413, detail="Image exceeds the 20 MB limit.")
    try:
        image_bytes = base64.b64decode(encoded_image, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Invalid base64 image data.") from exc
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 20 MB limit.")
    return _decode_image(image_bytes)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "healthy" if skin_classifier is not None else "model_missing",
        "model_loaded": skin_classifier is not None,
        "skin_category_model_loaded": skin_classifier is not None,
        "five_category_model_loaded": skin_five_model is not None,
    }


@app.get("/api/treatment-recommendations/capabilities")
def treatment_recommendation_capabilities() -> dict[str, Any]:
    return get_recommendation_service().capabilities()


@app.post("/api/treatment-recommendations")
def treatment_recommendations(
    request: TreatmentRecommendationRequest,
) -> dict[str, Any]:
    if request.concern not in RECOMMENDATION_CONCERNS:
        raise HTTPException(
            status_code=422,
            detail=f"Concern must be one of: {', '.join(RECOMMENDATION_CONCERNS)}.",
        )
    try:
        return get_recommendation_service().recommend(request.concern)
    except RuntimeError as exc:
        logger.info("Recommendation retrieval is unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Recommendation retrieval is unavailable. Check the local embedding setup.",
        ) from exc
    except Exception as exc:
        logger.exception("Recommendation retrieval failed")
        raise HTTPException(
            status_code=500,
            detail="Recommendation retrieval failed.",
        ) from exc


@app.get("/api/analyze/capabilities")
def analysis_capabilities() -> dict[str, Any]:
    five_category_names = (
        validate_skin_five_model(skin_five_model)
        if skin_five_model is not None
        else {}
    )
    return {
        "available": skin_classifier is not None,
        "task": "single-label image category classification",
        "score_semantics": (
            "mutually exclusive softmax probabilities over training-folder "
            "labels; uncalibrated and not independent feature measurements"
        ),
        "scores_calibrated": False,
        "labels": skin_labels,
        "evaluation": skin_evaluation,
        "weights_present": SKIN_MODEL_PATH.is_file(),
        "five_category_classifier": {
            "available": skin_five_model is not None,
            "task": "single_label_image_classification",
            "score_semantics": (
                "uncalibrated mutually exclusive class probabilities; "
                "not independent feature-presence or severity scores"
            ),
            "scores_calibrated": False,
            "labels": list(five_category_names.values()),
            "weights_present": SKIN_FIVE_MODEL_PATH.is_file(),
            "reason": None if skin_five_model is not None else skin_five_model_error,
        },
    }


@app.get("/api/reconstruct-face/capabilities")
def reconstruction_capabilities() -> dict[str, Any]:
    try:
        from reconstruction import capability

        return {"face_reconstruction": capability()}
    except Exception as exc:
        logger.exception("Face reconstruction capability check failed")
        return {
            "face_reconstruction": {
                "available": False,
                "reason": (
                    "The local face reconstruction capability check failed "
                    f"({type(exc).__name__}: {exc})."
                ),
            }
        }


@app.get("/api/acne-detector/capabilities")
def acne_detector_capabilities() -> dict[str, Any]:
    if acne_detector is None:
        return {
            "available": False,
            "status": "unavailable",
            "reason": "The optional acne detector could not be initialized.",
            "configured": False,
            "class_mapping": {"0": "acne_lesion"},
            "class_mapping_is_planned": True,
            "task": "single-class acne-lesion bounding-box detection",
        }
    return acne_detector.capability()


def _acne_marker_uv_texture(
    detections: list[dict[str, Any]],
    projection: str,
    image_size: tuple[int, int],
) -> str | None:
    if len(projection) > MAX_FACE_UV_PROJECTION_BYTES:
        raise HTTPException(status_code=413, detail="Face UV projection data is too large.")
    marker_map = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(marker_map)
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        radius = max(
            3,
            min(
                ACNE_MARKER_MAX_RADIUS_PX,
                round(min(x2 - x1, y2 - y1) * 0.2),
            ),
        )
        draw.ellipse(
            (
                round(center_x - radius),
                round(center_y - radius),
                round(center_x + radius),
                round(center_y + radius),
            ),
            fill=255,
        )
    softened_marker_map = marker_map.filter(ImageFilter.GaussianBlur(radius=1.0))
    marker_map.close()
    encoded = BytesIO()
    softened_marker_map.save(encoded, format="PNG", optimize=True)
    softened_marker_map.close()

    from reconstruction import project_skin_maps_to_uv

    projected = project_skin_maps_to_uv(
        {"acne_markers": base64.b64encode(encoded.getvalue()).decode("ascii")},
        projection,
        image_size,
    )
    atlas_bytes = base64.b64decode(projected["acne_markers"], validate=True)
    with Image.open(BytesIO(atlas_bytes)) as atlas:
        if atlas.convert("L").getbbox() is None:
            return None
    return projected["acne_markers"]


@app.post("/api/acne-detections")
def acne_detections_endpoint(
    image: UploadFile = File(...),
    confidence: float = Form(DEFAULT_CONFIDENCE),
    projection: str | None = Form(None),
) -> dict[str, Any]:
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WEBP portrait.")
    raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 20 MB limit.")
    photo = _decode_image(raw)
    if photo.width < 160 or photo.height < 160:
        raise HTTPException(status_code=422, detail="Portrait must be at least 160 × 160 pixels.")
    if photo.width * photo.height > MAX_RECONSTRUCTION_PIXELS:
        raise HTTPException(status_code=422, detail="Portrait exceeds the 16 megapixel limit.")
    logger.info(
        "Feature-map input: format=%s size=%dx%d decoded_mode=%s",
        image.content_type,
        photo.width,
        photo.height,
        photo.mode,
    )
    if not 0.0 <= confidence <= 1.0:
        raise HTTPException(status_code=422, detail="Confidence threshold must be between 0 and 1.")
    if acne_detector is None or not acne_detector.capability()["available"]:
        raise HTTPException(
            status_code=503,
            detail=(
                acne_detector.capability()["reason"]
                if acne_detector is not None
                else "The optional acne detector could not be initialized."
            ),
        )
    try:
        detections = acne_detector.predict(photo, confidence)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Acne lesion inference failed")
        raise HTTPException(status_code=500, detail="Acne lesion inference failed.") from exc
    try:
        detections, detection_validation = validate_acne_detections(
            detections,
            photo.size,
            confidence,
        )
    except Exception as exc:
        logger.exception("Acne detection output validation failed")
        raise HTTPException(
            status_code=500,
            detail="Acne detection output could not be validated.",
        ) from exc
    if detection_validation["status"] == "invalid_output":
        logger.error(
            "Acne detector returned invalid output: %s",
            detection_validation["reason"],
        )
        raise HTTPException(
            status_code=500,
            detail="The acne detector returned invalid boxes.",
        )
    if detection_validation["invalid_count"]:
        logger.warning(
            "Ignored invalid acne detector outputs: %s",
            detection_validation,
        )
    avi = calculate_acne_volume_index()
    uv_overlay_png = None
    if projection is not None and detections:
        try:
            uv_overlay_png = _acne_marker_uv_texture(
                detections, projection, photo.size
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail="The face UV projection data could not map acne markers.",
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=503,
                detail="The face UV projection pipeline is unavailable.",
            ) from exc
        except Exception as exc:
            logger.exception("Could not project acne detections into the face UV texture")
            raise HTTPException(
                status_code=500,
                detail="Acne markers could not be mapped to the reconstructed face.",
            ) from exc
    return {
        "success": True,
        "task": "single-class acne-lesion detection",
        "class_mapping": {"0": "acne_lesion"},
        "class_mapping_is_planned": True,
        "image_size": {"width": photo.width, "height": photo.height},
        "coordinate_space": "EXIF-oriented uploaded image pixels",
        "confidence_threshold": confidence,
        "detection_count": len(detections),
        "detections": detections,
        "avi": avi,
        "uv_overlay_png": uv_overlay_png,
        "limitations": [
            "Detections depend on a separately trained and validated checkpoint; the configured class name alone does not establish model quality.",
            "Bounding boxes are source-image coordinates and do not represent lesion depth or physical size.",
            "Surface markers are approximate projections of detection centers onto photo-visible DECA UV triangles; they do not represent lesion depth, exact anatomical boundaries, or unobserved surfaces.",
        ],
    }


@app.post("/api/hybrid-skin-maps")
def hybrid_skin_maps_endpoint(
    image: UploadFile = File(...),
    projection: str = Form(...),
    experimental: bool = Form(False),
) -> dict[str, Any]:
    """Return experimental image-cue maps through the matching DECA projection."""
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WEBP portrait.")
    if not projection:
        raise HTTPException(status_code=422, detail="A DECA photo-to-UV projection is required.")
    if len(projection) > MAX_FACE_UV_PROJECTION_BYTES:
        raise HTTPException(status_code=413, detail="Face UV projection data is too large.")
    raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 20 MB limit.")
    photo = _decode_image(raw)
    if photo.width < 160 or photo.height < 160:
        raise HTTPException(status_code=422, detail="Portrait must be at least 160 × 160 pixels.")
    if photo.width * photo.height > MAX_RECONSTRUCTION_PIXELS:
        raise HTTPException(status_code=422, detail="Portrait exceeds the 16 megapixel limit.")

    from reconstruction import detect_face_landmarks
    from skin_map import build_skin_map

    def continuous_visual_cues(
        image_rgb: np.ndarray,
        _face_mask: np.ndarray,
        landmark_list: Any = None,
    ) -> dict[str, Any]:
        result = build_skin_map(image_rgb, landmark_list)
        encoded_maps = result.get("maps", {})
        source_fields = {
            "pigmentation": "dark_spots",
            "pores": "pores",
            "wrinkles": "wrinkles",
            "redness": "redness",
        }
        channels: dict[str, Any] = {}
        for name, field in source_fields.items():
            encoded = encoded_maps.get(field)
            if not isinstance(encoded, str):
                channels[name] = {
                    "available": False,
                    "status": "unable_to_assess",
                    "reason": f"The {field} visual estimate was not generated.",
                    "map": None,
                }
                continue
            decoded = cv2.imdecode(
                np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8),
                cv2.IMREAD_GRAYSCALE,
            )
            if decoded is None or not decoded.size:
                channels[name] = {
                    "available": False,
                    "status": "unable_to_assess",
                    "reason": f"The {field} visual estimate could not be decoded.",
                    "map": None,
                }
                continue
            source = cv2.resize(
                decoded.astype(np.float32) / 255.0,
                (image_rgb.shape[1], image_rgb.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            source[np.asarray(_face_mask) == 0] = 0
            has_signal = bool(np.any(source > 0))
            channels[name] = {
                "available": has_signal,
                "status": (
                    "experimental_candidate_regions"
                    if has_signal
                    else "no_candidate_found"
                ),
                "reason": None,
                "map": source if has_signal else None,
                "map_semantics": result["map_semantics"]["layers"][field],
                "quality_warnings": result.get("limitations", []),
            }
        return {
            "analysis_quality": {"suitable": result["quality"]["passed"]},
            "channels": channels,
        }

    rgb = np.asarray(photo, dtype=np.uint8)
    response = _experimental_feature_map_response(
        rgb,
        photo,
        projection,
        continuous_visual_cues,
        detect_face_landmarks,
    )
    response["experimental_requested"] = experimental
    detector_ready = bool(
        acne_detector is not None and acne_detector.capability().get("available")
    )
    response["channels"]["acne"] = {
        "available": detector_ready,
        "status": "separate_detector" if detector_ready else "insufficient_data",
        "reason": None if detector_ready else "Insufficient data: the trained acne detector is unavailable.",
        "localization": "trained_detector_boxes" if detector_ready else "unavailable",
        "endpoint": "/api/acne-detections",
    }
    response["feature_analysis_enabled"] = any(
        response["channels"].get(name, {}).get("available") is True
        for name in FEATURE_MAP_NAMES
    )
    return response


def _encode_png(image: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _experimental_feature_map_response(
    rgb: np.ndarray,
    photo: Image.Image,
    projection: str,
    localizer: Any,
    landmark_detector: Any,
) -> dict[str, Any]:
    """Build schema-compatible, experimental feature candidate channels."""
    channel_names = ("pigmentation", "pores", "wrinkles", "redness")
    channel_to_class = {
        "pigmentation": "pigmentation",
        "pores": "pores",
        "wrinkles": "wrinkles",
        "redness": "Redness",
    }
    unavailable = "Unable to assess: a valid aligned face-skin mask is unavailable."
    quality: dict[str, Any] = {"suitable": False, "reasons": [unavailable]}
    channels: dict[str, Any] = {}
    maps_available = False
    try:
        landmarks = landmark_detector(photo)
        logger.info(
            "Feature-map face detection: success=%s landmark_count=%s",
            landmarks is not None,
            len(landmarks) if landmarks is not None else 0,
        )
        mask = build_landmark_skin_mask(rgb, landmarks)
        quality = assess_face_map_quality(rgb, mask, landmarks)
        logger.info(
            "Feature-map skin quality: mask_size=%s coverage=%.4f sharpness=%.2f "
            "global_suitable=%s warnings=%s",
            tuple(mask.shape),
            float(np.count_nonzero(mask) / mask.size) if mask.size else 0.0,
            float(quality.get("laplacian_variance") or 0.0),
            quality.get("global_suitable", quality.get("suitable")),
            quality.get("feature_warnings", []),
        )
        localized = localizer(rgb, mask, landmark_list=landmarks)
        quality = localized.get("analysis_quality", quality)
        projected_skin_mask = transfer_maps_to_uv(
            {"eligible_skin": mask.astype(np.float32) / 255.0},
            projection,
            photo.size,
        )["eligible_skin"]
        if projected_skin_mask.shape != (1024, 1024):
            raise RuntimeError("The projected facial-skin mask is invalid.")
        uv_skin_mask = projected_skin_mask >= 128
        for name in channel_names:
            candidate = localized["channels"].get(name, {})
            source = candidate.get("map")
            status = candidate.get("status", "unable_to_assess")
            reason = candidate.get("reason")
            quality_warnings = candidate.get(
                "quality_warnings", quality.get("feature_warnings", [])
            )
            channel: dict[str, Any] = {
                "available": False,
                "status": status,
                "reason": reason,
                "quality_warnings": quality_warnings,
                "localization": "experimental_image_evidence_candidates",
                "score": None,
                "classification": {
                    "available": False,
                    "score": None,
                    "semantics": "No image-classification score was used as feature severity or map intensity.",
                },
                "spatial_map": {
                    "available": False,
                    "status": status,
                    "reason": reason,
                    "method": "experimental_image_evidence_candidates",
                    "coordinate_space": "EXIF-oriented uploaded image pixels",
                    "dimensions": {
                        "width": int(rgb.shape[1]),
                        "height": int(rgb.shape[0]),
                    },
                    "quality_warnings": quality_warnings,
                    "semantics": candidate.get("map_semantics", "Experimental visual cue candidates; not validated localization."),
                },
                "score_semantics": "No classification confidence or severity quantity is reported for this spatial map.",
                "score_threshold": None,
                "visualization_semantics": candidate.get("map_semantics", "Experimental visual cue candidates; not validated localization."),
            }
            if source is not None:
                source = np.asarray(source, dtype=np.float32).copy()
                if source.shape == mask.shape and np.isfinite(source).all():
                    source[~mask] = 0
                passed, rejection = validate_localized_map(
                    source, mask, max_coverage=0.65
                )
                source_array = np.asarray(source)
                source_valid = (
                    source_array.ndim == 2
                    and source_array.shape == rgb.shape[:2]
                    and np.isfinite(source_array).all()
                )
                source_range = (
                    (float(source_array.min()), float(source_array.max()))
                    if source_valid and source_array.size
                    else None
                )
                logger.info(
                    "Feature-map candidate: feature=%s method=%s shape=%s finite=%s "
                    "range=%s mask_coverage=%.4f quality_gate=%s reason=%s",
                    name,
                    candidate.get("map_semantics", "experimental image cues"),
                    tuple(source_array.shape),
                    bool(source_valid),
                    source_range,
                    float(np.count_nonzero(mask) / mask.size) if mask.size else 0.0,
                    passed,
                    rejection,
                )
                if not passed:
                    channel.update(status="map_withheld", reason=rejection)
                    channel["spatial_map"].update(status="map_withheld", reason=rejection)
                else:
                    try:
                        uv = transfer_maps_to_uv({name: source}, projection, photo.size)[name]
                    except Exception as exc:
                        logger.info(
                            "Feature-map UV projection failed: feature=%s reason=%s",
                            name,
                            exc,
                        )
                        channel.update(status="projection_unavailable", reason=f"The verified photo-to-UV projection failed: {exc}")
                        channel["spatial_map"].update(status="projection_unavailable", reason=channel["reason"])
                    else:
                        uv_array = np.asarray(uv)
                        if uv_array.shape == uv_skin_mask.shape:
                            uv_array = np.where(uv_skin_mask, uv_array, 0).astype(
                                uv_array.dtype, copy=False
                            )
                        valid_uv = (
                            uv_array.ndim == 2
                            and uv_array.shape == (1024, 1024)
                            and uv_array.dtype.kind in "uif"
                            and np.isfinite(uv_array).all()
                            and not np.any(uv_array < 0)
                            and not np.any(uv_array > 255)
                        )
                        uv_coverage = (
                            float(np.count_nonzero(uv_array) / uv_array.size)
                            if valid_uv and uv_array.size
                            else 0.0
                        )
                        logger.info(
                            "Feature-map UV projection: feature=%s shape=%s "
                            "coverage=%.6f valid=%s",
                            name,
                            tuple(uv_array.shape),
                            uv_coverage,
                            bool(valid_uv),
                        )
                        if (
                            not valid_uv
                            or np.count_nonzero(uv_array) < 3
                            or uv_coverage > 0.65
                        ):
                            logger.info(
                                "Feature-map UV quality rejected: feature=%s shape=%s "
                                "coverage=%.6f finite=%s",
                                name,
                                tuple(uv_array.shape),
                                uv_coverage,
                                bool(valid_uv),
                            )
                            channel.update(status="invalid_projected_map", reason="The projected feature map is empty, invalid, diffuse, or misaligned.")
                            channel["spatial_map"].update(status="invalid_projected_map", reason=channel["reason"])
                        else:
                            uv_values = uv_array.astype(np.float32) / 255.0
                            channel.update(available=True, status="experimental_candidate_regions", reason=None)
                            channel["spatial_map"].update(available=True, status="experimental_candidate_regions", reason=None)
                            channel["source_map_png"] = _encode_png(np.rint(source * 255).astype(np.uint8))
                            channel["uv_map_png"] = _encode_png(
                                np.asarray(uv_array, dtype=np.uint8)
                            )
                            channel["source_overlay_png"] = _encode_png(
                                colorize_feature_map(
                                    source, name, skin_mask=mask, opacity=0.86
                                )
                            )
                            channel["uv_overlay_png"] = _encode_png(
                                colorize_feature_map(
                                    uv_values,
                                    name,
                                    skin_mask=uv_skin_mask,
                                    opacity=0.86,
                                )
                            )
                            channel["uv_size"] = 1024
                            maps_available = True
            channels[name] = channel
            logger.info(
                "Feature-map result: feature=%s status=%s available=%s reason=%s",
                name,
                channel["status"],
                channel["available"],
                channel["reason"],
            )
    except Exception as exc:
        logger.info("Experimental feature localization unavailable: %s", exc)
        quality = {"suitable": False, "reasons": [str(exc)]}

    for name in channel_names:
        channels.setdefault(name, {
            "available": False,
            "status": "unable_to_assess",
            "reason": unavailable,
            "localization": "unavailable",
            "score": None,
            "classification": {"available": False, "score": None, "semantics": "No classification score was used."},
            "spatial_map": {"available": False, "status": "unable_to_assess", "reason": unavailable, "method": "unavailable", "semantics": "No validated feature localization is available."},
        })
    channels["acne"] = {
        "available": False,
        "status": "separate_detector",
        "reason": "Use the unchanged /api/acne-detections endpoint.",
        "localization": "trained_detector_boxes",
        "endpoint": "/api/acne-detections",
    }
    return {
        "success": True,
        "task": "experimental localized feature appearance candidates",
        "analysis_type": "experimental_image_evidence_candidates",
        "experimental_requested": False,
        "feature_analysis_enabled": True,
        "experimental_opt_in_required": False,
        "image_size": {"width": photo.width, "height": photo.height},
        "source_coordinate_space": "EXIF-oriented uploaded image pixels",
        "uv_size": 1024,
        "uv_projection_used": maps_available,
        "feature_class_mapping": FEATURE_CLASS_MAPPING,
        "map_format": {
            "acne": "detections and optional uv_overlay_png from unchanged /api/acne-detections",
            "feature_attention": "source_map_png and uv_map_png encode sparse experimental image-cue responses; source_overlay_png and uv_overlay_png use the same feature-specific palette with transparent alpha. These are not validated segmentations.",
        },
        "mask_semantics": "Candidate maps are clipped to the landmark-derived facial-skin mask with eyes, brows, lips, and nostril areas excluded where landmark contours permit.",
        "analysis_quality": quality,
        "appearance_candidate_quality": {"passed": maps_available, "reason": None if maps_available else "No candidate map passed localization and projection quality checks."},
        "channels": channels,
        "limitations": [
            "No classifier output or Grad-CAM attention is used as feature localization; image-level classification confidence is separate and unavailable in these channels.",
            "Experimental appearance candidates are not validated against manually labeled facial feature masks and do not establish a diagnosis, severity, or measured quantity.",
            "The verified same-photo DECA projection transfers source coordinates but does not validate feature localization.",
            "Hydration is not measured.",
        ],
    }

    detector_capability = acne_detector.capability() if acne_detector is not None else {
        "available": False,
        "reason": "The existing acne detector is unavailable.",
    }
    channels: dict[str, Any] = {
        "acne": {
            "available": detector_capability["available"],
            "status": (
                "detector_ready"
                if detector_capability["available"]
                else "analysis_unavailable"
            ),
            "reason": (
                None
                if detector_capability["available"]
                else (
                    detector_capability.get("reason")
                    or "The existing acne detector is unavailable."
                    if acne_detector is not None
                    else "The existing acne detector is unavailable."
                )
            ),
            "localization": "trained_detector_boxes",
            "endpoint": "/api/acne-detections",
        }
    }
    channels.update(
        {
            channel_name: {
                "available": False,
                "status": "analysis_unavailable",
                "reason": feature_attention_error,
                "localization": "unavailable",
                "score": None,
                "classification": {
                    "available": False,
                    "score": None,
                    "semantics": "Uncalibrated image-folder class score; not a probability of disease.",
                },
                "spatial_map": {
                    "available": False,
                    "status": "analysis_unavailable",
                    "reason": feature_attention_error,
                    "semantics": "Approximate Grad-CAM attention; not a segmentation or confirmed feature location.",
                },
            }
            for channel_name in FEATURE_MAP_NAMES
        }
    )
    channels["inflammatory_acne"] = {
        "available": False,
        "status": "analysis_unavailable",
        "reason": (
            "No spatial inflammatory-acne model is available. The existing "
            "classifier is image-level only, so no location map is generated."
        ),
        "localization": "unavailable",
    }

    feature_scores: dict[str, dict[str, Any]] = {}
    projected_maps: dict[str, np.ndarray] = {}
    attention_maps: dict[str, np.ndarray] = {}
    candidate_source_maps: dict[str, np.ndarray] = {}
    appearance_candidate_quality: dict[str, Any] = {
        "passed": False,
        "reason": "The appearance-candidate checks have not run.",
    }
    face_mask: np.ndarray | None = None
    landmarks: list[list[float]] | None = None
    analysis_quality: dict[str, Any] = {
        "suitable": False,
        "reasons": [feature_attention_error],
    }
    if feature_attention_model is not None:
        try:
            from reconstruction import detect_face_landmarks

            rgb = np.asarray(photo.convert("RGB"), dtype=np.uint8)
            # Image-level classification does not require a detected face.
            with feature_attention_lock:
                attention_maps, feature_scores = class_attention_maps(
                    feature_attention_model,
                    feature_attention_labels,
                    photo,
                    FEATURE_CAM_SCORE_THRESHOLD,
                )
            landmarks = detect_face_landmarks(photo)
            face_mask = build_landmark_skin_mask(rgb, landmarks) > 0
            analysis_quality = assess_face_map_quality(
                rgb, face_mask.astype(np.uint8) * 255, landmarks
            )
            if not analysis_quality.get("suitable", False):
                reason = "; ".join(analysis_quality.get("reasons", []))
                attention_maps = {}
                for state in feature_scores.values():
                    state.update(
                        available=False,
                        status="unable_to_assess",
                        reason=f"Image score available; localization withheld because the face mask or image quality is unsuitable: {reason}",
                    )
            if feature_scores and attention_maps:
                source_maps = {
                    FEATURE_CAM_CLASS_TO_CHANNEL[label]: restore_attention_to_source(attention, photo.size)
                    * face_mask.astype(np.float32)
                    for label, attention in attention_maps.items()
                }
                source_maps = {
                    name: values
                    for name, values in source_maps.items()
                    if np.any(values > 0)
                }
                for name, source_map in source_maps.items():
                    try:
                        projected_maps.update(
                            transfer_maps_to_uv({name: source_map}, projection, photo.size)
                        )
                    except Exception as exc:
                        logger.exception("Could not project %s attention to UV", name)
                        label = next(
                            key for key, channel_name in FEATURE_CAM_CLASS_TO_CHANNEL.items()
                            if channel_name == name
                        )
                        feature_scores[label].update(
                            available=False,
                            status="projection_unavailable",
                            reason=f"This channel could not be transferred to the face UV: {exc}",
                        )
                for label in attention_maps:
                    channel_name = FEATURE_CAM_CLASS_TO_CHANNEL[label]
                    if channel_name not in source_maps:
                        feature_scores[label].update(
                            available=False,
                            status="unable_to_assess",
                            reason="No usable face-region attention remained after masking.",
                        )
        except ValueError as exc:
            logger.info("Feature attention unavailable for portrait: %s", exc)
            analysis_quality = {"suitable": False, "reasons": [str(exc)]}
            if not feature_scores:
                feature_scores = {
                    label: {
                        "available": False,
                        "status": "unable_to_assess",
                        "reason": f"Unable to assess face region: {exc}",
                        "score": None,
                    }
                    for label in FEATURE_CAM_CLASSES
                }
            else:
                for state in feature_scores.values():
                    state.update(
                        available=False,
                        status="unable_to_assess",
                        reason=f"Image score available; localization could not be assessed: {exc}",
                    )
        except Exception as exc:
            logger.exception("Feature attention inference or UV projection failed")
            analysis_quality = {"suitable": False, "reasons": [str(exc)]}
            if not feature_scores:
                feature_scores = {
                    label: {
                        "available": False,
                        "status": "analysis_unavailable",
                        "reason": f"Feature attention could not be assessed: {exc}",
                        "score": None,
                    }
                    for label in FEATURE_CAM_CLASSES
                }
            for name, state in feature_scores.items():
                if state.get("available"):
                    state.update(
                        available=False,
                        status="analysis_unavailable",
                        reason=f"Feature attention could not be assessed: {exc}",
                    )

    # The image classifier is image-level only. When its CAM is withheld, use
    # the existing face-masked appearance filters as explicitly experimental
    # candidate regions. These are not classifier predictions or diagnoses.
    if (
        face_mask is not None
        and landmarks is not None
        and bool(np.any(face_mask))
        and len(projected_maps) < len(FEATURE_MAP_NAMES)
    ):
        try:
            from skin_map import build_skin_map

            rgb = np.asarray(photo.convert("RGB"), dtype=np.uint8)
            appearance = build_skin_map(rgb, landmarks)
            appearance_candidate_quality = appearance.get("quality", {
                "passed": False,
                "reason": "The appearance-map routine returned no quality result.",
            })
            if appearance_candidate_quality.get("passed") is not True:
                raise ValueError("The appearance-map quality checks did not pass.")
            appearance_fields = {
                "pigmentation": "dark_spots",
                "redness": "redness",
                "pores": "pores",
                "wrinkles": "wrinkles",
            }
            for channel_name, field_name in appearance_fields.items():
                if channel_name in projected_maps:
                    continue
                encoded = appearance.get("maps", {}).get(field_name)
                if not isinstance(encoded, str):
                    continue
                binary = base64.b64decode(encoded, validate=True)
                decoded = cv2.imdecode(
                    np.frombuffer(binary, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
                )
                if decoded is None:
                    continue
                source_map = cv2.resize(
                    decoded.astype(np.float32) / 255.0,
                    (photo.width, photo.height),
                    interpolation=cv2.INTER_LINEAR,
                )
                source_map *= face_mask.astype(np.float32)
                if not np.any(source_map > 0):
                    continue
                try:
                    projected = transfer_maps_to_uv(
                        {channel_name: source_map}, projection, photo.size
                    )
                except Exception as exc:
                    logger.exception(
                        "Could not project %s appearance candidates", channel_name
                    )
                    state_label = next(
                        (
                            label
                            for label, mapped_name in FEATURE_CAM_CLASS_TO_CHANNEL.items()
                            if mapped_name == channel_name
                        ),
                        None,
                    )
                    if state_label in feature_scores:
                        feature_scores[state_label].update(
                            available=False,
                            status="projection_unavailable",
                            reason=f"Appearance candidates could not be transferred to the face UV: {exc}",
                        )
                    continue
                projected_map = projected.get(channel_name)
                if projected_map is None or not np.any(projected_map > 0):
                    continue
                candidate_source_maps[channel_name] = source_map
                projected_maps[channel_name] = projected_map
        except Exception as exc:
            appearance_candidate_quality = {
                "passed": False,
                "reason": str(exc),
            }
            logger.info("Experimental appearance candidates unavailable: %s", exc)

    for label in FEATURE_CAM_CLASSES:
        name = FEATURE_CAM_CLASS_TO_CHANNEL[label]
        state = feature_scores.get(label)
        if state is None:
            continue
        is_candidate_map = name in candidate_source_maps
        map_available = name in projected_maps and (
            is_candidate_map or bool(state.get("available"))
        )
        if is_candidate_map:
            field_name = {
                "pigmentation": "dark_spots",
                "redness": "redness",
                "pores": "pores",
                "wrinkles": "wrinkles",
            }[name]
            method_semantics = {
                "pigmentation": "Dark/brown local-contrast candidate; not a pigmentation segmentation or diagnosis.",
                "redness": "Local red-channel/Lab contrast candidate; not an inflammation diagnosis.",
                "pores": "Fine-scale texture candidate; not pore segmentation.",
                "wrinkles": "Line-like texture candidate; not wrinkle segmentation.",
            }[name]
            map_status = "experimental_appearance_candidates"
            map_reason = (
                "This map shows image-processing appearance candidates. It is not validated as feature localization."
            )
            map_method = "heuristic_rgb_appearance_candidates"
        else:
            map_status = state.get("status", "insufficient_evidence")
            map_reason = state.get("reason")
            method_semantics = "Approximate Grad-CAM attention; not a segmentation or confirmed feature location."
            map_method = "approximate_gradcam_attention"
        channel = {
            "available": map_available,
            "status": map_status,
            "reason": map_reason,
            "localization": map_method,
            "score": state.get("score"),
            "classification": {
                "available": state.get("score") is not None,
                "score": state.get("score"),
                "semantics": "Uncalibrated image-folder class score; not a probability of disease.",
            },
            "spatial_map": {
                "available": map_available,
                "status": map_status,
                "reason": map_reason,
                "method": map_method,
                "semantics": method_semantics,
            },
            "score_semantics": "Uncalibrated image-folder class score; not a probability of disease.",
            "score_threshold": FEATURE_CAM_SCORE_THRESHOLD,
            "visualization_semantics": method_semantics,
        }
        if channel["available"]:
            if face_mask is None:
                channel.update(
                    available=False,
                    status="unable_to_assess",
                    reason="A valid face mask is required before map serialization.",
                )
            else:
                if is_candidate_map:
                    source_map = candidate_source_maps[name]
                else:
                    source_map = restore_attention_to_source(
                        attention_maps[label], photo.size
                    )
                    source_map *= face_mask.astype(np.float32)
                success, source_png = cv2.imencode(
                    ".png", np.rint(source_map * 255).astype(np.uint8)
                )
                success_uv, uv_png = cv2.imencode(
                    ".png", projected_maps[name]
                )
                if not success or not success_uv:
                    channel.update(
                        available=False,
                        status="analysis_unavailable",
                        reason="The approximate attention map could not be encoded.",
                    )
                else:
                    channel["source_map_png"] = base64.b64encode(
                        source_png.tobytes()
                    ).decode("ascii")
                    channel["uv_map_png"] = base64.b64encode(
                        uv_png.tobytes()
                    ).decode("ascii")
                    channel["uv_size"] = 1024
        channels[name] = channel

    legacy_experimental_requested = isinstance(experimental, bool) and experimental
    maps_available = any(
        channels[FEATURE_CAM_CLASS_TO_CHANNEL[label]]["available"]
        for label in FEATURE_CAM_CLASSES
    )

    return {
        "success": True,
        "task": "feature appearance candidates and classifier class-attention visualization",
        "analysis_type": "approximate_gradcam_attention",
        "experimental_requested": legacy_experimental_requested,
        "feature_analysis_enabled": feature_attention_model is not None,
        "experimental_opt_in_required": False,
        "image_size": {"width": photo.width, "height": photo.height},
        "source_coordinate_space": "EXIF-oriented uploaded image pixels",
        "uv_size": 1024,
        "uv_projection_used": maps_available,
        "feature_class_mapping": FEATURE_CLASS_MAPPING,
        "map_format": {
            "acne": "detections and optional uv_overlay_png from unchanged /api/acne-detections",
            "feature_attention": "source_map_png and uv_map_png contain either validated-gate Grad-CAM attention or explicitly experimental RGB/texture appearance candidates; neither is a confirmed feature segmentation.",
        },
        "mask_semantics": "Grad-CAM maps are clipped to the landmark-derived face-skin region before DECA UV projection.",
        "analysis_quality": analysis_quality,
        "appearance_candidate_quality": appearance_candidate_quality,
        "channels": channels,
        "limitations": [
            "The existing acne model returns generic lesion bounding boxes, not segmentation masks or confirmed pimples.",
            "Grad-CAM shows approximate regions influencing an image-level folder classifier; it is not a segmentation mask or proof of a finding.",
            "The classifier uses single-label folder supervision without pixel-level labels; score thresholds are not clinical confidence.",
            "Experimental pigmentation/redness/pores/wrinkles candidate filters are not validated against manually labeled facial feature masks.",
            "The generic dermoscopic lesion segmentation model is not used for facial feature maps.",
        ],
    }


@app.post("/api/face-landmarks")
def face_landmarks(image: UploadFile = File(...)) -> dict[str, Any]:
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WEBP portrait.")
    raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 20 MB limit.")
    photo = _decode_image(raw)
    if photo.width < 160 or photo.height < 160:
        raise HTTPException(status_code=422, detail="Portrait must be at least 160 × 160 pixels.")
    if photo.width * photo.height > MAX_RECONSTRUCTION_PIXELS:
        raise HTTPException(status_code=422, detail="Portrait exceeds the 16 megapixel limit.")
    try:
        from reconstruction import detect_face_landmarks

        return {"success": True, "landmarks": detect_face_landmarks(photo)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Local face landmark detection failed")
        raise HTTPException(status_code=500, detail="Face landmarks could not be detected.") from exc


@app.post("/api/reconstruct-face")
def reconstruct_face_endpoint(image: UploadFile = File(...)) -> dict[str, Any]:
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WEBP portrait.")
    raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 20 MB limit.")
    photo = _decode_image(raw)
    if photo.width < 160 or photo.height < 160:
        raise HTTPException(status_code=422, detail="Portrait must be at least 160 × 160 pixels.")
    if photo.width * photo.height > MAX_RECONSTRUCTION_PIXELS:
        raise HTTPException(status_code=422, detail="Portrait exceeds the 16 megapixel limit.")
    try:
        from reconstruction import detect_face_landmarks, reconstruct_face

        landmarks = detect_face_landmarks(photo)
        return reconstruct_face(photo, landmarks)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except MemoryError as exc:
        logger.exception("DECA reconstruction ran out of available memory")
        raise HTTPException(
            status_code=503,
            detail="DECA ran out of available memory. Close other applications and retry.",
        ) from exc
    except Exception as exc:
        logger.exception("DECA face reconstruction failed")
        raise HTTPException(status_code=500, detail="The face could not be reconstructed.") from exc


@app.post("/api/skin-map")
async def skin_map_endpoint(request: Request) -> dict[str, Any]:
    """Return heuristic appearance signals without creating 3D findings."""
    async with request.form(
        max_files=1,
        max_fields=1,
        max_part_size=MAX_FACE_UV_PROJECTION_BYTES,
    ) as form:
        image = form.get("image")
        if not isinstance(image, StarletteUploadFile):
            raise HTTPException(status_code=422, detail="An image file is required.")
        projection_value = form.get("projection")
        if projection_value is not None:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Heuristic appearance maps are not projected to the 3D face. "
                    "Only trained detector predictions may create localized markers."
                ),
            )
        content_type = image.content_type
        raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    if content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WEBP portrait.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 20 MB limit.")
    photo = _decode_image(raw)
    if photo.width < 160 or photo.height < 160:
        raise HTTPException(status_code=422, detail="Retake photo: image must be at least 160 × 160 pixels.")
    if photo.width * photo.height > MAX_RECONSTRUCTION_PIXELS:
        raise HTTPException(status_code=422, detail="Retake photo: image exceeds the 16 megapixel limit.")
    try:
        from reconstruction import detect_face_landmarks
        from skin_map import build_skin_map

        landmarks = detect_face_landmarks(photo)
        rgb = np.asarray(photo.convert("RGB"), dtype=np.uint8)
        result = build_skin_map(rgb, landmarks)
        result["localization"] = {
            "available": False,
            "reason": (
                "Appearance maps are heuristic image signals, not trained "
                "skin-condition detections; they are not projected onto the face."
            ),
        }
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        message = str(exc)
        if not message.lower().startswith("retake photo:"):
            message = f"Retake photo: {message}"
        raise HTTPException(status_code=422, detail=message) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Skin appearance mapping is unavailable on this server.") from exc
    except Exception as exc:
        logger.exception("Skin appearance map generation failed")
        raise HTTPException(status_code=500, detail="Skin appearance maps could not be generated.") from exc


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest) -> dict[str, Any]:
    if request.mediaType not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Use a JPG, PNG, or WEBP image.")
    image = _decode_analysis_image(request.image)
    return _analyze_decoded_image(image)


def _analyze_decoded_image(image: Image.Image) -> dict[str, Any]:
    if skin_classifier is None:
        raise HTTPException(
            status_code=503,
            detail="The trained category model is not installed.",
        )
    try:
        predictions = predict_category(image, skin_classifier, skin_labels)
    except Exception as exc:
        logger.exception("Image category model inference failed")
        raise HTTPException(
            status_code=503,
            detail=(
                "Image category model inference failed: "
                f"{type(exc).__name__}: {exc}"
            ),
        ) from exc
    five_category_result: dict[str, Any]
    if skin_five_model is None:
        five_category_result = {
            "available": False,
            "reason": skin_five_model_error,
            "task": "single_label_image_classification",
            "score_semantics": (
                "uncalibrated mutually exclusive class probabilities; "
                "not independent feature-presence or severity scores"
            ),
        }
    else:
        try:
            five_category_result = {
                "available": True,
                "task": "single_label_image_classification",
                **predict_skin_categories(image, model=skin_five_model),
                "limitations": [
                    "Scores describe image-level training-folder categories, not confirmed conditions.",
                    "Image-level scores do not provide detection coordinates, boxes, or segmentation masks.",
                    "Scores are mutually exclusive and are not calibrated clinical probabilities.",
                ],
            }
        except Exception:
            logger.exception("Five-category image classifier inference failed")
            five_category_result = {
                "available": False,
                "reason": "The five-category classifier inference failed.",
                "task": "single_label_image_classification",
                "score_semantics": (
                    "uncalibrated mutually exclusive class probabilities; "
                    "not independent feature-presence or severity scores"
                ),
            }
    return {
        "task": "single-label image category classification",
        "score_semantics": (
            "predictions are mutually exclusive softmax probabilities over the "
            "training-folder labels; they are not independent estimates of "
            "feature presence, severity, or affected-skin percentage"
        ),
        "scores_calibrated": False,
        "predicted_category": predictions[0]["category"],
        "predictions": predictions,
        "five_category_classification": five_category_result,
        "limitations": [
            "Categories come from dataset folder names and do not establish a diagnosis or condition presence.",
            "The model returns one category; this dataset does not provide multi-label ground truth.",
            "Scores are uncalibrated category scores, not percentages of affected skin.",
            "This image classifier does not return lesion boxes, masks, or pixel locations; acne detections are provided separately.",
            "Hydration and clinical severity are not measured.",
        ],
    }


@app.post("/api/photos/{photo_id}/analysis")
def analyze_stored_photo(
    photo_id: uuid.UUID,
    session_id: str | None = Header(default=None, alias="X-DermaVision-Session"),
) -> dict[str, Any]:
    if not feature_attention_model_version:
        raise HTTPException(
            status_code=503,
            detail="The active analysis model version is unavailable.",
        )
    raw_photo, _ = get_photo_bytes_for_analysis(photo_id, session_id)
    result = _analyze_decoded_image(_decode_image(raw_photo))
    saved = persist_photo_analysis(
        photo_id,
        session_id,
        result,
        feature_attention_model_version,
    )
    return {**result, "photo": saved}
