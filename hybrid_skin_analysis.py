"""Withheld skin-map analysis and diagnostic-only color candidates.

Pigmentation and redness color responses are not validated findings and must
not be displayed. Acne detections are passed through unchanged from the
trained detector. DECA UV transfer remains available for independently
validated pixel-aligned maps.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

LANDMARK_EDGE_TOLERANCE = 0.05
QUALITY_FACE_SIZE = 224
QUALITY_MIN_LAPLACIAN_VARIANCE = 27.0


@dataclass(frozen=True)
class CandidateConfig:
    """Tunable pixel-level appearance thresholds and smoothing radii."""

    local_sigma: float = 18.0
    smoothing_sigma: float = 1.2
    mask_edge_margin_px: int = 8
    pigmentation_darkness_threshold: float = 4.0
    pigmentation_brown_threshold: float = 2.0
    redness_lab_threshold: float = 2.0
    redness_rgb_threshold: float = 0.015
    normalize_low_percentile: float = 5.0
    normalize_high_percentile: float = 99.5

    def __post_init__(self) -> None:
        values = (
            self.local_sigma,
            self.smoothing_sigma,
            self.pigmentation_darkness_threshold,
            self.pigmentation_brown_threshold,
            self.redness_lab_threshold,
            self.redness_rgb_threshold,
            self.normalize_low_percentile,
            self.normalize_high_percentile,
        )
        if not np.isfinite(values).all():
            raise ValueError("Candidate configuration values must be finite.")
        if self.local_sigma <= 0 or self.smoothing_sigma < 0:
            raise ValueError("Smoothing sigmas must be positive (or zero for smoothing_sigma).")
        if not isinstance(self.mask_edge_margin_px, int) or self.mask_edge_margin_px < 0:
            raise ValueError("mask_edge_margin_px must be a non-negative integer.")
        thresholds = (
            self.pigmentation_darkness_threshold,
            self.pigmentation_brown_threshold,
            self.redness_lab_threshold,
            self.redness_rgb_threshold,
        )
        if any(value < 0 for value in thresholds):
            raise ValueError("Candidate thresholds must be non-negative.")
        if not (
            0 <= self.normalize_low_percentile
            < self.normalize_high_percentile
            <= 100
        ):
            raise ValueError("Normalization percentiles must satisfy 0 <= low < high <= 100.")


def _validate_image(image_rgb: np.ndarray) -> np.ndarray:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an HxWx3 uint8 RGB image.")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("The input image must not be empty.")
    return image


def _validate_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        raise ValueError("A pixel-aligned face/skin mask is required.")
    mask_array = np.asarray(mask)
    if mask_array.ndim != 2 or mask_array.shape != shape:
        raise ValueError("The face/skin mask must match the input image dimensions.")
    if mask_array.dtype.kind not in "buif" or not np.isfinite(mask_array).all():
        raise ValueError("The face/skin mask must contain finite numeric values.")
    return mask_array > 0


def _clip_landmarks_to_image_bounds(
    landmark_list: Sequence[Sequence[float]],
) -> np.ndarray:
    points = np.asarray(landmark_list, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 3:
        raise ValueError("At least 468 three-coordinate face landmarks are required.")
    if not np.isfinite(points).all():
        raise ValueError("Face landmarks must be finite.")
    if np.any(points[:, :2] < -LANDMARK_EDGE_TOLERANCE) or np.any(
        points[:, :2] > 1.0 + LANDMARK_EDGE_TOLERANCE
    ):
        raise ValueError("Face landmarks extend too far outside the image bounds.")
    clipped = points.copy()
    clipped[:, :2] = np.clip(clipped[:, :2], 0.0, 1.0)
    return clipped


def _normalize_response(
    response: np.ndarray,
    valid: np.ndarray,
    low_percentile: float,
    high_percentile: float,
) -> np.ndarray:
    result = np.zeros(response.shape, dtype=np.float32)
    if not np.any(valid):
        return result
    values = response[valid]
    low, high = np.percentile(values, [low_percentile, high_percentile])
    if not np.isfinite(low + high) or high <= low + 1e-6:
        return result
    result[valid] = np.clip((values - low) / (high - low), 0.0, 1.0)
    return result


def _smooth_response(response: np.ndarray, sigma: float) -> np.ndarray:
    if sigma == 0:
        return response
    return cv2.GaussianBlur(
        response,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT,
    )


def build_landmark_skin_mask(
    image_rgb: np.ndarray, landmark_list: Sequence[Sequence[float]]
) -> np.ndarray:
    """Create a face-skin mask from existing MediaPipe landmarks.

    This is a heuristic face region: feature polygons are excluded and Lab
    color similarity removes obvious non-skin pixels. It is not a semantic
    skin segmentation model.
    """
    image = _validate_image(image_rgb)
    from skin_map import (
        BROWS,
        EYES,
        FACE_OVAL,
        LIPS,
        _polygon_mask,
        build_lip_region_mask,
    )

    height, width = image.shape[:2]
    points = _clip_landmarks_to_image_bounds(landmark_list)
    face_width = abs(float(points[454, 0] - points[234, 0])) * width
    if face_width < 40:
        raise ValueError("The landmark face region is too small to build a mask.")
    xy = points[:, :2] * np.asarray([width - 1, height - 1], dtype=np.float32)
    mask = _polygon_mask((height, width), points, FACE_OVAL, (width, height))
    feature_mask = np.zeros((height, width), dtype=np.uint8)
    for contour in EYES + BROWS + [LIPS]:
        feature_mask[
            _polygon_mask((height, width), points, contour, (width, height)) > 0
        ] = 255
    feature_mask[build_lip_region_mask((height, width), points) > 0] = 255
    for index in (98, 327):
        center_x, center_y = np.round(xy[index]).astype(int)
        cv2.ellipse(
            feature_mask,
            (int(center_x), int(center_y)),
            (max(3, round(face_width * 0.012)), max(2, round(face_width * 0.008))),
            0,
            0,
            360,
            255,
            -1,
        )
    feature_margin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    feature_mask = cv2.dilate(feature_mask, feature_margin)
    mask[feature_mask > 0] = 0

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_channel, a_channel, b_channel = (
        lab[:, :, 0],
        lab[:, :, 1] - 128.0,
        lab[:, :, 2] - 128.0,
    )
    face_pixels = mask > 0
    if np.count_nonzero(face_pixels) < 1000:
        raise ValueError("The landmarks do not cover enough face pixels for a skin mask.")
    baseline_a = float(np.median(a_channel[face_pixels]))
    baseline_b = float(np.median(b_channel[face_pixels]))
    color_mask = (
        (np.abs(a_channel - baseline_a) < 27)
        & (b_channel > baseline_b - 25)
        & (b_channel < baseline_b + 32)
        & (l_channel > 10)
    )
    skin_mask = ((mask > 0) & color_mask).astype(np.uint8) * 255
    morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, morph)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, morph)
    if np.count_nonzero(skin_mask) < 1000:
        raise ValueError("The landmark/color mask contains too few skin-like pixels.")
    return skin_mask


def assess_face_map_quality(
    image_rgb: np.ndarray,
    face_skin_mask: np.ndarray,
    landmark_list: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Check image/mask suitability without treating quality as diagnostic evidence."""
    image = _validate_image(image_rgb)
    valid = _validate_mask(face_skin_mask, image.shape[:2])
    height, width = image.shape[:2]
    mask_fraction = float(valid.mean())
    hard_reasons: list[str] = []
    feature_warnings: list[str] = []
    if mask_fraction < 0.08 or mask_fraction > 0.85:
        hard_reasons.append("face/skin mask coverage is outside the reliable range")

    ys, xs = np.nonzero(valid)
    if not len(xs):
        return {
            "suitable": False,
            "reasons": ["no valid face/skin pixels are available"],
            "global_suitable": False,
            "global_reasons": ["no valid face/skin pixels are available"],
            "feature_warnings": [],
            "mask_fraction": mask_fraction,
            "laplacian_variance": 0.0,
            "mean_luminance": None,
            "clipped_fraction": None,
            "illumination_range": None,
        }

    eroded = cv2.erode(
        valid.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
        iterations=1,
    ) > 0
    if np.count_nonzero(eroded) < 1000:
        hard_reasons.append("too few interior face/skin pixels remain after edge exclusion")

    if landmark_list is not None:
        try:
            points = _clip_landmarks_to_image_bounds(landmark_list)
        except ValueError:
            hard_reasons.append("face landmarks are incomplete or out of image bounds")
        else:
            face_width = abs(float(points[454, 0] - points[234, 0])) * width
            if face_width < 0.08 * min(width, height):
                hard_reasons.append("the detected face is too small for reliable image analysis")
            from skin_map import _face_pose

            yaw, pitch = _face_pose(points)
            if abs(yaw) > 20 or abs(pitch) > 20:
                hard_reasons.append("the face is turned or tilted too far from the camera")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    crop_y, crop_x = np.nonzero(valid)
    x0, x1 = int(crop_x.min()), int(crop_x.max()) + 1
    y0, y1 = int(crop_y.min()), int(crop_y.max()) + 1
    gray_crop = gray[y0:y1, x0:x1]
    mask_crop = valid[y0:y1, x0:x1].astype(np.uint8)
    scale = QUALITY_FACE_SIZE / max(gray_crop.shape)
    normalized_size = (
        max(1, round(gray_crop.shape[1] * scale)),
        max(1, round(gray_crop.shape[0] * scale)),
    )
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    normalized_gray = cv2.resize(
        gray_crop, normalized_size, interpolation=interpolation
    )
    normalized_mask = cv2.resize(
        mask_crop, normalized_size, interpolation=cv2.INTER_NEAREST
    ) > 0
    laplacian_variance = float(
        cv2.Laplacian(normalized_gray, cv2.CV_32F)[normalized_mask].var()
    )
    if laplacian_variance < QUALITY_MIN_LAPLACIAN_VARIANCE:
        feature_warnings.append("the face is blurry")

    luminance = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    selected_luminance = luminance[valid]
    mean_luminance = float(selected_luminance.mean())
    clipped_fraction = float(
        np.mean((selected_luminance <= 8) | (selected_luminance >= 247))
    )
    if mean_luminance < 48:
        hard_reasons.append("the face is too dark")
    elif mean_luminance > 218 or clipped_fraction > 0.24:
        hard_reasons.append("the face is overexposed")

    mask_width = max(1, int(xs.max() - xs.min() + 1))
    illumination_sigma = max(8.0, mask_width * 0.12)
    illumination = cv2.GaussianBlur(
        luminance,
        (0, 0),
        sigmaX=illumination_sigma,
        sigmaY=illumination_sigma,
        borderType=cv2.BORDER_REFLECT,
    )
    illumination_values = illumination[valid]
    illumination_range = float(
        np.percentile(illumination_values, 95)
        - np.percentile(illumination_values, 5)
    )
    if illumination_range > 55:
        feature_warnings.append("facial illumination is strongly uneven")

    reasons = [*hard_reasons, *feature_warnings]

    return {
        "suitable": not reasons,
        "reasons": reasons,
        "global_suitable": not hard_reasons,
        "global_reasons": hard_reasons,
        "feature_warnings": feature_warnings,
        "mask_fraction": mask_fraction,
        "laplacian_variance": laplacian_variance,
        "mean_luminance": mean_luminance,
        "clipped_fraction": clipped_fraction,
        "illumination_range": illumination_range,
    }


def build_experimental_candidate_maps(
    image_rgb: np.ndarray,
    face_skin_mask: np.ndarray,
    config: CandidateConfig = CandidateConfig(),
) -> dict[str, np.ndarray]:
    """Build unvalidated color responses for offline diagnostics only.

    Percentile normalization amplifies small residuals and cannot distinguish
    pigmentation/redness from shadows, makeup, or normal skin-tone variation.
    These maps must not be presented as findings or projected in the viewer.
    """
    image = _validate_image(image_rgb)
    valid = _validate_mask(face_skin_mask, image.shape[:2])
    zero_map = np.zeros(image.shape[:2], dtype=np.float32)
    if not np.any(valid):
        return {
            "pigmentation": zero_map.copy(),
            "redness": zero_map.copy(),
        }
    if config.mask_edge_margin_px:
        kernel_size = 2 * config.mask_edge_margin_px + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        analysis_valid = (
            cv2.erode(valid.astype(np.uint8), kernel, iterations=1) > 0
        )
    else:
        analysis_valid = valid
    if not np.any(analysis_valid):
        return {
            "pigmentation": zero_map.copy(),
            "redness": zero_map.copy(),
        }

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    luminance = lab[:, :, 0]
    a_channel = lab[:, :, 1] - 128.0
    b_channel = lab[:, :, 2] - 128.0

    local_luminance = cv2.GaussianBlur(
        luminance, (0, 0), config.local_sigma, borderType=cv2.BORDER_REFLECT
    )
    local_a = cv2.GaussianBlur(
        a_channel, (0, 0), config.local_sigma, borderType=cv2.BORDER_REFLECT
    )
    local_b = cv2.GaussianBlur(
        b_channel, (0, 0), config.local_sigma, borderType=cv2.BORDER_REFLECT
    )

    local_darkness = np.maximum(
        local_luminance - luminance - config.pigmentation_darkness_threshold,
        0.0,
    )
    local_brown_shift = np.maximum(
        (b_channel - local_b)
        + 0.25 * (a_channel - local_a)
        - config.pigmentation_brown_threshold,
        0.0,
    )
    pigmentation_raw = (
        0.75 * np.clip(local_darkness / 32.0, 0.0, 1.0)
        + 0.25 * np.clip(local_brown_shift / 24.0, 0.0, 1.0)
    )

    local_redness = np.maximum(
        a_channel - local_a - config.redness_lab_threshold, 0.0
    )
    rgb_float = image.astype(np.float32)
    red_green = (rgb_float[:, :, 0] - rgb_float[:, :, 1]) / (
        rgb_float.sum(axis=2) + 1.0
    )
    red_green_baseline = float(np.median(red_green[analysis_valid]))
    red_green_residual = np.maximum(
        red_green - red_green_baseline - config.redness_rgb_threshold, 0.0
    )
    redness_raw = (
        0.65 * np.clip(local_redness / 16.0, 0.0, 1.0)
        + 0.35 * np.clip(red_green_residual / 0.13, 0.0, 1.0)
    )

    pigmentation_raw[~analysis_valid] = 0
    redness_raw[~analysis_valid] = 0
    pigmentation_smoothed = _smooth_response(
        pigmentation_raw.astype(np.float32), config.smoothing_sigma
    )
    redness_smoothed = _smooth_response(
        redness_raw.astype(np.float32), config.smoothing_sigma
    )
    pigmentation_smoothed[~analysis_valid] = 0
    redness_smoothed[~analysis_valid] = 0

    return {
        "pigmentation": _normalize_response(
            pigmentation_smoothed,
            analysis_valid,
            config.normalize_low_percentile,
            config.normalize_high_percentile,
        ),
        "redness": _normalize_response(
            redness_smoothed,
            analysis_valid,
            config.normalize_low_percentile,
            config.normalize_high_percentile,
        ),
    }


def analyze_hybrid_image(
    image_rgb: np.ndarray,
    face_skin_mask: np.ndarray,
    acne_detections: Sequence[Mapping[str, Any]] | None = None,
    landmark_list: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Pass through acne predictions and withhold unvalidated appearance maps."""
    image = _validate_image(image_rgb)
    try:
        quality = assess_face_map_quality(image, face_skin_mask, landmark_list)
    except ValueError as exc:
        quality = {"suitable": False, "reasons": [str(exc)]}
    if quality["suitable"]:
        reason = (
            "Unable to assess: color heuristics are not validated to distinguish "
            "pigmentation or redness from shadows, makeup, and natural skin variation."
        )
    else:
        reason = "Unable to assess: " + "; ".join(quality["reasons"]) + "."
    detections = None if acne_detections is None else list(acne_detections)
    return {
        "image_size": {"width": int(image.shape[1]), "height": int(image.shape[0])},
        "map_format": {
            "acne": "unchanged detector prediction dictionaries with confidence",
            "pigmentation": "unavailable; no candidate map or confidence score",
            "redness": "unavailable; no candidate map or confidence score",
        },
        "analysis_quality": quality,
        "channels": {
            "acne": {
                "available": detections is not None,
                "detections": detections,
                "reason": None
                if detections is not None
                else "No acne detector output was supplied.",
            },
            "pigmentation": {"available": False, "status": "unavailable", "reason": reason},
            "redness": {"available": False, "status": "unavailable", "reason": reason},
        },
    }


def transfer_maps_to_uv(
    channel_maps: Mapping[str, np.ndarray],
    projection: dict[str, Any] | str | None,
    image_size: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Transfer source-image maps using the existing DECA photo/UV correspondences.

    ``image_size`` is (width, height), and ``projection`` must be the exact
    projection returned for that same source image by ``reconstruct_face``.
    Output maps are uint8 grayscale atlases keyed by their original channel.
    """
    if not projection:
        raise ValueError("A valid DECA photo-to-UV projection is required.")
    if (
        len(image_size) != 2
        or any(not isinstance(value, int) or value <= 0 for value in image_size)
    ):
        raise ValueError("image_size must contain positive integer width and height.")
    if not channel_maps:
        raise ValueError("At least one image-space channel map is required.")

    width, height = image_size
    encoded_maps: dict[str, str] = {}
    for name, channel_map in channel_maps.items():
        if not isinstance(name, str) or not name:
            raise ValueError("UV channel names must be non-empty strings.")
        values = np.asarray(channel_map)
        if values.shape != (height, width):
            raise ValueError(
                f"The {name} channel map must match the source image dimensions."
            )
        if values.dtype.kind not in "uif" or not np.isfinite(values).all():
            raise ValueError(f"The {name} channel map must contain finite numbers.")
        if values.size and (float(values.min()) < 0 or float(values.max()) > 1):
            raise ValueError(f"The {name} channel map values must be in [0, 1].")
        encoded_values = np.rint(values * 255).astype(np.uint8)
        success, encoded = cv2.imencode(".png", encoded_values)
        if not success:
            raise RuntimeError(f"Could not encode the {name} map for UV projection.")
        encoded_maps[name] = base64.b64encode(encoded).decode("ascii")

    from reconstruction import UV_TEXTURE_SIZE, project_skin_maps_to_uv

    projected = project_skin_maps_to_uv(encoded_maps, projection, image_size)
    output: dict[str, np.ndarray] = {}
    for name, encoded in projected.items():
        decoded_bytes = base64.b64decode(encoded, validate=True)
        atlas = cv2.imdecode(
            np.frombuffer(decoded_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
        )
        if atlas is None or atlas.shape != (UV_TEXTURE_SIZE, UV_TEXTURE_SIZE):
            raise RuntimeError(f"The projected {name} map has invalid UV dimensions.")
        output[name] = atlas
    return output


def write_debug_preview(
    image_rgb: np.ndarray,
    face_skin_mask: np.ndarray,
    channels: Mapping[str, Mapping[str, Any]],
    output_path: str,
) -> None:
    """Write a labeled five-panel image for visual inspection, not as evidence."""
    image = _validate_image(image_rgb)
    mask = _validate_mask(face_skin_mask, image.shape[:2])
    height, width = image.shape[:2]

    def colorize(values: np.ndarray, color_map: int) -> np.ndarray:
        layer = np.asarray(values)
        if layer.shape != (height, width):
            raise ValueError("Debug maps must match the source image dimensions.")
        if layer.dtype.kind not in "uif" or not np.isfinite(layer).all():
            raise ValueError("Debug maps must contain finite numeric values.")
        return cv2.applyColorMap(
            np.rint(np.clip(layer, 0.0, 1.0) * 255).astype(np.uint8), color_map
        )

    def channel_panel(name: str, color_map: int) -> tuple[str, np.ndarray]:
        channel = channels[name]
        values = channel.get("map")
        if channel.get("available") is not True or values is None:
            panel = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.putText(
                panel,
                "Unable to assess",
                (8, max(24, height // 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                min(0.8, max(0.4, width / 600)),
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            return f"{name.title()} unavailable", panel
        return f"{name.title()} experimental candidate", colorize(values, color_map)

    pigment_title, pigment = channel_panel("pigmentation", cv2.COLORMAP_TURBO)
    redness_title, redness = channel_panel("redness", cv2.COLORMAP_HOT)
    preview = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    panels = [
        ("Original", cv2.cvtColor(image, cv2.COLOR_RGB2BGR)),
        ("Skin mask", mask.astype(np.uint8) * 255),
        (pigment_title, pigment),
        (redness_title, redness),
        ("No finding overlay", preview),
    ]
    display_scale = min(1.0, 480.0 / max(height, width))
    display_size = (max(1, round(width * display_scale)), max(1, round(height * display_scale)))
    labeled_panels: list[np.ndarray] = []
    for title, panel in panels:
        if panel.ndim == 2:
            panel = cv2.cvtColor(panel, cv2.COLOR_GRAY2BGR)
        if display_scale < 1.0:
            panel = cv2.resize(panel, display_size, interpolation=cv2.INTER_AREA)
        panel = panel.copy()
        cv2.putText(panel, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(panel, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        labeled_panels.append(panel)

    montage = cv2.hconcat(labeled_panels)
    if not cv2.imwrite(output_path, montage):
        raise RuntimeError(f"Could not write debug preview: {output_path}")
