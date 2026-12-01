"""Experimental, image-evidence-based facial feature candidate maps.

These maps localize visual cues, not confirmed conditions, and are not
validated segmentations. They are clipped to the supplied facial skin mask.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from hybrid_skin_analysis import (
    _validate_image,
    _validate_mask,
    assess_face_map_quality,
)
from pigmentation_inference import inference_transform

FEATURE_CLASSES = {
    "pigmentation": "pigmentation",
    "dark_spots": "dark spots",
    "redness": "Redness",
    "pores": "pores",
    "blackheads": "non inflammatory acne black heads",
    "whiteheads": "non inflammatory acne white heads",
    "wrinkles": "wrinkles",
}
FEATURE_LABELS = {
    "pigmentation": "localized brown/darker chromatic variation",
    "dark_spots": "localized dark chromatic variation",
    "redness": "localized relative red-chroma variation",
    "pores": "fine dark high-frequency texture",
    "blackheads": "small dark compact spots",
    "whiteheads": "small bright low-chroma spots",
    "wrinkles": "experimental wrinkle-like lines on eligible skin outside brow/eyelid exclusions",
}
PATCH_SIZE = 224
PATCH_OVERLAP = 0.5
MAX_ANALYSIS_DIMENSION = 768
MIN_SKIN_FRACTION = 0.50
WRINKLE_EYE_SAFETY_MARGIN_X_FRACTION = 0.03
WRINKLE_EYE_SAFETY_MARGIN_Y_FRACTION = 0.09
WRINKLE_LIP_SAFETY_MARGIN_FRACTION = 0.07


def _component_mask(
    response: np.ndarray,
    candidate: np.ndarray,
    min_area: int,
    max_area: int,
    min_elongation: float = 1.0,
    min_span: int = 0,
) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8), connectivity=8
    )
    kept = np.zeros(candidate.shape, dtype=bool)
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        component_width = int(stats[component, cv2.CC_STAT_WIDTH])
        component_height = int(stats[component, cv2.CC_STAT_HEIGHT])
        elongation = max(component_width, component_height) / max(
            1, min(component_width, component_height)
        )
        if (
            min_area <= area <= max_area
            and elongation >= min_elongation
            and max(component_width, component_height) >= min_span
        ):
            kept |= labels == component
    return response * kept


def _response_from_evidence(
    evidence: np.ndarray,
    threshold: float,
    saturation: float,
    valid: np.ndarray,
    min_area: int,
    max_area: int,
    min_elongation: float = 1.0,
    min_span: int = 0,
) -> np.ndarray:
    response = np.clip((evidence - threshold) / (saturation - threshold), 0, 1)
    response = cv2.GaussianBlur(
        response.astype(np.float32), (0, 0), 0.8, borderType=cv2.BORDER_REFLECT
    )
    candidate = (response >= 0.12) & valid
    response = _component_mask(
        response,
        candidate,
        min_area,
        max_area,
        min_elongation,
        min_span,
    )
    response[~valid] = 0
    return response.astype(np.float32)


def _wrinkle_eligible_mask(
    eligible_skin: np.ndarray,
    landmarks: np.ndarray,
    face_width: int,
) -> np.ndarray:
    height, width = eligible_skin.shape
    from skin_map import BROWS, EYES, LIPS, _polygon_mask

    def excluded_regions(
        contours: Sequence[Sequence[int]],
        horizontal_fraction: float,
        vertical_fraction: float,
    ) -> np.ndarray:
        region = np.zeros((height, width), dtype=np.uint8)
        for contour in contours:
            region[
                _polygon_mask((height, width), landmarks, list(contour), (width, height))
                > 0
            ] = 255
        margin_x = max(2, round(face_width * horizontal_fraction))
        margin_y = max(2, round(face_width * vertical_fraction))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * margin_x + 1, 2 * margin_y + 1)
        )
        return cv2.dilate(region, kernel)

    exclusion = cv2.max(
        excluded_regions(
            BROWS,
            WRINKLE_EYE_SAFETY_MARGIN_X_FRACTION,
            WRINKLE_EYE_SAFETY_MARGIN_Y_FRACTION,
        ),
        excluded_regions(
            EYES,
            WRINKLE_EYE_SAFETY_MARGIN_X_FRACTION,
            WRINKLE_EYE_SAFETY_MARGIN_Y_FRACTION,
        ),
    )
    exclusion = cv2.max(
        exclusion,
        excluded_regions(
            [LIPS],
            WRINKLE_LIP_SAFETY_MARGIN_FRACTION,
            WRINKLE_LIP_SAFETY_MARGIN_FRACTION,
        ),
    )
    return eligible_skin & (exclusion == 0)


def colorize_redness_map(response: np.ndarray) -> np.ndarray:
    """Convert existing redness response to a transparent yellow-orange-red heatmap."""
    values = np.asarray(response, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Redness response must be a finite 2D map.")
    if values.size and (float(values.min()) < 0 or float(values.max()) > 1):
        raise ValueError("Redness response values must be in [0, 1].")

    stops = np.asarray([0.12, 0.4, 0.72, 1.0], dtype=np.float32)
    colors = np.asarray(
        [
            [255, 225, 106],
            [255, 166, 59],
            [247, 91, 48],
            [220, 48, 51],
        ],
        dtype=np.float32,
    )
    rgb = np.stack(
        [np.interp(values, stops, colors[:, channel]) for channel in range(3)],
        axis=-1,
    )
    display_strength = np.clip((values - 0.08) / 0.67, 0.0, 1.0)
    alpha = np.sqrt(display_strength)
    alpha[values <= 0] = 0
    rgba = np.dstack([rgb, alpha * 255.0])
    return np.rint(rgba).astype(np.uint8)


def localize_skin_features(
    image_rgb: np.ndarray,
    face_skin_mask: np.ndarray,
    landmark_list: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Generate sparse experimental candidate maps from local image evidence.

    Chromatic maps use local CIELAB residuals; comedone/texture candidates use
    morphological spot and line responses. Similar-looking findings can
    overlap (especially pigmentation and dark spots); these methods do not
    establish diagnoses or lesion boundaries.
    """
    image = _validate_image(image_rgb)
    valid = _validate_mask(face_skin_mask, image.shape[:2])
    quality = assess_face_map_quality(image, valid, landmark_list)
    global_suitable = quality.get("global_suitable", quality["suitable"])
    global_reasons = quality.get("global_reasons", quality["reasons"])
    if not global_suitable:
        reason = "Unable to assess: " + "; ".join(global_reasons) + "."
        return {
            "analysis_quality": quality,
            "channels": {
                feature: {
                    "available": False,
                    "status": "unable_to_assess",
                    "reason": reason,
                    "map": None,
                }
                for feature in FEATURE_CLASSES
            },
        }

    height, width = image.shape[:2]
    ys, xs = np.nonzero(valid)
    face_width = max(1, int(xs.max() - xs.min() + 1))
    edge_px = max(3, round(face_width * 0.035))
    erode_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * edge_px + 1, 2 * edge_px + 1)
    )
    interior = cv2.erode(valid.astype(np.uint8), erode_kernel, iterations=1) > 0
    wrinkle_interior = np.zeros_like(interior)
    points = None
    if landmark_list is not None:
        points = np.asarray(landmark_list, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 3:
            raise ValueError("At least 468 three-coordinate face landmarks are required.")
        from skin_map import BROWS, EYES, LIPS, _polygon_mask

        feature_exclusions = np.zeros((height, width), dtype=np.uint8)
        for contour in BROWS + EYES + [LIPS]:
            feature_exclusions[
                _polygon_mask((height, width), points, contour, (width, height)) > 0
            ] = 255
        feature_margin = max(2, round(face_width * 0.018))
        feature_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * feature_margin + 1, 2 * feature_margin + 1),
        )
        feature_exclusions = cv2.dilate(feature_exclusions, feature_kernel)
        for index in (98, 327):
            center = tuple(
                np.round(points[index, :2] * [width - 1, height - 1]).astype(int)
            )
            cv2.ellipse(
                feature_exclusions,
                center,
                (max(3, round(face_width * 0.045)), max(3, round(face_width * 0.035))),
                0,
                0,
                360,
                255,
                -1,
            )
        interior[feature_exclusions > 0] = False
        wrinkle_interior = _wrinkle_eligible_mask(interior, points, face_width)
    valid_area = int(np.count_nonzero(interior))
    if valid_area < 500:
        quality = {
            **quality,
            "suitable": False,
            "global_suitable": False,
            "global_reasons": ["too few interior face/skin pixels remain for localization"],
            "reasons": ["too few interior face/skin pixels remain for localization"],
        }
        reason = "Unable to assess: " + "; ".join(quality["reasons"]) + "."
        return {
            "analysis_quality": quality,
            "channels": {
                feature: {
                    "available": False,
                    "status": "unable_to_assess",
                    "reason": reason,
                    "map": None,
                }
                for feature in FEATURE_CLASSES
            },
        }

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    luminance = lab[:, :, 0]
    a_channel = lab[:, :, 1] - 128.0
    b_channel = lab[:, :, 2] - 128.0
    scale = max(12.0, face_width * 0.08)
    local_l = cv2.GaussianBlur(luminance, (0, 0), scale)
    local_a = cv2.GaussianBlur(a_channel, (0, 0), scale)
    local_b = cv2.GaussianBlur(b_channel, (0, 0), scale)
    dark_residual = local_l - luminance
    red_residual = a_channel - local_a
    brown_residual = b_channel - local_b
    chromatic_residual = cv2.magnitude(red_residual, brown_residual)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    def face_width_odd(fraction: float) -> int:
        return max(3, int(round(face_width * fraction)) | 1)

    dark_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (face_width_odd(0.07), face_width_odd(0.07)),
    )
    bright_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (face_width_odd(0.07), face_width_odd(0.07)),
    )
    dark_spot_response = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, dark_kernel).astype(np.float32)
    bright_spot_response = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, bright_kernel).astype(np.float32)
    fine_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (face_width_odd(0.009), face_width_odd(0.009)),
    )
    pore_response = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, fine_kernel).astype(np.float32)

    line_length = face_width_odd(0.06)
    line_responses = []
    for angle in (0, 45, 90, 135):
        line = np.zeros((line_length, line_length), dtype=np.uint8)
        center = (line_length // 2, line_length // 2)
        radius = line_length // 2
        radians = np.deg2rad(angle)
        endpoint_a = tuple(
            np.round(
                (
                    center[0] - radius * np.cos(radians),
                    center[1] - radius * np.sin(radians),
                )
            ).astype(int)
        )
        endpoint_b = tuple(
            np.round(
                (
                    center[0] + radius * np.cos(radians),
                    center[1] + radius * np.sin(radians),
                )
            ).astype(int)
        )
        cv2.line(line, endpoint_a, endpoint_b, 1, thickness=1)
        line_responses.append(
            cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, line).astype(np.float32)
        )
    wrinkle_response = np.maximum.reduce(line_responses)

    max_component_area = max(4, int(valid_area * 0.08))
    spot_min_area = max(2, round(face_width * face_width * 0.000012))
    feature_responses = {
        "pigmentation": _response_from_evidence(
            np.minimum(dark_residual / 12.0, np.maximum(brown_residual, 0) / 5.5),
            0.9,
            2.2,
            interior,
            max(3, spot_min_area),
            max_component_area,
        ),
        "dark_spots": _response_from_evidence(
            np.minimum(dark_residual / 14.0, chromatic_residual / 4.0),
            0.9,
            2.2,
            interior,
            max(3, spot_min_area),
            max_component_area,
        ),
        "redness": _response_from_evidence(
            np.maximum(red_residual / 5.5, 0.65 * red_residual / 5.0 + 0.35 * brown_residual / 7.0),
            1.0,
            2.5,
            interior,
            max(3, spot_min_area),
            max_component_area,
        ),
        "pores": _response_from_evidence(
            pore_response,
            13.0,
            28.0,
            interior,
            2,
            max(4, round(face_width * face_width * 0.0008)),
        ),
        "blackheads": _response_from_evidence(
            np.minimum(dark_spot_response, np.maximum(dark_residual, 0)),
            13.0,
            34.0,
            interior,
            2,
            max(4, round(face_width * face_width * 0.003)),
        ),
        "whiteheads": _response_from_evidence(
            bright_spot_response,
            13.0,
            34.0,
            interior,
            2,
            max(4, round(face_width * face_width * 0.003)),
        ),
        "wrinkles": _response_from_evidence(
            wrinkle_response,
            10.0,
            26.0,
            wrinkle_interior,
            max(4, round(face_width * 0.0004)),
            max(4, int(np.count_nonzero(wrinkle_interior) * 0.08)),
            min_elongation=2.5,
            min_span=max(8, round(face_width * 0.045)),
        ),
    }

    channels: dict[str, dict[str, Any]] = {}
    warnings = quality.get("feature_warnings", [])
    for feature, response in feature_responses.items():
        blocking_warnings = {
            "pigmentation": {"the face is blurry"},
            "redness": {"the face is blurry"},
            "pores": {"the face is blurry"},
            "wrinkles": {"the face is blurry"},
        }.get(feature, set())
        blocked_reason = next(
            (warning for warning in warnings if warning in blocking_warnings),
            None,
        )
        if blocked_reason:
            channels[feature] = {
                "available": False,
                "status": "unable_to_assess",
                "reason": f"Unable to assess {feature}: {blocked_reason}.",
                "map": None,
                "region_count": 0,
                "map_semantics": FEATURE_LABELS[feature],
                "quality_warnings": [blocked_reason],
            }
            continue
        if feature == "wrinkles" and points is None:
            channels[feature] = {
                "available": False,
                "status": "unable_to_assess",
                "reason": "Unable to assess wrinkles: facial landmarks are required to exclude brows, eyelids, and eyes.",
                "map": None,
                "region_count": 0,
                "map_semantics": FEATURE_LABELS[feature],
                "quality_warnings": ["facial landmarks are unavailable"],
            }
            continue
        has_regions = bool(np.any(response > 0))
        channels[feature] = {
            "available": has_regions,
            "status": "experimental_candidate_regions" if has_regions else "no_candidate_found",
            "reason": None if has_regions else "Analysis completed; no candidate regions met the image-evidence criteria.",
            "map": response if has_regions else None,
            "region_count": int(
                cv2.connectedComponents((response > 0).astype(np.uint8), connectivity=8)[0] - 1
            ),
            "map_semantics": FEATURE_LABELS[feature],
            "score_semantics": (
                "Experimental relative image-response strength, not a probability, "
                "diagnostic confidence, severity, or verified lesion segmentation."
            ),
            "quality_warnings": warnings,
        }
    return {
        "analysis_quality": quality,
        "coordinate_space": "EXIF-oriented uploaded image pixels",
        "map_semantics": (
            "Sparse, skin-mask-restricted image-cue candidates; experimental and "
            "not validated as condition localization."
        ),
        "channels": channels,
    }


def _starts(start: int, end: int, patch: int, stride: int) -> list[int]:
    last = max(start, end - patch)
    values = list(range(start, last + 1, stride))
    if not values or values[-1] != last:
        values.append(last)
    return values


def _patches_for_mask(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return []
    height, width = mask.shape
    patch_width = min(PATCH_SIZE, width)
    patch_height = min(PATCH_SIZE, height)
    stride_x = max(1, round(patch_width * (1 - PATCH_OVERLAP)))
    stride_y = max(1, round(patch_height * (1 - PATCH_OVERLAP)))
    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    return [
        (x, y, min(width, x + patch_width), min(height, y + patch_height))
        for y in _starts(top, bottom, patch_height, stride_y)
        for x in _starts(left, right, patch_width, stride_x)
    ]


def localize_feature_categories(
    image_rgb: np.ndarray,
    face_skin_mask: np.ndarray,
    model: nn.Module,
    labels: Sequence[str],
    device: str | torch.device = "cpu",
    batch_size: int = 8,
    landmark_list: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Return mask-clipped overlapping-patch category responses.

    Every score is the existing image classifier's softmax score for a crop.
    Each crop response is spread over the crop's skin pixels, so these maps
    are coarse class-attention candidates, not pixel-level predictions.
    """
    image = _validate_image(image_rgb)
    valid = _validate_mask(face_skin_mask, image.shape[:2])
    label_list = list(labels)
    if set(FEATURE_CLASSES.values()) - set(label_list):
        raise ValueError("The checkpoint is missing one or more expected feature classes.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not isinstance(device, str):
        device = str(device)

    quality = assess_face_map_quality(image, valid, landmark_list)
    unavailable_reason = (
        "Unable to assess: " + "; ".join(quality["reasons"]) + "."
        if not quality["suitable"]
        else None
    )
    empty_channels = {
        feature: {
            "available": False,
            "status": "unavailable",
            "reason": unavailable_reason or "No eligible overlapping face-skin patches.",
            "map": None,
        }
        for feature in FEATURE_CLASSES
    }
    if unavailable_reason or not np.any(valid):
        return {
            "analysis_quality": quality,
            "coordinate_space": "EXIF-oriented uploaded image pixels",
            "map_semantics": "experimental patch-level category response; not detection",
            "channels": empty_channels,
        }

    height, width = image.shape[:2]
    scale = min(1.0, MAX_ANALYSIS_DIMENSION / max(height, width))
    if scale < 1.0:
        analysis_width = max(1, round(width * scale))
        analysis_height = max(1, round(height * scale))
        analysis_image = cv2.resize(
            image, (analysis_width, analysis_height), interpolation=cv2.INTER_AREA
        )
        analysis_mask = cv2.resize(
            valid.astype(np.uint8),
            (analysis_width, analysis_height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    else:
        analysis_image = image
        analysis_mask = valid

    boxes = _patches_for_mask(analysis_mask)
    eligible: list[tuple[tuple[int, int, int, int], torch.Tensor]] = []
    transform = inference_transform()
    for box in boxes:
        x1, y1, x2, y2 = box
        patch_mask = analysis_mask[y1:y2, x1:x2]
        if patch_mask.size == 0 or float(patch_mask.mean()) < MIN_SKIN_FRACTION:
            continue
        patch = Image.fromarray(analysis_image[y1:y2, x1:x2])
        eligible.append((box, transform(patch)))
    if not eligible:
        return {
            "analysis_quality": quality,
            "coordinate_space": "EXIF-oriented uploaded image pixels",
            "map_semantics": "experimental patch-level category response; not detection",
            "channels": empty_channels,
        }

    target_device = torch.device(device)
    model = model.to(target_device).eval()
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for offset in range(0, len(eligible), batch_size):
            batch = torch.stack(
                [item[1] for item in eligible[offset : offset + batch_size]]
            ).to(target_device)
            probabilities.extend(
                torch.softmax(model(batch), dim=1).float().cpu().numpy()
            )

    response_maps = {
        feature: np.zeros(analysis_mask.shape, dtype=np.float32)
        for feature in FEATURE_CLASSES
    }
    response_counts = np.zeros(analysis_mask.shape, dtype=np.float32)
    for (x1, y1, x2, y2), scores in zip(
        (item[0] for item in eligible), probabilities, strict=True
    ):
        patch_mask = analysis_mask[y1:y2, x1:x2]
        response_counts[y1:y2, x1:x2] += patch_mask
        for feature, class_name in FEATURE_CLASSES.items():
            class_index = label_list.index(class_name)
            response_maps[feature][y1:y2, x1:x2] += (
                patch_mask * float(scores[class_index])
            )

    channels: dict[str, dict[str, Any]] = {}
    for feature, response in response_maps.items():
        np.divide(response, response_counts, out=response, where=response_counts > 0)
        response[~analysis_mask] = 0
        if scale < 1.0:
            response = cv2.resize(
                response, (width, height), interpolation=cv2.INTER_LINEAR
            )
            response[~valid] = 0
        channels[feature] = {
            "available": True,
            "status": "experimental_candidate",
            "reason": None,
            "map": np.clip(response, 0.0, 1.0).astype(np.float32),
            "patch_count": len(eligible),
            "score_semantics": (
                f"Mean {FEATURE_CLASSES[feature]!r} softmax score across overlapping image crops; "
                "not a medical probability or finding confidence."
            ),
        }
    return {
        "analysis_quality": quality,
        "coordinate_space": "EXIF-oriented uploaded image pixels",
        "map_semantics": (
            "Coarse patch-category responses clipped to the landmark-derived "
            "face-skin mask. Experimental and not validated as localization."
        ),
        "channels": channels,
    }
