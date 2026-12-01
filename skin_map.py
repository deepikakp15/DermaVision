"""Image-space skin appearance maps for a single front-facing portrait.

These deterministic color and texture filters produce visual estimates, not
clinical findings. Detection stays at native photo resolution; only returned
preview maps are reduced for browser transport.
"""

from __future__ import annotations

import base64
from typing import Any

import cv2
import numpy as np
from skimage.filters import sato


FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
]
EYES = [
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
]
BROWS = [
    [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
]
LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318,
    402, 317, 14, 87, 178, 88, 95, 78,
]
LIP_REGION_LANDMARKS = tuple(LIPS)


class RetakePhoto(ValueError):
    """The input does not meet the minimum photo quality for a skin map."""


def _polygon_mask(shape: tuple[int, int], landmarks: np.ndarray, indices: list[int], scale: tuple[int, int]) -> np.ndarray:
    height, width = shape
    points = np.round(landmarks[indices, :2] * np.array([scale[0] - 1, scale[1] - 1])).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    result = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(result, [points], 255)
    return result


def build_lip_region_mask(
    image_shape: tuple[int, int], landmark_list: list[list[float]] | np.ndarray
) -> np.ndarray:
    """Build a padded, color-independent mask for both lips from face landmarks."""
    if len(image_shape) != 2 or min(image_shape) <= 0:
        raise ValueError("A non-empty image shape is required for the lip mask.")
    height, width = image_shape
    points = np.asarray(landmark_list, dtype=np.float32)
    if (
        points.ndim != 2
        or points.shape[0] < 468
        or points.shape[1] < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError("At least 468 finite face landmarks are required for the lip mask.")
    face_width = abs(float(points[454, 0] - points[234, 0])) * width
    if face_width < 1:
        raise ValueError("Face landmarks do not define a usable lip-mask scale.")

    lip_points = points[list(LIP_REGION_LANDMARKS), :2]
    lip_points = np.clip(lip_points, 0.0, 1.0)
    lip_points = np.round(
        lip_points * np.asarray([width - 1, height - 1], dtype=np.float32)
    ).astype(np.int32)
    hull = cv2.convexHull(lip_points)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)

    margin = max(2, round(face_width * 0.015))
    kernel_size = 2 * margin + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    return cv2.dilate(mask, kernel, iterations=1)


def _normalise(response: np.ndarray, mask: np.ndarray, low: float = 35, high: float = 98) -> np.ndarray:
    values = response[mask > 0]
    if values.size == 0:
        return np.zeros(response.shape, dtype=np.float32)
    lo, hi = np.percentile(values, [low, high]).astype(np.float32)
    if hi <= lo + 1e-5:
        return np.zeros(response.shape, dtype=np.float32)
    normalized = np.clip((response - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    normalized[mask == 0] = 0
    return normalized


def _score(values: np.ndarray, mask: np.ndarray) -> float:
    selected = values[mask > 0]
    if selected.size == 0:
        return 0.0
    # Documented image-score calibration: 60% masked mean + 40% masked p90.
    return round(float(np.clip(100 * (0.6 * selected.mean() + 0.4 * np.percentile(selected, 90)), 0, 100)), 1)


def _large_local_mean(image: np.ndarray, sigma: float) -> np.ndarray:
    """Approximate a Gaussian mean with three fast box passes at native resolution."""
    width = max(3, int(round(2 * sigma)) | 1)
    mean = image
    for _ in range(3):
        mean = cv2.blur(mean, (width, width), borderType=cv2.BORDER_REFLECT)
    return mean


def _encode_map(crop_map: np.ndarray, crop_bounds: tuple[int, int, int, int], size: tuple[int, int]) -> str:
    width, height = size
    x0, y0, x1, y1 = crop_bounds
    scale = min(1.0, 1024.0 / max(width, height))
    out_width, out_height = max(1, round(width * scale)), max(1, round(height * scale))
    small = np.zeros((out_height, out_width), dtype=np.uint8)
    ox0, oy0 = round(x0 * scale), round(y0 * scale)
    ox1, oy1 = round(x1 * scale), round(y1 * scale)
    roi = np.clip(crop_map * 255, 0, 255).astype(np.uint8)
    if ox1 > ox0 and oy1 > oy0:
        small[oy0:oy1, ox0:ox1] = cv2.resize(roi, (ox1 - ox0, oy1 - oy0), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".png", small, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Could not encode a skin map.")
    return base64.b64encode(encoded).decode("ascii")


def _components(
    response: np.ndarray,
    mask: np.ndarray,
    source_size: tuple[int, int],
    threshold: float,
    min_area: int,
    max_area: int,
    crop_origin: tuple[int, int] = (0, 0),
    limit: int = 300,
) -> list[dict[str, float]]:
    height, width = source_size
    binary = ((response >= threshold) & (mask > 0)).astype(np.uint8)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(binary, connectivity=8)
    component_labels = labels.astype(np.int64, copy=False).ravel()
    sums = np.bincount(component_labels, weights=response.ravel(), minlength=count)
    found: list[dict[str, float]] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x, y = centers[label]
        x += crop_origin[0]
        y += crop_origin[1]
        radius = float(np.sqrt(area / np.pi))
        found.append({
            "x": round(float(x / width), 6),
            "y": round(float(y / height), 6),
            "radius": round(radius / max(width, height), 6),
            "contrast": round(float(sums[label] / max(1, int(stats[label, cv2.CC_STAT_AREA]))), 3),
        })
    return sorted(found, key=lambda item: item["contrast"], reverse=True)[:limit]


def _face_pose(landmarks: np.ndarray) -> tuple[float, float]:
    # Ratios of facial landmarks are approximate pose cues, not calibrated angles.
    eye_left = landmarks[33, :2]
    eye_right = landmarks[263, :2]
    nose = landmarks[1, :2]
    left_distance = max(1e-5, abs(float(nose[0] - eye_left[0])))
    right_distance = max(1e-5, abs(float(eye_right[0] - nose[0])))
    yaw_ratio = (right_distance - left_distance) / (right_distance + left_distance)
    yaw = float(np.degrees(np.arcsin(np.clip(yaw_ratio, -0.95, 0.95))))
    eye_y = float((eye_left[1] + eye_right[1]) / 2)
    mouth_y = float((landmarks[13, 1] + landmarks[14, 1]) / 2)
    vertical_span = max(1e-5, mouth_y - eye_y)
    nose_ratio = float((nose[1] - eye_y) / vertical_span)
    pitch = float(np.clip((nose_ratio - 0.5) * 70, -45, 45))
    return yaw, pitch


def build_skin_map(rgb: np.ndarray, landmark_list: list[list[float]]) -> dict[str, Any]:
    """Create native-resolution appearance responses and transport-sized maps."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an 8-bit RGB photo.")
    height, width = rgb.shape[:2]
    points = np.asarray(landmark_list, dtype=np.float32)
    if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 3:
        raise RetakePhoto("Retake photo: no complete face was found. Center your full face and try again.")

    face_width_px = abs(float(points[454, 0] - points[234, 0])) * width
    if face_width_px < 400:
        raise RetakePhoto("Retake photo: move closer so your face is at least 400 pixels wide.")

    xy = points[:, :2] * np.array([width - 1, height - 1], dtype=np.float32)
    x0 = max(0, int(np.floor(xy[:, 0].min())) - 8)
    x1 = min(width, int(np.ceil(xy[:, 0].max())) + 9)
    y0 = max(0, int(np.floor(xy[:, 1].min())) - 8)
    y1 = min(height, int(np.ceil(xy[:, 1].max())) + 9)
    if x1 <= x0 or y1 <= y0:
        raise RetakePhoto("Retake photo: no face was found. Center your face and try again.")

    full_face_mask = _polygon_mask((height, width), points, FACE_OVAL, (width, height))
    for contour in EYES + BROWS + [LIPS]:
        full_face_mask[_polygon_mask((height, width), points, contour, (width, height)) > 0] = 0
    full_face_mask[build_lip_region_mask((height, width), points) > 0] = 0
    # Exclude the nostril openings while retaining the nose bridge and tip.
    for index in (98, 327):
        cx, cy = np.round(xy[index]).astype(int)
        cv2.ellipse(full_face_mask, (int(cx), int(cy)), (max(3, round(face_width_px * 0.012)), max(2, round(face_width_px * 0.008))), 0, 0, 360, 0, -1)

    rgb_crop = rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY)
    crop_mask = full_face_mask[y0:y1, x0:x1]
    face_pixels = gray[crop_mask > 0]
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    laplacian_variance = float(laplacian[crop_mask > 0].var()) if np.any(crop_mask > 0) else 0.0
    mean_luminance = float(face_pixels.mean()) if face_pixels.size else float(gray.mean())
    clipped_fraction = float(np.mean((face_pixels <= 8) | (face_pixels >= 247))) if face_pixels.size else 1.0
    yaw, pitch = _face_pose(points)
    failures: list[str] = []
    if laplacian_variance < 38:
        failures.append("the face is blurry")
    if mean_luminance < 48:
        failures.append("the face is too dark")
    elif mean_luminance > 218 or clipped_fraction > 0.24:
        failures.append("the face is overexposed")
    if abs(yaw) > 20 or abs(pitch) > 20:
        failures.append("the face is turned or tilted too far from the camera")
    if failures:
        reason = ", ".join(failures)
        raise RetakePhoto(f"Retake photo: {reason}. Use a sharp, evenly lit, front-facing photo.")

    # Work on the native-resolution face crop only. The crop is not resized.
    lab = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0].astype(np.float32)
    a_channel = lab[:, :, 1].astype(np.float32) - 128.0
    b_channel = lab[:, :, 2].astype(np.float32) - 128.0
    base_selection = crop_mask > 0
    if int(np.count_nonzero(base_selection)) < 1000:
        raise RetakePhoto("Retake photo: face skin could not be isolated. Use a clear, front-facing photo.")
    baseline_a = float(np.median(a_channel[base_selection]))
    baseline_b = float(np.median(b_channel[base_selection]))
    baseline_l = float(np.median(l_channel[base_selection]))
    skin_test = (
        (np.abs(a_channel - baseline_a) < 27)
        & (b_channel > baseline_b - 25)
        & (b_channel < baseline_b + 32)
        & (l_channel > 10)
    )
    skin_mask = (base_selection & skin_test).astype(np.uint8) * 255
    morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, morph)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, morph)
    if int(np.count_nonzero(skin_mask)) < 1000:
        raise RetakePhoto("Retake photo: face skin could not be isolated. Use a clear, evenly lit photo.")
    refined_skin_pixels = skin_mask > 0
    baseline_l = float(np.median(l_channel[refined_skin_pixels]))
    baseline_a = float(np.median(a_channel[refined_skin_pixels]))
    baseline_b = float(np.median(b_channel[refined_skin_pixels]))
    skin_test = (
        (np.abs(a_channel - baseline_a) < 27)
        & (b_channel > baseline_b - 25)
        & (b_channel < baseline_b + 32)
        & (l_channel > 10)
    )
    skin_mask = (base_selection & skin_test).astype(np.uint8) * 255
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, morph)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, morph)
    if int(np.count_nonzero(skin_mask)) < 1000:
        raise RetakePhoto("Retake photo: face skin could not be isolated. Use a clear, evenly lit photo.")
    final_skin_pixels = skin_mask > 0
    baseline_l = float(np.median(l_channel[final_skin_pixels]))
    baseline_a = float(np.median(a_channel[final_skin_pixels]))
    baseline_b = float(np.median(b_channel[final_skin_pixels]))

    face_left, face_right = float(xy[:, 0].min()), float(xy[:, 0].max())
    face_top, face_bottom = float(xy[:, 1].min()), float(xy[:, 1].max())
    face_center = (face_left + face_right) / 2
    face_span_x = max(1.0, face_right - face_left)
    face_span_y = max(1.0, face_bottom - face_top)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    nx = (xx - face_center) / face_span_x
    ny = (yy - face_top) / face_span_y

    left_cheek = (ny >= 0.43) & (ny < 0.76) & (nx < -0.20) & (nx > -0.49)
    right_cheek = (ny >= 0.43) & (ny < 0.76) & (nx > 0.20) & (nx < 0.49)
    zone_shapes = {
        "forehead": (ny >= 0.08) & (ny < 0.36) & (np.abs(nx) < 0.43),
        "left_cheek": left_cheek,
        "right_cheek": right_cheek,
        "cheeks": left_cheek | right_cheek,
        "t_zone": (ny >= 0.31) & (ny < 0.72) & (np.abs(nx) < 0.19),
        "chin": (ny >= 0.72) & (ny < 0.96) & (np.abs(nx) < 0.35),
        "under_eye": (ny >= 0.39) & (ny < 0.56) & (np.abs(nx) >= 0.12) & (np.abs(nx) < 0.32),
    }
    zones = {name: (skin_mask > 0) & shape for name, shape in zone_shapes.items()}
    valid_zone = skin_mask > 0
    sigma = max(3.0, face_width_px * 0.04)
    local_l = _large_local_mean(l_channel, sigma)
    local_a = _large_local_mean(a_channel, sigma)
    local_b = _large_local_mean(b_channel, sigma)

    rgb_f = rgb_crop.astype(np.float32)
    red_green = (rgb_f[:, :, 0] - rgb_f[:, :, 1]) / (rgb_f.sum(axis=2) + 1.0)
    rg_baseline = float(np.median(red_green[valid_zone]))
    a_residual = np.maximum(
        0,
        0.65 * (a_channel - local_a) + 0.35 * (a_channel - baseline_a) - 2.0,
    )
    rg_residual = np.maximum(0, red_green - rg_baseline - 0.015)
    redness_raw = 0.65 * np.clip(a_residual / 16.0, 0, 1) + 0.35 * np.clip(rg_residual / 0.13, 0, 1)
    redness = _normalise(redness_raw, skin_mask)

    dark_residual = np.maximum(0, local_l - l_channel - 3.0)
    dark_dog = np.zeros_like(l_channel, dtype=np.float32)
    pore_dog = np.zeros_like(l_channel, dtype=np.float32)
    for scale in (1.2, 2.4, 4.8, 8.0):
        narrow = cv2.GaussianBlur(l_channel, (0, 0), sigmaX=scale, sigmaY=scale)
        broad = cv2.GaussianBlur(l_channel, (0, 0), sigmaX=scale * 1.65, sigmaY=scale * 1.65)
        dark_dog = np.maximum(dark_dog, np.maximum(0, broad - narrow) / np.sqrt(scale))
        if scale <= 2.4:
            pore_dog = np.maximum(pore_dog, np.maximum(0, broad - narrow) / np.sqrt(scale))
    brown_local = (b_channel - local_b) + 0.25 * (a_channel - local_a)
    brown_person = (b_channel - baseline_b) + 0.25 * (a_channel - baseline_a)
    brown_shift = np.clip((0.5 * brown_local + 0.5 * brown_person) / 24.0, 0, 1)
    baseline_dark_gate = np.clip((baseline_l + 12.0 - l_channel) / 28.0, 0.0, 1.0)
    dark_raw = baseline_dark_gate * (
        0.45 * np.clip(dark_residual / 32.0, 0, 1)
        + 0.35 * np.clip(dark_dog / 10.0, 0, 1)
        + 0.20 * brown_shift
    )
    dark_spots = _normalise(dark_raw, skin_mask)

    pore_zone = zones["cheeks"] | zones["t_zone"] | zones["forehead"]
    pore_baseline_gate = np.clip((baseline_l + 12.0 - l_channel) / 40.0, 0.0, 1.0)
    pores = _normalise(pore_dog * pore_baseline_gate, (pore_zone.astype(np.uint8) * 255))
    pore_binary = ((pores > 0.72) & pore_zone).astype(np.uint8)
    _, _, pore_stats, _ = cv2.connectedComponentsWithStats(pore_binary, connectivity=8)
    pore_sizes = pore_stats[1:, cv2.CC_STAT_AREA]
    pore_keep = (pore_sizes >= 2) & (pore_sizes <= 60)
    pore_count_filtered = int(np.count_nonzero(pore_keep))

    # Filter the full-resolution wrinkle-zone ROI; no analysis pixels are resized.
    l_unit = np.clip(l_channel / 255.0, 0, 1).astype(np.float32)
    ridge_zones = zones["forehead"] | zones["under_eye"] | ((ny >= 0.43) & (ny < 0.77) & (np.abs(nx) >= 0.12) & (np.abs(nx) < 0.34) & valid_zone)
    ridge_y, ridge_x = np.nonzero(ridge_zones)
    ridge = np.zeros_like(l_unit)
    if ridge_y.size:
        padding = 8
        ry0 = max(0, int(ridge_y.min()) - padding)
        ry1 = min(l_unit.shape[0], int(ridge_y.max()) + padding + 1)
        rx0 = max(0, int(ridge_x.min()) - padding)
        rx1 = min(l_unit.shape[1], int(ridge_x.max()) + padding + 1)
        ridge[ry0:ry1, rx0:rx1] = sato(
            l_unit[ry0:ry1, rx0:rx1],
            sigmas=range(1, 4, 2),
            black_ridges=True,
            mode="reflect",
        )
    ridge *= np.clip((baseline_l + 16.0 - l_channel) / 60.0, 0.0, 1.0)
    wrinkles = _normalise(np.asarray(ridge, dtype=np.float32), ridge_zones.astype(np.uint8) * 255)
    del ridge

    high_pass = l_channel - cv2.GaussianBlur(l_channel, (0, 0), sigmaX=2.0, sigmaY=2.0)
    local_mean = cv2.GaussianBlur(high_pass, (0, 0), sigmaX=5.0, sigmaY=5.0)
    local_square = cv2.GaussianBlur(high_pass * high_pass, (0, 0), sigmaX=5.0, sigmaY=5.0)
    local_std = np.sqrt(np.maximum(0, local_square - local_mean * local_mean))
    texture = _normalise(local_std, skin_mask)

    blemish_local = cv2.GaussianBlur(redness_raw, (0, 0), sigmaX=2.0, sigmaY=2.0)
    blemish_surround = cv2.GaussianBlur(redness_raw, (0, 0), sigmaX=7.0, sigmaY=7.0)
    blemish_raw = np.maximum(0, blemish_local - blemish_surround) + 0.35 * redness_raw
    blemishes = _normalise(blemish_raw, skin_mask)

    maps_crop = {
        "redness": redness,
        "dark_spots": dark_spots,
        "pores": pores,
        "wrinkles": wrinkles,
        "blemishes": blemishes,
        "texture": texture,
        "mask": valid_zone.astype(np.float32),
    }
    maps = {name: _encode_map(value, (x0, y0, x1, y1), (width, height)) for name, value in maps_crop.items()}

    spot_area_min = max(4, int(face_width_px * face_width_px * 0.000002))
    spot_area_max = max(500, int(face_width_px * face_width_px * 0.0015))
    spots = _components(dark_spots, skin_mask, (height, width), 0.62, spot_area_min, spot_area_max, (x0, y0))
    blemish_area_min = 28  # approximately a 3 px radius at native resolution
    blemish_area_max = 1963  # approximately a 25 px radius at native resolution
    blemish_list = _components(blemishes, skin_mask, (height, width), 0.64, blemish_area_min, blemish_area_max, (x0, y0))

    scores = {name: _score(value, skin_mask) for name, value in maps_crop.items() if name != "mask"}
    zone_scores = {
        zone: {name: _score(value, zone_mask.astype(np.uint8) * 255) for name, value in maps_crop.items() if name != "mask"}
        for zone, zone_mask in zones.items()
    }
    pore_density = {}
    for zone, zone_mask in zones.items():
        _, _, zone_stats, _ = cv2.connectedComponentsWithStats(
            ((pores > 0.72) & zone_mask).astype(np.uint8), connectivity=8,
        )
        zone_areas = zone_stats[1:, cv2.CC_STAT_AREA]
        zone_pore_count = int(np.count_nonzero((zone_areas >= 2) & (zone_areas <= 60)))
        pore_density[zone] = round(float((zone_pore_count * 10000) / max(1, np.count_nonzero(zone_mask))), 2)
    quality = {
        "passed": True,
        "face_width_px": round(face_width_px, 1),
        "laplacian_variance": round(laplacian_variance, 2),
        "mean_face_luminance_0_255": round(mean_luminance, 1),
        "estimated_yaw_degrees": round(yaw, 1),
        "estimated_pitch_degrees": round(pitch, 1),
        "notes": ["Photo passed blur, exposure, face-size, and approximate pose gates."],
    }
    summary_labels = {
        "redness": "red-channel contrast",
        "dark_spots": "dark/brown local contrast",
        "pores": "fine-scale texture response",
        "wrinkles": "line-like texture response",
        "texture": "surface texture variation",
        "blemishes": "localized red contrast",
    }
    summary_name, summary_score = max(((key, value) for key, value in scores.items() if isinstance(value, (int, float))), key=lambda item: item[1])
    summary = f"Image-based appearance estimates are strongest for {summary_labels.get(summary_name, summary_name)} ({summary_score:.0f}/100). This is not a diagnosis or condition detection."
    return {
        "quality": quality,
        "size": {"width": width, "height": height},
        "maps": maps,
        "map_semantics": {
            "localization": "heuristic_rgb_appearance_only",
            "condition_masks_available": False,
            "layers": {
                "redness": "local red-channel and Lab color contrast; not inflammation diagnosis",
                "dark_spots": "dark and brown local contrast; not pigmentation diagnosis",
                "pores": "small-scale image texture response; not pore diagnosis",
                "wrinkles": "line-like image texture response; not wrinkle diagnosis",
                "blemishes": "red-spot appearance candidates; not acne diagnosis",
                "texture": "local luminance variation; not a condition diagnosis",
                "mask": "heuristic face-skin region; not semantic segmentation",
            },
        },
        "scores": scores,
        "zones": {"scores": zone_scores, "pore_density_per_10000_skin_pixels": pore_density},
        "spots": spots,
        "blemishes": blemish_list,
        "pore_count": pore_count_filtered,
        "summary": summary,
        "method_notes": [
            "All appearance filters operate on native-resolution pixels; only PNG map transport images are resized to a maximum 1024-pixel long side.",
            "The 4%-face-width local mean is approximated by three box-filter passes, a fast Gaussian approximation that avoids reducing analysis resolution.",
            "Per-person median Lab values are estimated inside the refined face-skin mask; redness, brown shift, dark contrast, and local responses are referenced to those baselines.",
            "Redness uses local Lab a* residual and normalized red-green difference; dark-spot candidates use local luminance residual, multiscale difference-of-Gaussians, and brown-channel shift.",
            "Pore candidates use small-scale difference-of-Gaussians; wrinkle lines use a two-scale Sato ridge filter in the full-resolution wrinkle-zone crop; texture is local high-pass luminance standard deviation.",
            "Each score is 0.6 × the masked mean + 0.4 × the masked 90th percentile of its normalized response, scaled to 0–100; it is not clinical severity.",
            "Blemishes are appearance-based red-spot candidates only, not acne diagnoses.",
        ],
        "limitations": [
            "Lighting, camera processing, makeup, compression, and skin tone can change these image-based appearance estimates.",
            "The maps are heuristic filters, not a clinically validated diagnostic model.",
            "Hydration and clinical severity are not measured; scores do not establish condition presence.",
        ],
    }
