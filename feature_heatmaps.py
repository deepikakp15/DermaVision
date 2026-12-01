"""Shared, conservative rendering for experimental facial feature candidates."""

from __future__ import annotations

import numpy as np


FEATURE_PALETTES: dict[str, tuple[tuple[float, tuple[int, int, int]], ...]] = {
    "redness": (
        (0.0, (37, 99, 235)),
        (0.22, (6, 182, 212)),
        (0.44, (34, 197, 94)),
        (0.66, (250, 204, 21)),
        (0.84, (249, 115, 22)),
        (1.0, (220, 38, 38)),
    ),
    "pigmentation": (
        (0.0, (37, 99, 235)),
        (0.22, (6, 182, 212)),
        (0.44, (34, 197, 94)),
        (0.66, (250, 204, 21)),
        (0.84, (249, 115, 22)),
        (1.0, (220, 38, 38)),
    ),
    "pores": (
        (0.0, (37, 99, 235)),
        (0.22, (6, 182, 212)),
        (0.44, (34, 197, 94)),
        (0.66, (250, 204, 21)),
        (0.84, (249, 115, 22)),
        (1.0, (220, 38, 38)),
    ),
    "wrinkles": (
        (0.0, (37, 99, 235)),
        (0.22, (6, 182, 212)),
        (0.44, (34, 197, 94)),
        (0.66, (250, 204, 21)),
        (0.84, (249, 115, 22)),
        (1.0, (220, 38, 38)),
    ),
}


def validate_localized_map(
    response: np.ndarray,
    skin_mask: np.ndarray,
    *,
    min_pixels: int = 3,
    max_coverage: float = 0.15,
) -> tuple[bool, str | None]:
    """Reject malformed, empty, non-finite, out-of-mask, or diffuse responses."""
    values = np.asarray(response)
    valid = np.asarray(skin_mask)
    if values.ndim != 2 or valid.ndim != 2 or values.shape != valid.shape:
        return False, "Map and valid facial-skin mask must be aligned 2D arrays."
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        return False, "Map contains invalid or non-finite values."
    if np.any(values < 0) or np.any(values > 1):
        return False, "Map values must be in [0, 1]."
    skin = valid > 0
    if not np.any(skin):
        return False, "No valid facial-skin pixels are available."
    active = (values > 0) & skin
    count = int(np.count_nonzero(active))
    if count < min_pixels:
        return False, "No supported localized feature candidates were found."
    if count / int(np.count_nonzero(skin)) > max_coverage:
        return False, "Candidate response is diffuse across facial skin and was withheld."
    if np.any((values > 0) & ~skin):
        return False, "Map extends outside the valid facial-skin mask."
    return True, None


def colorize_feature_map(
    response: np.ndarray,
    feature: str,
    *,
    skin_mask: np.ndarray | None = None,
    opacity: float = 0.58,
) -> np.ndarray:
    """Return a masked RGBA feature palette with fixed-scale, smooth alpha."""
    if feature not in FEATURE_PALETTES:
        raise ValueError(f"No heatmap palette is configured for {feature!r}.")
    values = np.asarray(response, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Feature response must be a finite 2D map.")
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("Feature response values must be in [0, 1].")
    if not np.isfinite(opacity) or not 0 <= opacity <= 1:
        raise ValueError("Opacity must be between 0 and 1.")
    valid = np.ones(values.shape, dtype=bool)
    if skin_mask is not None:
        mask = np.asarray(skin_mask)
        if (
            mask.ndim != 2
            or mask.shape != values.shape
            or mask.dtype.kind not in "buif"
            or not np.isfinite(mask).all()
        ):
            raise ValueError("Facial-skin mask must be a finite aligned 2D array.")
        valid = mask > 0
    stops = FEATURE_PALETTES[feature]
    rgb = np.stack([
        np.interp(values, [stop[0] for stop in stops], [stop[1][c] for stop in stops])
        for c in range(3)
    ], axis=-1)
    # Preserve weak relative variation while keeping exact zero fully transparent.
    strength = np.clip(values, 0, 1)
    strength = np.sqrt(strength)
    alpha = np.rint(strength * opacity * 255).astype(np.uint8)
    alpha[(values <= 0) | ~valid] = 0
    rgb[alpha == 0] = 0
    return np.dstack((np.rint(rgb).astype(np.uint8), alpha))


def blend_feature_overlay(
    image_rgb: np.ndarray,
    response: np.ndarray,
    skin_mask: np.ndarray,
    feature: str,
    *,
    opacity: float = 0.58,
) -> np.ndarray:
    """Blend a candidate heatmap over the source while retaining image texture."""
    image = np.asarray(image_rgb)
    values = np.asarray(response, dtype=np.float32)
    valid = np.asarray(skin_mask) > 0
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an HxWx3 uint8 RGB image.")
    if values.shape != image.shape[:2] or valid.shape != image.shape[:2]:
        raise ValueError("Image, response, and facial-skin mask must be aligned.")
    rgba = colorize_feature_map(
        values, feature, skin_mask=valid, opacity=opacity
    )
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return np.rint(image * (1 - alpha) + rgba[:, :, :3] * alpha).astype(np.uint8)
