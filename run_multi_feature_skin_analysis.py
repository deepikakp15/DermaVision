#!/usr/bin/env python3
"""Generate experimental image-cue and DECA UV debug maps for one portrait."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from hybrid_skin_analysis import (
    assess_face_map_quality,
    build_landmark_skin_mask,
    transfer_maps_to_uv,
)
from reconstruction import detect_face_landmarks, reconstruct_face
from skin_feature_localization import FEATURE_CLASSES, localize_skin_features


def _write_png(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not save debug image: {path}")


def _render_overlay(image_rgb: np.ndarray, values: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(
        np.rint(np.clip(values, 0.0, 1.0) * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    alpha = np.clip(values, 0.0, 1.0)[..., None] * 0.40
    return np.rint(image_rgb * (1.0 - alpha) + heat_rgb * alpha).astype(np.uint8)


def run(portrait: Path, output_dir: Path) -> dict[str, Any]:
    portrait = portrait.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(portrait) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image.width < 160 or image.height < 160:
        raise ValueError("Portrait must be at least 160 × 160 pixels.")
    image_rgb = np.asarray(image, dtype=np.uint8)
    landmarks = detect_face_landmarks(image)
    skin_mask = build_landmark_skin_mask(image_rgb, landmarks)
    quality = assess_face_map_quality(image_rgb, skin_mask, landmarks)
    _write_png(output_dir / "source_portrait.png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    _write_png(output_dir / "facial_skin_mask.png", skin_mask)

    summary: dict[str, Any] = {
        "source_portrait": portrait.as_posix(),
        "output_dir": output_dir.as_posix(),
        "image_size": {"width": image.width, "height": image.height},
        "quality": quality,
        "analysis": "sparse experimental image-cue candidates; not validated detections",
        "channels": {},
        "uv_transfer": {"available": False},
    }
    if not quality["suitable"]:
        reason = "Unable to assess: " + "; ".join(quality["reasons"]) + "."
        summary["channels"] = {
            feature: {"available": False, "status": "unable_to_assess", "reason": reason}
            for feature in FEATURE_CLASSES
        }
        summary["channels"]["acne"] = {
            "available": None,
            "status": "separate_detector",
            "reason": "Use the unchanged /api/acne-detections endpoint.",
        }
        (output_dir / "analysis_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    localized = localize_skin_features(
        image_rgb,
        skin_mask,
        landmark_list=landmarks,
    )
    available_maps: dict[str, np.ndarray] = {}
    for feature, channel in localized["channels"].items():
        if not channel["available"] or channel["map"] is None:
            summary["channels"][feature] = {
                key: value
                for key, value in channel.items()
                if key != "map"
            }
            continue
        values = channel["map"]
        available_maps[feature] = values
        _write_png(
            output_dir / f"{feature}_candidate_source.png",
            np.rint(values * 255).astype(np.uint8),
        )
        _write_png(
            output_dir / f"{feature}_candidate_preview.png",
            cv2.cvtColor(_render_overlay(image_rgb, values), cv2.COLOR_RGB2BGR),
        )
        summary["channels"][feature] = {
            key: value
            for key, value in channel.items()
            if key != "map"
        }
        summary["channels"][feature]["response_range"] = [
            float(values.min()),
            float(values.max()),
        ]
        summary["channels"][feature]["nonzero_pixel_fraction"] = float(
            np.count_nonzero(values) / values.size
        )
    summary["channels"]["acne"] = {
        "available": None,
        "status": "separate_detector",
        "reason": "Use the unchanged /api/acne-detections endpoint.",
    }
    if available_maps:
        reconstruction = reconstruct_face(image, landmarks)
        uv_maps = transfer_maps_to_uv(
            available_maps,
            reconstruction["projection"],
            image.size,
        )
        for feature, atlas in uv_maps.items():
            _write_png(output_dir / f"{feature}_candidate_uv.png", atlas)
        summary["uv_transfer"] = {
            "available": True,
            "uv_size": int(reconstruction["texture_resolution"]),
            "mapping": "existing same-photo DECA photo-to-UV correspondences",
            "limitations": "Projection transfers candidate pixels; it does not validate localization.",
        }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent / "runs" / "multi-feature-debug",
    )
    parser.add_argument(
        "--experimental",
        action="store_true",
        help="Deprecated compatibility flag; all outputs are explicitly experimental candidates.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments.portrait, arguments.output_dir)
