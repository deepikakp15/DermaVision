#!/usr/bin/env python3
"""Run the isolated hybrid candidate-map workflow on one local portrait."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from acne_detector import DEFAULT_CONFIDENCE, AcneDetector
from hybrid_skin_analysis import (
    analyze_hybrid_image,
    build_landmark_skin_mask,
    write_debug_preview,
)


def _load_skin_mask(
    image: Image.Image,
    image_rgb: np.ndarray,
    mask_path: Path | None,
    landmarks: list[list[float]] | None,
) -> tuple[np.ndarray, list[list[float]] | None, str]:
    height, width = image_rgb.shape[:2]
    if mask_path is not None:
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Could not read the face/skin mask: {mask_path}")
        if mask.shape != (height, width):
            raise ValueError(
                f"Mask size {mask.shape[1]}x{mask.shape[0]} does not match the "
                f"oriented image size {width}x{height}."
            )
        return mask, landmarks, "explicit pixel-aligned mask"

    from reconstruction import detect_face_landmarks
    from skin_map import RetakePhoto, build_skin_map

    if landmarks is None:
        landmarks = detect_face_landmarks(image)
    try:
        appearance = build_skin_map(image_rgb, landmarks)
    except RetakePhoto as exc:
        reason = str(exc)
        if "the face is blurry" not in reason or any(
            issue in reason
            for issue in ("too dark", "overexposed", "turned or tilted")
        ):
            raise
        mask = build_landmark_skin_mask(image_rgb, landmarks)
        return (
            mask,
            landmarks,
            f"blur quality gate warning; used landmark/color mask instead: {reason}",
        )
    encoded_mask = base64.b64decode(appearance["maps"]["mask"], validate=True)
    mask = cv2.imdecode(
        np.frombuffer(encoded_mask, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
    )
    if mask is None:
        raise RuntimeError("The existing skin-map pipeline returned an invalid mask.")
    if mask.shape != (height, width):
        # The existing API intentionally downsamples maps to at most 1024px.
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask, landmarks, "existing skin_map refined face/skin mask"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Local portrait image")
    parser.add_argument(
        "--mask",
        type=Path,
        help="Optional pixel-aligned grayscale face/skin mask; otherwise use existing face landmarks",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/hybrid-skin-analysis/debug"),
    )
    parser.add_argument("--acne-confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument(
        "--project-uv",
        action="store_true",
        help="Deprecated; no unvalidated pigmentation/redness UV maps are generated",
    )
    args = parser.parse_args()
    if not 0 <= args.acne_confidence <= 1:
        parser.error("--acne-confidence must be between 0 and 1")

    with Image.open(args.image) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    image_rgb = np.asarray(photo, dtype=np.uint8)
    landmarks: list[list[float]] | None = None
    face_skin_mask, landmarks, mask_source = _load_skin_mask(
        photo, image_rgb, args.mask, landmarks
    )

    detector = AcneDetector()
    detector.initialize()
    capability = detector.capability()
    acne_detections = (
        detector.predict(photo, args.acne_confidence)
        if capability["available"]
        else None
    )
    result = analyze_hybrid_image(
        image_rgb,
        face_skin_mask,
        acne_detections=acne_detections,
        landmark_list=landmarks,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    channels = result["channels"]
    mask_preview = (np.asarray(face_skin_mask) > 0).astype(np.uint8) * 255
    if not cv2.imwrite(
        str(args.output_dir / "face_skin_mask.png"),
        mask_preview,
    ):
        raise RuntimeError("Could not save the face/skin mask preview.")
    write_debug_preview(
        image_rgb,
        face_skin_mask,
        channels,
        str(args.output_dir / "hybrid_debug.png"),
    )

    uv_status: dict[str, str | bool] = {
        "available": False,
        "reason": "Unavailable: candidate channels are withheld and no UV atlases are generated.",
    }
    if args.project_uv:
        uv_status = {
            "available": False,
            "reason": "--project-uv was requested, but no unvalidated candidate map is projected.",
        }

    summary = {
        "image": str(args.image.resolve()),
        "image_size": result["image_size"],
        "mask_source": (
            str(args.mask.resolve()) if args.mask else mask_source
        ),
        "analysis_quality": result["analysis_quality"],
        "acne": {
            "available": capability["available"],
            "reason": capability["reason"],
            "confidence_threshold": args.acne_confidence,
            "detection_count": len(acne_detections) if acne_detections is not None else None,
            "detections": acne_detections,
        },
        "candidate_maps": {
            name: {"available": channel["available"], "reason": channel["reason"]}
            for name, channel in channels.items()
            if name in {"pigmentation", "redness"}
        },
        "uv_transfer": uv_status,
        "debug_preview": str((args.output_dir / "hybrid_debug.png").resolve()),
    }
    (args.output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"Debug mask and montage saved under: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
