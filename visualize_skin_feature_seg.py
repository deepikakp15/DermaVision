#!/usr/bin/env python3
"""Save validation image, ground-truth mask, and predicted-mask comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "isic2016-skin-lesion-seg"
CHECKPOINT = (
    ROOT
    / "runs"
    / "skin_features"
    / "isic2016-skin-lesion-yolo11n-seg"
    / "weights"
    / "best.pt"
)
OUTPUT_DIR = (
    ROOT
    / "runs"
    / "skin_features"
    / "isic2016-skin-lesion-yolo11n-seg"
    / "validation-comparisons"
)
MAX_DISPLAY_SIDE = 768


def side_by_side(
    image: np.ndarray, ground_truth: np.ndarray, prediction: np.ndarray
) -> np.ndarray:
    height, width = image.shape[:2]
    if ground_truth.shape != (height, width):
        raise ValueError("Ground-truth mask dimensions do not match source image")
    if prediction.shape != (height, width):
        raise ValueError("Predicted mask dimensions do not match source image")

    gt_binary = np.where(ground_truth > 0, 255, 0).astype(np.uint8)
    pred_binary = np.where(prediction > 0, 255, 0).astype(np.uint8)
    scale = min(1.0, MAX_DISPLAY_SIDE / max(height, width))
    if scale < 1.0:
        display_size = (round(width * scale), round(height * scale))
        image = cv2.resize(image, display_size, interpolation=cv2.INTER_AREA)
        gt_binary = cv2.resize(
            gt_binary, display_size, interpolation=cv2.INTER_NEAREST
        )
        pred_binary = cv2.resize(
            pred_binary, display_size, interpolation=cv2.INTER_NEAREST
        )
    gt_panel = cv2.cvtColor(gt_binary, cv2.COLOR_GRAY2BGR)
    pred_panel = cv2.cvtColor(pred_binary, cv2.COLOR_GRAY2BGR)

    overlay = image.copy()
    overlay[pred_binary > 0] = (
        0.55 * overlay[pred_binary > 0] + 0.45 * np.array([0, 255, 0])
    ).astype(np.uint8)
    overlay[gt_binary > 0] = (
        0.55 * overlay[gt_binary > 0] + 0.45 * np.array([255, 0, 0])
    ).astype(np.uint8)

    panels = [
        ("Original", image),
        ("Ground truth mask", gt_panel),
        ("Predicted mask", pred_panel),
        ("Overlay", overlay),
    ]
    labeled = []
    for title, panel in panels:
        panel = panel.copy()
        cv2.putText(
            panel,
            title,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            panel,
            title,
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        labeled.append(panel)
    return cv2.hconcat(labeled)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("--count must be at least 1")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {CHECKPOINT}")

    image_dir = DATA_ROOT / "images" / "val"
    mask_dir = ROOT / "data" / "isic2016-segmentation-source" / "extracted" / "masks" / "files"
    images = sorted(image_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No validation images found in {image_dir}")
    count = min(args.count, len(images))
    indices = np.linspace(0, len(images) - 1, count, dtype=int)
    selected = [images[index] for index in indices]
    model = YOLO(str(CHECKPOINT))
    results = model.predict(
        source=[str(path) for path in selected],
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        retina_masks=True,
        verbose=False,
    )
    if len(results) != len(selected):
        raise RuntimeError(
            f"Expected {len(selected)} predictions, got {len(results)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for image_path, result in zip(selected, results, strict=True):
        original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if original is None:
            raise RuntimeError(f"Could not read validation image: {image_path}")
        ground_truth_path = mask_dir / (
            f"{image_path.stem}_Segmentation.png"
        )
        ground_truth = cv2.imread(
            str(ground_truth_path), cv2.IMREAD_GRAYSCALE
        )
        if ground_truth is None:
            raise FileNotFoundError(
                f"Ground-truth mask not found: {ground_truth_path}"
            )
        prediction = np.zeros(original.shape[:2], dtype=np.uint8)
        if result.masks is not None:
            mask_data = result.masks.data.detach().cpu().numpy()
            if mask_data.shape[1:] != original.shape[:2]:
                raise ValueError(
                    f"Prediction mask has dimensions {mask_data.shape[2:]} "
                    f"for {image_path.name}, expected {original.shape[:2]}"
                )
            prediction = np.any(mask_data > 0.5, axis=0).astype(np.uint8) * 255

        comparison = side_by_side(original, ground_truth, prediction)
        output_path = OUTPUT_DIR / f"{image_path.stem}_comparison.png"
        if not cv2.imwrite(str(output_path), comparison):
            raise RuntimeError(f"Could not save comparison image: {output_path}")
        print(
            f"{output_path} | "
            f"ground_truth_pixels={int(np.count_nonzero(ground_truth))} | "
            f"predicted_pixels={int(np.count_nonzero(prediction))}",
            flush=True,
        )


if __name__ == "__main__":
    main()
