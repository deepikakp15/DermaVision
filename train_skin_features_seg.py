#!/usr/bin/env python3
"""Train and evaluate a standalone ISIC skin-lesion YOLO11-seg model."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data" / "isic2016-skin-lesion-seg" / "skin_lesion.yaml"
DATA_ROOT = DATA_YAML.parent
RUN_DIR = ROOT / "runs" / "skin_features" / "isic2016-skin-lesion-yolo11n-seg"
MODEL_DESTINATION = ROOT / "models" / "skin_features_seg.pt"
EPOCHS = 30
PATIENCE = 7
IMAGE_SIZE = 512
BATCH_SIZE = 2
SEED = 42


def metric_summary(metrics: Any) -> dict[str, float | None]:
    box = metrics.box
    segment = metrics.seg
    return {
        "box_precision": float(box.mp),
        "box_recall": float(box.mr),
        "box_map50": float(box.map50),
        "box_map50_95": float(box.map),
        "mask_map50": float(segment.map50),
        "mask_map50_95": float(segment.map),
    }


def main() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Prepared dataset YAML not found: {DATA_YAML}")
    if MODEL_DESTINATION.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing model: {MODEL_DESTINATION}"
        )
    if RUN_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {RUN_DIR}")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable; refusing device fallback")

    RUN_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Starting YOLO11n-seg training on MPS: {RUN_DIR}", flush=True)
    started = time.monotonic()
    model = YOLO("yolo11n-seg.pt")
    model.train(
        data=str(DATA_YAML),
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=0,
        device="mps",
        epochs=EPOCHS,
        patience=PATIENCE,
        seed=SEED,
        deterministic=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=2.0,
        mosaic=0.0,
        mixup=0.0,
        degrees=5.0,
        translate=0.05,
        scale=0.15,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.01,
        hsv_s=0.25,
        hsv_v=0.15,
        cache=False,
        amp=False,
        plots=True,
        save=True,
        save_period=5,
        project=str(RUN_DIR.parent),
        name=RUN_DIR.name,
        exist_ok=False,
        verbose=True,
    )
    elapsed = time.monotonic() - started

    best_checkpoint = RUN_DIR / "weights" / "best.pt"
    if not best_checkpoint.is_file():
        raise FileNotFoundError(
            f"Training completed without best checkpoint: {best_checkpoint}"
        )
    MODEL_DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_checkpoint, MODEL_DESTINATION)

    best_model = YOLO(str(best_checkpoint))
    validation = best_model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=0,
        device="mps",
        plots=True,
        project=str(RUN_DIR),
        name="final-val",
        exist_ok=False,
    )
    test = best_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=0,
        device="mps",
        plots=True,
        project=str(RUN_DIR),
        name="held-out-test",
        exist_ok=False,
    )

    test_images = sorted((DATA_ROOT / "images" / "test").glob("*.jpg"))
    if not test_images:
        raise FileNotFoundError("No held-out test images found for sample predictions")
    best_model.predict(
        source=[str(path) for path in test_images[:8]],
        imgsz=IMAGE_SIZE,
        conf=0.25,
        device="mps",
        save=True,
        save_txt=True,
        project=str(RUN_DIR),
        name="sample-predictions",
        exist_ok=False,
    )
    report = {
        "source_class": "skin_lesion",
        "training_epochs_requested": EPOCHS,
        "training_epochs_completed": len(
            (RUN_DIR / "results.csv").read_text(encoding="utf-8").splitlines()
        )
        - 1,
        "training_seconds": elapsed,
        "training_configuration": {
            "model": "yolo11n-seg.pt",
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "device": "mps",
            "workers": 0,
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "seed": SEED,
            "patience": PATIENCE,
        },
        "validation_metrics": metric_summary(validation),
        "held_out_test_metrics": metric_summary(test),
        "best_checkpoint": str(best_checkpoint),
        "model_copy": str(MODEL_DESTINATION),
        "important_limit": (
            "Trained on dermoscopic generic lesion boundaries. Not validated "
            "for face portraits, pigmentation, redness, acne subtypes, or pores."
        ),
    }
    (RUN_DIR / "evaluation_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
