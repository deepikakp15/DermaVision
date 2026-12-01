"""Optional YOLO acne detector backed only by a compatible trained checkpoint."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

logger = logging.getLogger("dermavision.acne")

PLANNED_CLASS_ID = 0
PLANNED_CLASS_NAME = "acne_lesion"
DEFAULT_CONFIDENCE = 0.15
DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parent
    / "runs"
    / "acne"
    / "acne04-640-fullframe-nomosaic-cleanval"
    / "weights"
    / "best.pt"
)


class AcneDetector:
    def __init__(self, checkpoint_path: str | None = None) -> None:
        configured_path = (
            os.environ.get(
                "ACNE_MODEL_PATH",
                str(DEFAULT_CHECKPOINT_PATH)
                if DEFAULT_CHECKPOINT_PATH.is_file()
                else "",
            )
            if checkpoint_path is None
            else checkpoint_path
        )
        self.checkpoint_path = configured_path.strip()
        self.model: Any | None = None
        self._status = "unavailable"
        self._reason = "ACNE_MODEL_PATH is not set; acne detection is not configured."

    def initialize(self, yolo_factory: Callable[[str], Any] | None = None) -> None:
        """Load and verify a single-class checkpoint; never use generic weights implicitly."""
        self.model = None
        if not self.checkpoint_path:
            self._status = "unavailable"
            self._reason = "ACNE_MODEL_PATH is not set; acne detection is not configured."
            return

        checkpoint = Path(self.checkpoint_path).expanduser()
        if not checkpoint.is_file():
            self._status = "unavailable"
            self._reason = "The configured acne checkpoint does not exist."
            return

        try:
            if yolo_factory is None:
                from ultralytics import YOLO

                yolo_factory = YOLO
            model = yolo_factory(str(checkpoint))
            names = model.names
            if isinstance(names, list):
                names = dict(enumerate(names))
            normalized_names = {int(key): str(value) for key, value in names.items()}
            if normalized_names != {PLANNED_CLASS_ID: PLANNED_CLASS_NAME}:
                self._status = "incompatible"
                self._reason = (
                    "The checkpoint class mapping must be exactly "
                    "0=acne_lesion; generic or multi-class weights are not enabled."
                )
                return
            self.model = model
            self._status = "ready"
            self._reason = ""
        except ImportError:
            self._status = "unavailable"
            self._reason = (
                "The optional Ultralytics package is not installed. "
                "Install requirements-acne.txt to enable a configured detector."
            )
        except Exception as exc:
            self._status = "load_error"
            self._reason = "The configured acne checkpoint could not be loaded."
            logger.exception("Could not load configured acne detector checkpoint: %s", exc)

    def capability(self) -> dict[str, Any]:
        return {
            "available": self.model is not None,
            "status": self._status,
            "reason": self._reason,
            "configured": bool(self.checkpoint_path),
            "class_mapping": {str(PLANNED_CLASS_ID): PLANNED_CLASS_NAME},
            "class_mapping_is_planned": True,
            "task": "single-class acne-lesion bounding-box detection",
            "default_confidence": DEFAULT_CONFIDENCE,
            "checkpoint": "configured" if self.checkpoint_path else None,
        }

    def predict(
        self, image: Image.Image, confidence: float = DEFAULT_CONFIDENCE
    ) -> list[dict[str, Any]]:
        if self.model is None:
            raise RuntimeError(self._reason)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1.")

        try:
            import torch
        except ImportError:
            device = "cpu"
        else:
            mps_backend = getattr(torch.backends, "mps", None)
            device = (
                "mps"
                if mps_backend is not None and mps_backend.is_available()
                else "cpu"
            )

        result_list = self.model.predict(
            source=image.convert("RGB"),
            conf=confidence,
            device=device,
            verbose=False,
        )
        image_width, image_height = image.size
        detections: list[dict[str, Any]] = []
        for result in result_list:
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            class_ids = boxes.cls.detach().cpu().numpy().astype(np.int64)
            for box, score, class_id in zip(
                xyxy, confidences, class_ids, strict=True
            ):
                if int(class_id) != PLANNED_CLASS_ID:
                    continue
                x1, y1, x2, y2 = (
                    float(np.clip(box[0], 0, image_width)),
                    float(np.clip(box[1], 0, image_height)),
                    float(np.clip(box[2], 0, image_width)),
                    float(np.clip(box[3], 0, image_height)),
                )
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append(
                    {
                        "class_id": PLANNED_CLASS_ID,
                        "class_name": PLANNED_CLASS_NAME,
                        "confidence": float(score),
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "bbox_xyxy_normalized": [
                            x1 / image_width,
                            y1 / image_height,
                            x2 / image_width,
                            y2 / image_height,
                        ],
                        "center_xy_normalized": [
                            (x1 + x2) / (2 * image_width),
                            (y1 + y2) / (2 * image_height),
                        ],
                    }
                )
        detections.sort(
            key=lambda item: (
                item["bbox_xyxy_normalized"][1],
                item["bbox_xyxy_normalized"][0],
                -item["confidence"],
            )
        )
        for index, detection in enumerate(detections, start=1):
            detection["id"] = f"acne_lesion-{index:04d}"
        return detections
