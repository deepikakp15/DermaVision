from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
from math import fsum, isfinite
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "skin_five_classifier.pt"
EXPECTED_CATEGORIES = (
    "inflammatory_acne",
    "pigmentation",
    "pores",
    "redness",
    "wrinkles",
)

_model: Any | None = None


def _normalized_names(names: Mapping[int, str] | list[str]) -> dict[int, str]:
    if isinstance(names, list):
        normalized = dict(enumerate(names))
    else:
        normalized = {int(index): str(name) for index, name in names.items()}
    if (
        set(normalized) != set(range(len(EXPECTED_CATEGORIES)))
        or set(normalized.values()) != set(EXPECTED_CATEGORIES)
    ):
        raise ValueError(
            "The skin classifier must contain exactly the five configured "
            "category labels."
        )
    return normalized


def validate_model(model: Any) -> dict[int, str]:
    if getattr(model, "task", None) != "classify":
        raise ValueError("The skin category checkpoint must be a YOLO classifier.")
    return _normalized_names(model.names)


def get_model() -> Any:
    global _model

    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        from ultralytics import YOLO

        _model = YOLO(str(MODEL_PATH))
    validate_model(_model)

    return _model


def predict_skin_categories(
    image_input: bytes | Image.Image,
    model: Any | None = None,
) -> dict[str, Any]:
    if isinstance(image_input, bytes):
        try:
            with Image.open(BytesIO(image_input)) as source:
                source.load()
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError("Please provide a valid image.") from exc
    elif isinstance(image_input, Image.Image):
        image = ImageOps.exif_transpose(image_input).convert("RGB")
    else:
        raise TypeError("Expected image bytes or a PIL image.")

    classifier = model if model is not None else get_model()
    class_names = validate_model(classifier)
    import torch

    mps_backend = getattr(torch.backends, "mps", None)
    device = (
        "mps"
        if mps_backend is not None and mps_backend.is_available()
        else "cpu"
    )
    result_list = classifier.predict(
        source=image,
        imgsz=224,
        device=device,
        verbose=False,
    )
    if not result_list or result_list[0].probs is None:
        raise RuntimeError("The skin classifier returned no class probabilities.")
    result = result_list[0]
    probabilities = result.probs.data
    if hasattr(probabilities, "detach"):
        probabilities = probabilities.detach().cpu().numpy()
    if getattr(probabilities, "ndim", 1) != 1 or len(probabilities) != len(class_names):
        raise RuntimeError("The skin classifier returned an invalid class-score vector.")

    try:
        values = [float(value) for value in probabilities]
    except (TypeError, ValueError, OverflowError) as exc:
        raise RuntimeError("The skin classifier returned invalid class scores.") from exc
    if (
        not all(isfinite(value) and 0.0 <= value <= 1.0 for value in values)
        or abs(fsum(values) - 1.0) > 1e-3
    ):
        raise RuntimeError(
            "The skin classifier scores must be finite class probabilities "
            "that sum to one."
        )
    scores = {
        class_names[index]: values[index]
        for index in range(len(class_names))
    }

    predicted_class = max(scores, key=scores.get)

    return {
        "predicted_category": predicted_class,
        "confidence": scores[predicted_class],
        "class_scores": scores,
        "model_type": "image_classification",
        "task": "single_label_image_classification",
        "score_semantics": (
            "uncalibrated_mutually_exclusive_class_probabilities; "
            "not independent feature-presence or severity scores"
        ),
        "scores_calibrated": False,
    }
