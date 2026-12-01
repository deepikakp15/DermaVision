"""Inference utilities for the experimental folder-label skin classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PIGMENTATION_LABEL = "pigmentation"
FEATURE_CAM_SCORE_THRESHOLD = 0.95
FEATURE_CAM_ACTIVATION_THRESHOLD = 0.8
FEATURE_CAM_DIFFUSE_THRESHOLD = 0.2
FEATURE_CAM_MAX_ACTIVE_FRACTION = 0.04
FEATURE_CAM_CLASSES = ("pigmentation", "Redness", "pores", "wrinkles")
DEFAULT_CHECKPOINT = (
    Path(__file__).parent / "runs" / "pigmentation_training" / "best.pt"
)


def build_model(
    class_count: int, weights: models.MobileNet_V3_Small_Weights | None = None
) -> nn.Module:
    """Build the compact MobileNetV3-Small classifier."""
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, class_count)
    return model


def inference_transform() -> transforms.Compose:
    """Return the fixed evaluation/inference preprocessing pipeline."""
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_checkpoint(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    device: str = "cpu",
) -> tuple[nn.Module, list[str], dict[str, Any]]:
    """Load a saved classifier and its exact output class mapping."""
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Pigmentation classifier not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    labels = checkpoint.get("labels")
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(label, str) for label in labels)
    ):
        raise ValueError(f"Invalid class mapping in checkpoint: {checkpoint_path}")
    class_mapping = checkpoint.get("class_mapping")
    expected_class_to_id = {
        label: index for index, label in enumerate(labels)
    }
    if (
        not isinstance(class_mapping, dict)
        or class_mapping.get("classes") != labels
        or class_mapping.get("class_to_id") != expected_class_to_id
    ):
        raise ValueError(
            f"Checkpoint labels and output-index mapping disagree: {checkpoint_path}"
        )
    model = build_model(len(labels))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, labels, checkpoint


def predict_image(
    image_path: Path,
    model: nn.Module,
    labels: list[str],
    device: str = "cpu",
) -> list[dict[str, float | str]]:
    """Return folder-category scores, including a named pigmentation score."""
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    tensor = inference_transform()(image).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    order = np.argsort(probabilities)[::-1]
    return [
        {
            "class": labels[int(index)],
            "score": float(probabilities[index]),
        }
        for index in order
    ]


def predict_category(
    image: Image.Image,
    model: nn.Module,
    labels: list[str],
    device: str = "cpu",
) -> list[dict[str, float | str]]:
    """Return unrounded single-label softmax scores in checkpoint label order."""
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("Classifier labels must be a unique non-empty list.")
    oriented_image = ImageOps.exif_transpose(image).convert("RGB")
    tensor = inference_transform()(oriented_image).unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(tensor)
        if not isinstance(logits, torch.Tensor):
            raise ValueError("Classifier output must be a tensor of logits.")
        if logits.ndim != 2 or logits.shape != (1, len(labels)):
            raise ValueError("Classifier output does not match its checkpoint labels.")
        if not torch.isfinite(logits).all():
            raise ValueError("Classifier output contains non-finite logits.")
        probabilities = torch.softmax(
            logits[0].to(device="cpu", dtype=torch.float64),
            dim=0,
        ).numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("Classifier output contains non-finite probabilities.")
    order = np.argsort(probabilities)[::-1]
    return [
        {
            "category": labels[int(index)],
            "probability": float(probabilities[index]),
        }
        for index in order
    ]


def restore_attention_to_source(
    attention: np.ndarray,
    source_size: tuple[int, int],
) -> np.ndarray:
    """Invert Resize(256)+CenterCrop(224) back to source-image pixels."""
    source_width, source_height = source_size
    values = np.asarray(attention, dtype=np.float32)
    if (
        source_width < 1
        or source_height < 1
        or values.shape != (IMAGE_SIZE, IMAGE_SIZE)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Attention map or source dimensions are invalid.")

    if source_width <= source_height:
        resized_width = IMAGE_SIZE + 32
        resized_height = int((IMAGE_SIZE + 32) * source_height / source_width)
    else:
        resized_height = IMAGE_SIZE + 32
        resized_width = int((IMAGE_SIZE + 32) * source_width / source_height)
    crop_left = int(round((resized_width - IMAGE_SIZE) / 2.0))
    crop_top = int(round((resized_height - IMAGE_SIZE) / 2.0))
    resized = np.zeros((resized_height, resized_width), dtype=np.float32)
    resized[
        crop_top : crop_top + IMAGE_SIZE,
        crop_left : crop_left + IMAGE_SIZE,
    ] = np.clip(values, 0.0, 1.0)
    restored = cv2.resize(
        resized,
        (source_width, source_height),
        interpolation=cv2.INTER_LINEAR,
    )
    return np.clip(restored, 0.0, 1.0).astype(np.float32)


def class_attention_maps(
    model: nn.Module,
    labels: list[str],
    image: Image.Image,
    score_threshold: float = FEATURE_CAM_SCORE_THRESHOLD,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Return gated class-specific Grad-CAMs in classifier crop coordinates.

    A map is returned only for each requested class that meets the configured
    score and diffuse-activation gates. Grad-CAM is approximate attention, not
    a segmentation mask or proof of a finding.
    """
    if not 0.0 <= score_threshold <= 1.0:
        raise ValueError("The attention score threshold must be in [0, 1].")
    tensor = inference_transform()(ImageOps.exif_transpose(image).convert("RGB"))
    target_features: dict[str, dict[str, Any]] = {
        feature: {
            "available": False,
            "status": "unsupported_class",
            "reason": "The loaded checkpoint does not contain this output class.",
            "score": None,
        }
        for feature in FEATURE_CAM_CLASSES if feature not in labels
    }
    target_features.update({
        feature: {
            "available": False,
            "status": "insufficient_evidence",
            "reason": "The target class score is below the validated display threshold.",
            "score": None,
        }
        for feature in FEATURE_CAM_CLASSES if feature in labels
    })
    activation: dict[str, torch.Tensor] = {}
    layer = getattr(model, "features", None)
    if layer is None or len(layer) == 0:
        raise ValueError("The classifier does not expose a convolutional feature layer.")
    handle = layer[-1].register_forward_hook(
        lambda _module, _inputs, output: activation.__setitem__("value", output)
    )
    try:
        model.eval()
        logits = model(tensor.unsqueeze(0))
        probabilities = torch.softmax(logits, dim=1)[0]
        features = activation.get("value")
        if features is None:
            raise RuntimeError("The classifier did not produce Grad-CAM features.")
        maps: dict[str, np.ndarray] = {}
        for feature in FEATURE_CAM_CLASSES:
            if feature not in labels:
                continue
            class_index = labels.index(feature)
            score_value = float(probabilities[class_index].detach().cpu())
            target_features[feature]["score"] = score_value
            if score_value < score_threshold:
                continue
            try:
                gradient = torch.autograd.grad(
                    logits[0, class_index], features,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                if gradient is None:
                    raise ValueError("The target class has no gradient at the Grad-CAM layer.")
                weights = gradient.mean(dim=(2, 3), keepdim=True)
                raw_heat = torch.relu((weights * features).sum(dim=1, keepdim=True))
                raw_heat = torch.nn.functional.interpolate(
                    raw_heat, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                    align_corners=False,
                )[0, 0].detach().float().cpu().numpy()
                maximum = float(raw_heat.max())
                if not np.isfinite(raw_heat).all() or maximum <= 1e-8:
                    target_features[feature].update(
                        status="insufficient_attention",
                        reason="The target class produced no positive Grad-CAM activation.",
                    )
                    continue
                normalized = np.clip(raw_heat / maximum, 0.0, 1.0)
                active_fraction = float(np.mean(normalized >= FEATURE_CAM_DIFFUSE_THRESHOLD))
                if active_fraction > FEATURE_CAM_MAX_ACTIVE_FRACTION:
                    target_features[feature].update(
                        status="diffuse_attention",
                        reason="Grad-CAM activation is diffuse across the crop and was withheld.",
                    )
                    continue
                heat = np.where(
                    normalized >= FEATURE_CAM_ACTIVATION_THRESHOLD,
                    (normalized - FEATURE_CAM_ACTIVATION_THRESHOLD)
                    / (1.0 - FEATURE_CAM_ACTIVATION_THRESHOLD),
                    0.0,
                ).astype(np.float32)
                maps[feature] = heat
                target_features[feature].update(
                    available=True, status="approximate_attention", reason=None,
                )
            except Exception as exc:
                target_features[feature].update(
                    status="attention_unavailable",
                    reason=f"Grad-CAM failed for this class: {exc}",
                )
        return maps, target_features
    finally:
        handle.remove()
