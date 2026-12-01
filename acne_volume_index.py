"""Experimental weighted index calculation and acne-box validation."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

AVI_METHOD_ID = "experimental_weighted_skin_index_v1"
DUPLICATE_IOU_THRESHOLD = 0.7
AVI_WEIGHTS = {
    "redness": 0.35,
    "lesion_density": 0.20,
    "surface_roughness": 0.20,
    "hydration": 0.15,
    "pigmentation": 0.10,
}
AVI_FORMULA = (
    "0.35R + 0.20L + 0.20S + 0.15(100 - H) + 0.10P"
)
AVI_INPUT_LABELS = {
    "redness": "redness",
    "lesion_density": "lesion density",
    "surface_roughness": "surface roughness",
    "hydration": "hydration",
    "pigmentation": "pigmentation",
}


def _finite_float(value: object) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        normalized = float(value)
    except OverflowError:
        return None
    return normalized if isfinite(normalized) else None


def _box_coordinates(
    box: object,
) -> tuple[float, float, float, float] | None:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    values = tuple(_finite_float(value) for value in box)
    if any(value is None for value in values):
        return None
    x1, y1, x2, y2 = values
    if x1 is None or y1 is None or x2 is None or y2 is None:
        return None
    return x1, y1, x2, y2


def _box_iou(first: list[float], second: list[float]) -> float:
    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )
    intersection = intersection_width * intersection_height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _avi_result(
    *,
    status: str,
    score: float | None,
    inputs: Mapping[str, float | None],
    missing_inputs: list[str],
    reason: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": status,
        "score": score,
        "unit": "experimental_index_0_to_100",
        "method": {
            "id": AVI_METHOD_ID,
            "name": "Proposed experimental weighted skin index",
            "formula": AVI_FORMULA,
            "type": "experimental_project_metric",
            "clinical_validation": "not clinically validated",
        },
        "inputs": dict(inputs),
        "missing_inputs": missing_inputs,
        "limitations": [
            "This proposed experimental index is not a physical acne volume measurement or a diagnosis.",
            "Every input must be a reliable measurement on a 0-100 scale; model confidence and detector box counts are not substitutes.",
            "The index is unavailable when any required input is missing or invalid.",
        ],
    }
    if reason is not None:
        result["reason"] = reason
    return result


def calculate_acne_volume_index(
    inputs: object = None,
) -> dict[str, Any]:
    """Calculate the proposed weighted index only from five valid 0-100 inputs."""
    if inputs is not None and not isinstance(inputs, Mapping):
        return _avi_result(
            status="invalid_input",
            score=None,
            inputs={name: None for name in AVI_WEIGHTS},
            missing_inputs=list(AVI_WEIGHTS),
            reason="AVI inputs must be provided as a mapping of named measurements.",
        )
    supplied: Mapping[str, object] = (
        inputs if isinstance(inputs, Mapping) else {}
    )
    unknown_inputs = set(supplied) - set(AVI_WEIGHTS)
    normalized_inputs: dict[str, float | None] = {
        name: None for name in AVI_WEIGHTS
    }
    invalid_inputs: list[str] = []
    missing_inputs: list[str] = []

    for name in AVI_WEIGHTS:
        value = supplied.get(name)
        if value is None:
            missing_inputs.append(name)
        else:
            normalized = _finite_float(value)
            if normalized is None or not 0.0 <= normalized <= 100.0:
                invalid_inputs.append(name)
            else:
                normalized_inputs[name] = normalized

    if unknown_inputs or invalid_inputs:
        invalid_names = sorted(unknown_inputs) + sorted(invalid_inputs)
        return _avi_result(
            status="invalid_input",
            score=None,
            inputs=normalized_inputs,
            missing_inputs=missing_inputs,
            reason=(
                "AVI inputs must use the five named 0-100 measurements; "
                "invalid inputs: " + ", ".join(invalid_names)
            ),
        )

    if missing_inputs:
        missing_labels = [AVI_INPUT_LABELS[name] for name in missing_inputs]
        return _avi_result(
            status="unavailable",
            score=None,
            inputs=normalized_inputs,
            missing_inputs=missing_inputs,
            reason=(
                "Reliable 0-100 measurements are unavailable for: "
                + ", ".join(missing_labels)
            ),
        )

    redness = normalized_inputs["redness"]
    lesion_density = normalized_inputs["lesion_density"]
    surface_roughness = normalized_inputs["surface_roughness"]
    hydration = normalized_inputs["hydration"]
    pigmentation = normalized_inputs["pigmentation"]
    assert redness is not None
    assert lesion_density is not None
    assert surface_roughness is not None
    assert hydration is not None
    assert pigmentation is not None
    score = (
        AVI_WEIGHTS["redness"] * redness
        + AVI_WEIGHTS["lesion_density"] * lesion_density
        + AVI_WEIGHTS["surface_roughness"] * surface_roughness
        + AVI_WEIGHTS["hydration"] * (100.0 - hydration)
        + AVI_WEIGHTS["pigmentation"] * pigmentation
    )
    if not isfinite(score) or not 0.0 <= score <= 100.0:
        return _avi_result(
            status="invalid_input",
            score=None,
            inputs=normalized_inputs,
            missing_inputs=[],
            reason="The AVI calculation did not produce a finite 0-100 value.",
        )
    return _avi_result(
        status="calculated",
        score=round(score, 2),
        inputs=normalized_inputs,
        missing_inputs=[],
    )


def validate_acne_detections(
    detections: object,
    image_size: object,
    confidence_threshold: object,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate, normalize, and suppress duplicate boxes independently of AVI."""
    if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
        size = None
    elif (
        type(image_size[0]) is not int
        or type(image_size[1]) is not int
        or image_size[0] < 1
        or image_size[1] < 1
    ):
        size = None
    else:
        size = (image_size[0], image_size[1])

    threshold_value = _finite_float(confidence_threshold)
    if (
        not isinstance(detections, list)
        or size is None
        or threshold_value is None
        or not 0.0 <= threshold_value <= 1.0
    ):
        return [], {
            "status": "invalid_output",
            "reason": "Detector output, image dimensions, or confidence threshold is invalid.",
        }

    width, height = size
    candidates: list[tuple[int, dict[str, Any]]] = []
    valid_count = 0
    below_threshold_count = 0
    invalid_count = 0

    for index, detection in enumerate(detections):
        if not isinstance(detection, dict):
            invalid_count += 1
            continue
        class_id = detection.get("class_id")
        class_name = detection.get("class_name")
        confidence = detection.get("confidence")
        box = detection.get("bbox_xyxy")
        confidence_value = _finite_float(confidence)
        coordinates = _box_coordinates(box)
        if (
            type(class_id) is not int
            or class_id != 0
            or (class_name is not None and class_name != "acne_lesion")
            or confidence_value is None
            or not 0.0 <= confidence_value <= 1.0
            or coordinates is None
        ):
            invalid_count += 1
            continue

        x1, y1, x2, y2 = coordinates
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
            invalid_count += 1
            continue
        valid_count += 1
        if confidence_value < threshold_value:
            below_threshold_count += 1
            continue

        normalized_box = [x1 / width, y1 / height, x2 / width, y2 / height]
        candidate = dict(detection)
        candidate["confidence"] = confidence_value
        candidate["bbox_xyxy"] = [x1, y1, x2, y2]
        candidate["bbox_xyxy_normalized"] = normalized_box
        candidate["center_xy_normalized"] = [
            (normalized_box[0] + normalized_box[2]) / 2,
            (normalized_box[1] + normalized_box[3]) / 2,
        ]
        candidates.append((index, candidate))

    ranked = sorted(candidates, key=lambda item: (-item[1]["confidence"], item[0]))
    retained: list[tuple[int, dict[str, Any]]] = []
    suppressed_indices: set[int] = set()
    for candidate_index, candidate in ranked:
        if any(
            _box_iou(candidate["bbox_xyxy"], accepted["bbox_xyxy"])
            > DUPLICATE_IOU_THRESHOLD
            for _, accepted in retained
        ):
            suppressed_indices.add(candidate_index)
        else:
            retained.append((candidate_index, candidate))

    unique_detections = [
        detection
        for index, detection in sorted(candidates, key=lambda item: item[0])
        if index not in suppressed_indices
    ]
    for index, detection in enumerate(unique_detections, start=1):
        detection["id"] = f"acne_lesion-{index:04d}"

    invalid_output = bool(detections) and not valid_count
    return unique_detections, {
        "status": "invalid_output" if invalid_output else "valid",
        "input_count": len(detections),
        "valid_count": valid_count,
        "below_threshold_count": below_threshold_count,
        "invalid_count": invalid_count,
        "duplicate_count": len(suppressed_indices),
        "unique_count": len(unique_detections),
        "reason": (
            "The detector returned no valid acne boxes."
            if invalid_output
            else None
        ),
    }
