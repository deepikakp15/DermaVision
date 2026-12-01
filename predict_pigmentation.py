#!/usr/bin/env python3
"""Print image-level folder-category scores from a saved pipeline checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pigmentation_inference import load_checkpoint, predict_image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/pigmentation_training/best.pt"),
    )
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS requested but unavailable.")
    device = (
        "mps"
        if args.device == "mps"
        or (args.device == "auto" and torch.backends.mps.is_available())
        else "cpu"
    )
    model, labels, checkpoint = load_checkpoint(args.checkpoint, device)
    scores = predict_image(args.image, model, labels, device)
    print(
        json.dumps(
            {
                "image": args.image.expanduser().resolve().as_posix(),
                "device": device,
                "best_epoch": checkpoint.get("best_epoch"),
                "task": "image-level folder-category ranking; scores are not medical probabilities",
                "pigmentation_score": next(
                    (row["score"] for row in scores if row["class"] == "pigmentation"),
                    None,
                ),
                "scores": scores,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
