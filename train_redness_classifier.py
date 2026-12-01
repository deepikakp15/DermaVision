"""Train a binary redness image classifier from verified positive/negative folders.

Negative images must be supplied in a separate, manually verified folder.
The existing category folders do not establish absence of redness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError
from torch import nn
from torch.utils.data import DataLoader, Dataset

from skin_classifier import IMAGE_SIZE, MODEL_PATH, SkinCategoryNet, image_tensor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
LABELS = ["non_redness", "redness"]
SEED = 20261018
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
DEFAULT_POSITIVE_DIR = Path(__file__).with_name("dataset copy") / "Redness"
CATEGORY_ROOT = Path(__file__).with_name("dataset copy")


def _normalized_source_group(path: Path) -> str:
    stem = path.stem.lower().split(".rf.")[0].replace(" - copy", "")
    return re.sub(r"_0_\d+(?=_|$)", "", stem)


def _perceptual_hash(image: Image.Image) -> int:
    grayscale = ImageOps.grayscale(image).resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(grayscale, dtype=np.float32)
    transformed = cv2.dct(pixels)
    low_frequency = transformed[:8, :8].flatten()[1:]
    threshold = float(np.median(low_frequency))
    value = 0
    for bit in low_frequency > threshold:
        value = (value << 1) | int(bit)
    return value


def _validate_negative_directory(
    negative_dir: Path,
    category_root: Path,
    labeled_categories: set[str],
) -> None:
    resolved_root = category_root.resolve()
    resolved_dir = negative_dir.resolve()
    try:
        relative = resolved_dir.relative_to(resolved_root)
    except ValueError:
        return
    if relative.parts and relative.parts[0] in labeled_categories:
        raise ValueError(
            f"Refusing to use a folder-label category as confirmed negatives: "
            f"{negative_dir}. Copy individually reviewed negatives into a "
            "separate confirmed_non_redness directory."
        )


def gather_records(
    positive_dir: Path,
    negative_dirs: list[Path],
) -> list[dict[str, Any]]:
    """Read valid binary examples and reject exact duplicate label conflicts."""
    labeled_categories = {
        path.name for path in CATEGORY_ROOT.iterdir() if path.is_dir()
    }
    for directory in negative_dirs:
        _validate_negative_directory(directory, CATEGORY_ROOT, labeled_categories)
    sources = [(positive_dir, 1), *((directory, 0) for directory in negative_dirs)]
    records: list[dict[str, Any]] = []
    digest_labels: dict[str, int] = {}
    seen_examples: set[tuple[str, int]] = set()
    for directory, label in sources:
        if not directory.is_dir():
            raise ValueError(f"Image directory does not exist: {directory}")
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.load()
                    perceptual_hash = _perceptual_hash(
                        ImageOps.exif_transpose(image).convert("RGB")
                    )
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except (OSError, UnidentifiedImageError) as exc:
                raise ValueError(f"Unreadable image {path}: {exc}") from exc

            previous_label = digest_labels.get(digest)
            if previous_label is not None and previous_label != label:
                raise ValueError(
                    f"Identical image has conflicting binary labels: {path}"
                )
            digest_labels[digest] = label
            example_key = (digest, label)
            if example_key in seen_examples:
                continue
            seen_examples.add(example_key)
            records.append(
                {
                    "path": str(path.resolve()),
                    "label": label,
                    "sha256": digest,
                    "phash": perceptual_hash,
                    "source_group": _normalized_source_group(path),
                }
            )
    if not any(record["label"] == 1 for record in records):
        raise ValueError(f"No readable positive images found in {positive_dir}")
    if not any(record["label"] == 0 for record in records):
        raise ValueError(
            "No verified negative examples were found. Supply manually reviewed "
            "non-redness images with --negative-dir; the other category folders "
            "are not confirmed redness-negative examples."
        )
    return records


def group_duplicate_records(
    records: list[dict[str, Any]], max_hamming_distance: int = 4
) -> list[list[dict[str, Any]]]:
    """Group exact, filename-variant, and perceptual near-duplicates."""
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    by_digest: dict[str, int] = {}
    by_source_group: dict[tuple[int, str], int] = {}
    for index, record in enumerate(records):
        digest = record["sha256"]
        if digest in by_digest:
            union(index, by_digest[digest])
        else:
            by_digest[digest] = index
        source_key = (record["label"], record["source_group"])
        if source_key in by_source_group:
            union(index, by_source_group[source_key])
        else:
            by_source_group[source_key] = index

    for first in range(len(records)):
        for second in range(first + 1, len(records)):
            if (
                records[first]["phash"] ^ records[second]["phash"]
            ).bit_count() <= max_hamming_distance:
                union(first, second)

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[find(index)].append(record)
    result = list(grouped.values())
    for group in result:
        if len({record["label"] for record in group}) > 1:
            paths = ", ".join(record["path"] for record in group[:4])
            raise ValueError(
                "Duplicate/near-duplicate images have conflicting binary labels; "
                f"review before training: {paths}"
            )
    return result


def grouped_split(
    groups: list[list[dict[str, Any]]], seed: int = SEED
) -> dict[str, list[dict[str, Any]]]:
    """Split whole duplicate groups, approximately stratified by binary label."""
    by_label: dict[int, list[list[dict[str, Any]]]] = defaultdict(list)
    for group in groups:
        by_label[int(group[0]["label"])].append(group)

    splits = {name: [] for name in SPLIT_RATIOS}
    rng = random.Random(seed)
    for label, label_groups in sorted(by_label.items()):
        if len(label_groups) < len(SPLIT_RATIOS):
            raise ValueError(
                f"Class {label} needs at least three independent duplicate groups "
                "for train/validation/test."
            )
        rng.shuffle(label_groups)
        label_groups.sort(key=len, reverse=True)
        class_total = sum(len(group) for group in label_groups)
        targets = {
            name: class_total * ratio for name, ratio in SPLIT_RATIOS.items()
        }
        assigned = {name: 0 for name in SPLIT_RATIOS}
        for group in label_groups:
            destination = min(
                SPLIT_RATIOS,
                key=lambda name: assigned[name] / max(targets[name], 1),
            )
            splits[destination].extend(group)
            assigned[destination] += len(group)

    for split in splits.values():
        rng.shuffle(split)
    return splits


class RednessDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self, records: list[dict[str, Any]], augment: bool = False
    ) -> None:
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        with Image.open(record["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            if random.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(
                    random.uniform(0.9, 1.1)
                )
            if random.random() < 0.5:
                image = ImageEnhance.Color(image).enhance(
                    random.uniform(0.9, 1.1)
                )
        return image_tensor(image), torch.tensor(record["label"], dtype=torch.long)


def evaluate(
    model: nn.Module, loader: DataLoader[tuple[torch.Tensor, torch.Tensor]], device: str
) -> dict[str, Any]:
    confusion = np.zeros((2, 2), dtype=np.int64)
    loss_sum = 0.0
    total = 0
    criterion = nn.CrossEntropyLoss()
    model.eval()
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss_sum += float(criterion(logits, targets)) * len(targets)
            predictions = logits.argmax(dim=1)
            for actual, predicted in zip(
                targets.cpu().tolist(), predictions.cpu().tolist()
            ):
                confusion[actual, predicted] += 1
            total += len(targets)

    false_positive = int(confusion[0, 1])
    false_negative = int(confusion[1, 0])
    true_positive = int(confusion[1, 1])
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "samples": total,
        "loss": loss_sum / max(total, 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_orientation": "rows=actual, columns=predicted",
        "positive_class": "redness",
    }


def _load_transfer_model(path: Path) -> SkinCategoryNet:
    if not path.is_file():
        raise ValueError(f"Transfer-learning checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    source_labels = checkpoint.get("labels")
    if not isinstance(source_labels, list) or "Redness" not in source_labels:
        raise ValueError(
            f"Checkpoint must include the Redness class label: {path}"
        )
    source_model = SkinCategoryNet(len(source_labels))
    source_model.load_state_dict(checkpoint["state_dict"])
    model = SkinCategoryNet(num_classes=2)
    model.features.load_state_dict(source_model.features.state_dict())
    return model


def _resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is unavailable in this PyTorch.")
        return "mps"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(
    positive_dir: Path,
    negative_dirs: list[Path],
    output_path: Path,
    report_path: Path | None = None,
    transfer_checkpoint: Path = MODEL_PATH,
    epochs: int = 30,
    patience: int = 6,
    batch_size: int = 16,
    seed: int = SEED,
    device_request: str = "auto",
    dry_run: bool = False,
) -> dict[str, Any]:
    output_path = output_path.expanduser().resolve()
    report_path = (
        report_path.expanduser().resolve()
        if report_path
        else output_path.with_suffix(".report.json")
    )
    if output_path == report_path:
        raise ValueError("Checkpoint and report paths must be different.")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {output_path}")
    if not dry_run and report_path.exists():
        raise FileExistsError(f"Refusing to overwrite report: {report_path}")
    if epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError("epochs, patience, and batch size must be positive.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = _resolve_device(device_request)

    records = gather_records(positive_dir, negative_dirs)
    groups = group_duplicate_records(records)
    splits = grouped_split(groups, seed)
    counts = {
        split: dict(Counter(
            "redness" if record["label"] else "non_redness"
            for record in examples
        ))
        for split, examples in splits.items()
    }
    split_hashes = {
        split: {record["sha256"] for record in examples}
        for split, examples in splits.items()
    }
    for first in ("train", "validation", "test"):
        for second in ("train", "validation", "test"):
            if first < second and split_hashes[first] & split_hashes[second]:
                raise RuntimeError(f"Duplicate image leakage between {first} and {second}.")

    print(f"device={device}; image_size={IMAGE_SIZE}; batch_size={batch_size}; workers=0")
    print(f"duplicate_groups={len(groups)}; image_counts={json.dumps(counts, sort_keys=True)}")
    if dry_run:
        return {"device": device, "image_counts": counts, "duplicate_groups": len(groups)}

    loaders = {
        split: DataLoader(
            RednessDataset(examples, augment=split == "train"),
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=0,
            generator=torch.Generator().manual_seed(seed),
        )
        for split, examples in splits.items()
    }
    model = _load_transfer_model(transfer_checkpoint).to(device)
    train_counts = Counter(int(record["label"]) for record in splits["train"])
    weights = torch.tensor(
        [
            len(splits["train"]) / (2 * train_counts[label])
            for label in (0, 1)
        ],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": 0.0001},
            {"params": model.classifier.parameters(), "lr": 0.001},
        ],
        weight_decay=0.0005,
    )

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for images, targets in loaders["train"]:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(targets)
            sample_count += len(targets)

        validation = evaluate(model, loaders["validation"], device)
        epoch_result = {
            "epoch": epoch,
            "train_loss": loss_sum / max(sample_count, 1),
            "validation": validation,
        }
        history.append(epoch_result)
        print(
            f"epoch {epoch}/{epochs} train_loss={epoch_result['train_loss']:.4f} "
            f"val_loss={validation['loss']:.4f} "
            f"val_precision={validation['precision']:.4f} "
            f"val_recall={validation['recall']:.4f} "
            f"val_f1={validation['f1']:.4f}",
            flush=True,
        )
        if validation["loss"] < best_loss:
            best_loss = float(validation["loss"])
            best_epoch = epoch
            stale_epochs = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping after {patience} epochs without val-loss improvement.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a best validation checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    validation_metrics = evaluate(model, loaders["validation"], device)
    report = {
        "task": "redness image classification using supplied binary folder labels",
        "label_order": LABELS,
        "negative_label_provenance": (
            "Caller-supplied directory; images must be manually verified as "
            "non-redness. Dataset category folders are not accepted as proof "
            "that redness is absent."
        ),
        "image_size": IMAGE_SIZE,
        "device": device,
        "seed": seed,
        "split_ratios": SPLIT_RATIOS,
        "split_counts": counts,
        "duplicate_group_count": len(groups),
        "duplicate_checks": [
            "SHA-256 exact duplicates",
            "normalized source filename variants",
            "64-bit grayscale DCT perceptual hash, Hamming distance <= 4",
        ],
        "transfer_checkpoint": str(transfer_checkpoint.resolve()),
        "best_epoch": best_epoch,
        "validation": validation_metrics,
        "training_history": history,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() or report_path.exists():
        raise FileExistsError("Refusing to overwrite an existing output artifact.")
    torch.save(
        {
            "architecture": "SkinCategoryNet",
            "labels": LABELS,
            "image_size": IMAGE_SIZE,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "evaluation": validation_metrics,
            "training_metadata": report,
        },
        output_path,
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"best_epoch={best_epoch}")
    print(f"validation_metrics={json.dumps(validation_metrics, sort_keys=True)}")
    print(f"checkpoint={output_path}")
    print(f"report={report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--positive-dir",
        type=Path,
        default=DEFAULT_POSITIVE_DIR,
        help="Folder of images labeled Redness.",
    )
    parser.add_argument(
        "--negative-dir",
        type=Path,
        action="append",
        required=True,
        help=(
            "Manually curated confirmed non-redness images. Repeat the option "
            "for additional folders. Existing category folders are not valid "
            "negatives without separate review."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("models") / "redness_classifier.pt",
    )
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--transfer-checkpoint", type=Path, default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report deterministic split counts without training.",
    )
    args = parser.parse_args()
    train(
        positive_dir=args.positive_dir,
        negative_dirs=args.negative_dir,
        output_path=args.output,
        report_path=args.report,
        transfer_checkpoint=args.transfer_checkpoint,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        seed=args.seed,
        device_request=args.device,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
