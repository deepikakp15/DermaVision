"""Prepare, split, train, and report the legacy image-folder classifier.

Usage: python train_skin_classifier.py
This baseline checkpoint is not used by /api/analyze. Labels are mutually
exclusive dataset folder names, not lesion masks or multi-label truth.
"""

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError
from torch import nn
from torch.utils.data import DataLoader, Dataset

from skin_classifier import IMAGE_SIZE, MODEL_PATH, SkinCategoryNet, image_tensor

ROOT = Path(__file__).with_name("dataset copy")
REPORT_PATH = Path(__file__).with_name("models") / "skin_categories_report.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 20261015


def source_group(path: Path) -> str:
    """Keep common exported augmentation siblings in one data split."""
    stem = path.stem.lower().split(".rf.")[0].replace(" - copy", "")
    stem = re.sub(r"_0_\d+(?=_|$)", "", stem)
    return stem


def gather_records() -> tuple[list[str], dict[str, list[dict[str, str]]]]:
    labels = sorted(path.name for path in ROOT.iterdir() if path.is_dir())
    by_label: dict[str, list[dict[str, str]]] = {label: [] for label in labels}
    seen_hashes: dict[str, set[str]] = defaultdict(set)
    for label in labels:
        for path in sorted((ROOT / label).iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except (OSError, UnidentifiedImageError):
                continue
            if digest in seen_hashes[label]:
                continue
            seen_hashes[label].add(digest)
            by_label[label].append(
                {"path": str(path), "group": source_group(path), "sha256": digest}
            )
    return labels, by_label


def grouped_split(records: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        groups[record["group"]].append(record)
    names = list(groups)
    random.Random(SEED).shuffle(names)
    total = sum(len(rows) for rows in groups.values())
    targets = {"train": total * 0.70, "validation": total * 0.15, "test": total * 0.15}
    split = {key: [] for key in targets}
    for name in names:
        # Greedily place whole source groups in the split furthest below target.
        destination = min(targets, key=lambda key: len(split[key]) / max(targets[key], 1))
        split[destination].extend(groups[name])
    return split


class ImageFolderDataset(Dataset):
    def __init__(self, records: list[dict[str, str]], label_to_id: dict[str, int], augment: bool):
        self.records = records
        self.label_to_id = label_to_id
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self.records[index]
        with Image.open(record["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if self.augment:
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
            if random.random() < 0.6:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.82, 1.18))
            if random.random() < 0.6:
                image = ImageEnhance.Color(image).enhance(random.uniform(0.82, 1.18))
        return image_tensor(image), self.label_to_id[Path(record["path"]).parent.name]


def evaluate(model: nn.Module, loader: DataLoader, labels: list[str]) -> dict[str, object]:
    class_count = len(labels)
    model.eval()
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    loss_sum = 0.0
    total = 0
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images)
            loss_sum += float(criterion(logits, targets)) * len(targets)
            predictions = logits.argmax(dim=1)
            for actual, predicted in zip(targets.tolist(), predictions.tolist()):
                confusion[actual, predicted] += 1
            total += len(targets)
    supports = confusion.sum(axis=1)
    recalls = np.divide(
        confusion.diagonal(), supports, out=np.zeros(class_count, dtype=float), where=supports > 0
    )
    precisions = np.divide(
        confusion.diagonal(), confusion.sum(axis=0), out=np.zeros(class_count, dtype=float),
        where=confusion.sum(axis=0) > 0,
    )
    f1 = np.divide(
        2 * precisions * recalls, precisions + recalls,
        out=np.zeros(class_count, dtype=float), where=(precisions + recalls) > 0,
    )
    return {
        "samples": total,
        "loss": round(loss_sum / max(total, 1), 4),
        "accuracy": round(float(confusion.diagonal().sum() / max(total, 1)), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class": {
            labels[index]: {
                "support": int(supports[index]),
                "precision": round(float(precisions[index]), 4),
                "recall": round(float(recalls[index]), 4),
                "f1": round(float(f1[index]), 4),
            }
            for index in range(class_count)
        },
    }


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    labels, records_by_label = gather_records()
    if len(labels) < 2 or any(not records_by_label[label] for label in labels):
        raise SystemExit("Dataset must contain at least two non-empty image folders.")

    splits = {name: [] for name in ("train", "validation", "test")}
    counts = {}
    for label in labels:
        label_splits = grouped_split(records_by_label[label])
        counts[label] = {name: len(rows) for name, rows in label_splits.items()}
        for name in splits:
            splits[name].extend(label_splits[name])
    random.Random(SEED).shuffle(splits["train"])
    label_to_id = {label: index for index, label in enumerate(labels)}
    loaders = {
        name: DataLoader(
            ImageFolderDataset(rows, label_to_id, augment=name == "train"),
            batch_size=48,
            shuffle=name == "train",
            num_workers=0,
        )
        for name, rows in splits.items()
    }

    model = SkinCategoryNet(len(labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0005)
    criterion = nn.CrossEntropyLoss()
    best_validation_loss = float("inf")
    best_state = None
    history = []
    for epoch in range(1, 9):
        model.train()
        loss_sum = 0.0
        total = 0
        for images, targets in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(targets)
            total += len(targets)
        validation = evaluate(model, loaders["validation"], labels)
        history.append(
            {"epoch": epoch, "train_loss": round(loss_sum / max(total, 1), 4), **validation}
        )
        print(
            f"epoch {epoch}/8 train_loss={loss_sum / max(total, 1):.4f} "
            f"val_loss={validation['loss']:.4f} val_accuracy={validation['accuracy']:.4f} "
            f"val_macro_f1={validation['macro_f1']:.4f}",
            flush=True,
        )
        if float(validation["loss"]) < best_validation_loss:
            best_validation_loss = float(validation["loss"])
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    final = {
        "validation": evaluate(model, loaders["validation"], labels),
        "test": evaluate(model, loaders["test"], labels),
    }
    report = {
        "task": "single-label image category classification",
        "labels": labels,
        "split_seed": SEED,
        "split_policy": "70/15/15 grouped by normalized source filename within each class; exact duplicates removed",
        "counts_by_class": counts,
        "metrics": final,
        "best_epoch": min(history, key=lambda item: item["loss"])["epoch"],
        "training_history": history,
        "limitations": [
            "Folder names are image-level categories and are not lesion locations or masks.",
            "The dataset has no normal class and does not provide independent multi-label condition truth.",
            "These metrics measure held-out folder-category recognition only, not diagnosis or condition presence.",
            "Filename grouping cannot guarantee that all near-duplicate source photographs stay together.",
        ],
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "labels": labels, "evaluation": final}, MODEL_PATH
    )
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"model": str(MODEL_PATH), "report": str(REPORT_PATH), **final}, indent=2))


if __name__ == "__main__":
    main()
