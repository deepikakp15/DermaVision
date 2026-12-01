#!/usr/bin/env python3
"""Prepare the CC0-licensed ISIC 2016 lesion image/mask pairs for YOLO11-seg."""

from __future__ import annotations

import concurrent.futures
import json
import random
import re
import shutil
import ssl
import sys
import threading
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import certifi
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "data" / "isic2016-segmentation-source"
PREPARED_DIR = ROOT / "data" / "isic2016-skin-lesion-seg"
METADATA_URL = (
    "https://api.isic-archive.com/api/v2/images/search/"
    "?collections=74&limit=100"
)
ARCHIVES = {
    "images": (
        "ISBI2016_ISIC_Part1_Training_Data.zip",
        "https://isic-archive.s3.amazonaws.com/challenges/2016/"
        "ISBI2016_ISIC_Part1_Training_Data.zip",
    ),
    "masks": (
        "ISBI2016_ISIC_Part1_Training_GroundTruth.zip",
        "https://isic-archive.s3.amazonaws.com/challenges/2016/"
        "ISBI2016_ISIC_Part1_Training_GroundTruth.zip",
    ),
}
EXPECTED_PAIRS = 900
SEED = 42
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def fetch_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(
        url, headers={"User-Agent": "DermaVision-ISIC2016-preparation/1.0"}
    )
    with urllib.request.urlopen(
        request, timeout=45, context=SSL_CONTEXT
    ) as response:
        return json.load(response)


def fetch_collection_metadata() -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    url: str | None = METADATA_URL
    while url:
        page = fetch_json(url)
        for record in page.get("results", []):
            records[record["isic_id"]] = record
        url = page.get("next")
    if len(records) != EXPECTED_PAIRS:
        raise RuntimeError(
            f"Expected {EXPECTED_PAIRS} collection records, got {len(records)}"
        )
    non_cc0 = {
        image_id: record.get("copyright_license")
        for image_id, record in records.items()
        if record.get("copyright_license") != "CC-0"
    }
    if non_cc0:
        raise RuntimeError(
            f"Collection includes non-CC0 images; refusing to prepare: {non_cc0}"
        )
    if any(
        record.get("metadata", {}).get("acquisition", {}).get("image_type")
        != "dermoscopic"
        for record in records.values()
    ):
        raise RuntimeError("Unexpected image type in the ISIC 2016 collection")
    return records


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    temporary = destination.with_suffix(destination.suffix + ".partial")
    parts_dir = destination.with_name(destination.name + ".parts")
    parts_dir.mkdir(exist_ok=True)
    user_agent = "DermaVision-ISIC2016-preparation/1.0"
    head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": user_agent})
    with urllib.request.urlopen(head, timeout=45, context=SSL_CONTEXT) as response:
        total = int(response.headers["Content-Length"])
    workers = 8
    part_size = (total + workers - 1) // workers
    previous_partial = parts_dir / "part-00000"
    if temporary.exists() and not previous_partial.exists():
        temporary.replace(previous_partial)

    ranges = []
    for index in range(workers):
        start = index * part_size
        end = min(start + part_size, total) - 1
        if start >= total:
            break
        part = parts_dir / f"part-{index:05d}"
        existing = part.stat().st_size if part.exists() else 0
        expected = end - start + 1
        if existing > expected:
            raise RuntimeError(f"Invalid partial download size: {part}")
        ranges.append((index, start, end, part, existing))

    progress_lock = threading.Lock()
    received = sum(item[4] for item in ranges)
    next_report = ((received * 100 // total) // 10 + 1) * 10
    print(
        f"Downloading {destination.name}: resuming at "
        f"{received:,}/{total:,} bytes with {workers} connections.",
        flush=True,
    )

    def download_part(item: tuple[int, int, int, Path, int]) -> None:
        nonlocal received, next_report
        _, start, end, part, existing = item
        if existing == end - start + 1:
            return
        request = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={start + existing}-{end}",
                "User-Agent": user_agent,
            },
        )
        with urllib.request.urlopen(
            request, timeout=90, context=SSL_CONTEXT
        ) as response:
            if response.status != 206:
                raise RuntimeError(
                    f"Server did not honor the byte range for {destination.name}"
                )
            expected_range = f"bytes {start + existing}-{end}/"
            if not response.headers.get("Content-Range", "").startswith(
                expected_range
            ):
                raise RuntimeError(
                    f"Unexpected Content-Range for {destination.name}: "
                    f"{response.headers.get('Content-Range')}"
                )
            with part.open("ab") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    with progress_lock:
                        received += len(chunk)
                        percent = received * 100 // total
                        if percent >= next_report:
                            print(
                                f"Downloading {destination.name}: {percent}% "
                                f"({received:,}/{total:,} bytes)",
                                flush=True,
                            )
                            next_report += 10
        if part.stat().st_size != end - start + 1:
            raise RuntimeError(f"Incomplete archive chunk: {part}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(download_part, item) for item in ranges]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    with temporary.open("wb") as output:
        for _, _, _, part, _ in ranges:
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=1024 * 1024)
    if temporary.stat().st_size != total:
        raise RuntimeError(f"Assembled archive has an invalid size: {temporary}")
    temporary.replace(destination)
    for part in parts_dir.iterdir():
        if part.is_file():
            part.unlink()
    parts_dir.rmdir()


def image_id_from_name(name: str, suffix: str) -> str | None:
    match = re.search(rf"ISIC_(\d+){re.escape(suffix)}$", name)
    return f"ISIC_{match.group(1)}" if match else None


def extract_archive(archive_path: Path, destination: Path) -> dict[str, Path]:
    if not destination.exists():
        destination.mkdir(parents=True)
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                name = Path(member.filename).name
                if not name:
                    continue
                image_dir = destination / "files"
                image_dir.mkdir(exist_ok=True)
                target = image_dir / name
                with archive.open(member) as source, target.open("wb") as output:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
    files_dir = destination / "files"
    return {path.name: path for path in files_dir.iterdir() if path.is_file()}


def perceptual_hash(image_path: Path) -> int:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Could not decode image: {image_path}")
    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))[:8, :8]
    values = dct.flatten()[1:]
    median = float(np.median(values))
    result = 0
    for bit, value in enumerate(values):
        if value > median:
            result |= 1 << bit
    return result


def duplicate_groups(image_paths: dict[str, Path]) -> list[list[str]]:
    identifiers = sorted(image_paths)
    hashes = [perceptual_hash(image_paths[image_id]) for image_id in identifiers]
    parents = list(range(len(identifiers)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for left in range(len(hashes)):
        for right in range(left + 1, len(hashes)):
            if (hashes[left] ^ hashes[right]).bit_count() <= 4:
                union(left, right)

    grouped: dict[int, list[str]] = {}
    for index, image_id in enumerate(identifiers):
        grouped.setdefault(find(index), []).append(image_id)
    return list(grouped.values())


def split_groups(
    groups: list[list[str]], seed: int
) -> dict[str, list[str]]:
    shuffled = [group.copy() for group in groups]
    random.Random(seed).shuffle(shuffled)
    targets = {
        "train": EXPECTED_PAIRS * 0.8,
        "val": EXPECTED_PAIRS * 0.1,
        "test": EXPECTED_PAIRS * 0.1,
    }
    splits: dict[str, list[str]] = {name: [] for name in targets}
    for group in shuffled:
        split = min(
            targets,
            key=lambda name: len(splits[name]) / targets[name],
        )
        splits[split].extend(group)
    return splits


def polygon_lines(mask_path: Path, width: int, height: int) -> list[str]:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Could not decode mask: {mask_path}")
    if mask.shape != (height, width):
        raise RuntimeError(
            f"Mask/image dimensions differ for {mask_path.name}: "
            f"{mask.shape[1]}x{mask.shape[0]} vs {width}x{height}"
        )
    values = set(np.unique(mask).tolist())
    if not values.issubset({0, 255}) or 255 not in values:
        raise RuntimeError(
            f"Unexpected binary mask values or empty mask in {mask_path.name}: "
            f"{sorted(values)}"
        )
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    lines: list[str] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, max(1.0, perimeter * 0.001), True)
        points = polygon.reshape(-1, 2)
        if len(points) < 3:
            continue
        normalized = []
        for x, y in points:
            normalized.extend(
                (
                    f"{min(max(float(x) / width, 0.0), 1.0):.6f}",
                    f"{min(max(float(y) / height, 0.0), 1.0):.6f}",
                )
            )
        lines.append("0 " + " ".join(normalized))
    if not lines:
        raise RuntimeError(f"No valid polygon found in mask: {mask_path}")
    return lines


def main() -> None:
    if PREPARED_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite prepared dataset: {PREPARED_DIR}"
        )

    print("Verifying official ISIC 2016 collection metadata...", flush=True)
    metadata = fetch_collection_metadata()
    print(
        f"Verified {len(metadata)} images; all are CC-0 and dermoscopic.",
        flush=True,
    )

    archive_paths: dict[str, Path] = {}
    for kind, (filename, url) in ARCHIVES.items():
        archive_path = SOURCE_DIR / "archives" / filename
        download(url, archive_path)
        archive_paths[kind] = archive_path

    extracted: dict[str, dict[str, Path]] = {}
    for kind, archive_path in archive_paths.items():
        extracted[kind] = extract_archive(
            archive_path, SOURCE_DIR / "extracted" / kind
        )

    images = {
        image_id: path
        for name, path in extracted["images"].items()
        if (image_id := image_id_from_name(name, ".jpg"))
    }
    masks = {
        image_id: path
        for name, path in extracted["masks"].items()
        if (image_id := image_id_from_name(name, "_Segmentation.png"))
    }
    metadata_ids = set(metadata)
    image_ids = set(images)
    mask_ids = set(masks)
    if (
        len(images) != EXPECTED_PAIRS
        or len(masks) != EXPECTED_PAIRS
        or image_ids != mask_ids
        or image_ids != metadata_ids
    ):
        raise RuntimeError(
            "Dataset pairing mismatch: "
            f"images={len(images)}, masks={len(masks)}, "
            f"metadata={len(metadata_ids)}, "
            f"image_only={sorted(image_ids - mask_ids)[:10]}, "
            f"mask_only={sorted(mask_ids - image_ids)[:10]}"
        )

    print("Checking image readability and duplicates...", flush=True)
    for image_id, image_path in images.items():
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unreadable image: {image_path}")
        mask = cv2.imread(str(masks[image_id]), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != image.shape[:2]:
            raise RuntimeError(
                f"Unreadable or mismatched mask for {image_id}"
            )
    groups = duplicate_groups(images)
    splits = split_groups(groups, SEED)
    if set(splits["train"]) & set(splits["val"]) or set(splits["train"]) & set(
        splits["test"]
    ) or set(splits["val"]) & set(splits["test"]):
        raise RuntimeError("A duplicate group crossed split boundaries")

    split_counts: dict[str, dict[str, int]] = {}
    polygon_count = 0
    for split_name, image_split in splits.items():
        for image_id in image_split:
            source_image = images[image_id]
            image = cv2.imread(str(source_image), cv2.IMREAD_COLOR)
            height, width = image.shape[:2]
            lines = polygon_lines(masks[image_id], width, height)
            out_image = PREPARED_DIR / "images" / split_name / source_image.name
            out_label = PREPARED_DIR / "labels" / split_name / (
                f"{image_id}.txt"
            )
            out_image.parent.mkdir(parents=True, exist_ok=True)
            out_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_image, out_image)
            out_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
            polygon_count += len(lines)
        split_counts[split_name] = {
            "images": len(image_split),
            "polygons": sum(
                len(
                    (PREPARED_DIR / "labels" / split_name / f"{image_id}.txt")
                    .read_text(encoding="utf-8")
                    .splitlines()
                )
                for image_id in image_split
            ),
        }

    yaml_path = PREPARED_DIR / "skin_lesion.yaml"
    yaml_path.write_text(
        f"path: {PREPARED_DIR.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: skin_lesion\n",
        encoding="utf-8",
    )
    manifest = {
        "source": "ISIC 2016 Challenge Task 1 Training",
        "source_collection_id": 74,
        "image_license": "CC-0 for all 900 images, verified via official ISIC API",
        "mask_license": (
            "CC0 under ISIC Archive Terms of Use for Archive annotations; "
            "the challenge identifies these as expert ground-truth annotations"
        ),
        "mask_semantics": "binary generic dermoscopic lesion boundary",
        "not_face_domain": True,
        "class_names": {"0": "skin_lesion"},
        "seed": SEED,
        "duplicate_method": (
            "connected components of 63-bit DCT perceptual hashes, "
            "Hamming distance <= 4"
        ),
        "duplicate_groups": len(groups),
        "splits": split_counts,
        "total_polygons": polygon_count,
        "per_image_license_counts": dict(
            Counter(record["copyright_license"] for record in metadata.values())
        ),
    }
    (PREPARED_DIR / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (PREPARED_DIR / "ISIC_LICENSES.md").write_text(
        "# ISIC 2016 data reuse notes\n\n"
        "- Images: each of the 900 source image records in ISIC collection 74 "
        "reported `CC-0` from the official ISIC API when prepared.\n"
        "- Masks: binary lesion outlines are from the ISIC 2016 challenge "
        "ground-truth archive. ISIC's current Terms of Use assign CC0 to "
        "annotations submitted to the Archive; the challenge identifies these "
        "as expert ground-truth annotations.\n"
        "- The images are dermoscopic lesion close-ups, not facial portraits. "
        "The single class is only `skin_lesion`; these masks are not labels "
        "for pigmentation, erythema, acne subtype, or pores.\n"
        "- Sources: [ISIC 2016 challenge](https://challenge.isic-archive.com/"
        "landing/2016/37/), [ISIC terms](https://challenge.isic-archive.com/"
        "terms-of-use/), [ISIC image API](https://api.isic-archive.com/"
        "api/v2/collections/74/).\n",
        encoding="utf-8",
    )
    print(f"Prepared dataset: {PREPARED_DIR}", flush=True)
    print(f"Dataset YAML: {yaml_path}", flush=True)
    print(f"Duplicate groups: {len(groups)}", flush=True)
    print(f"Polygons: {split_counts}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Dataset preparation failed: {error}", file=sys.stderr)
        raise
