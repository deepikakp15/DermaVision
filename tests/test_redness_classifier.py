from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from train_redness_classifier import (
    gather_records,
    group_duplicate_records,
    grouped_split,
    _validate_negative_directory,
)


class RednessClassifierDataTests(unittest.TestCase):
    def test_split_is_reproducible_and_duplicate_groups_do_not_leak(self) -> None:
        groups = []
        for label in (0, 1):
            for index in range(12):
                groups.append(
                    [
                        {
                            "label": label,
                            "sha256": f"{label}-{index}",
                            "source_group": f"{label}-{index}",
                            "phash": index * 100 + label,
                            "path": f"{label}-{index}.jpg",
                        },
                        {
                            "label": label,
                            "sha256": f"{label}-{index}-variant",
                            "source_group": f"{label}-{index}",
                            "phash": index * 100 + label,
                            "path": f"{label}-{index}-variant.jpg",
                        },
                    ]
                )

        first = grouped_split(groups, seed=17)
        second = grouped_split(groups, seed=17)
        self.assertEqual(
            {
                name: [row["path"] for row in rows]
                for name, rows in first.items()
            },
            {
                name: [row["path"] for row in rows]
                for name, rows in second.items()
            },
        )
        split_names = {
            name: {row["source_group"] for row in rows}
            for name, rows in first.items()
        }
        self.assertFalse(split_names["train"] & split_names["validation"])
        self.assertFalse(split_names["train"] & split_names["test"])
        self.assertFalse(split_names["validation"] & split_names["test"])

    def test_duplicate_grouping_rejects_conflicting_binary_labels(self) -> None:
        records = [
            {
                "label": 0,
                "sha256": "same",
                "source_group": "negative",
                "phash": 5,
                "path": "negative.jpg",
            },
            {
                "label": 1,
                "sha256": "same",
                "source_group": "positive",
                "phash": 5,
                "path": "positive.jpg",
            },
        ]
        with self.assertRaisesRegex(ValueError, "conflicting binary labels"):
            group_duplicate_records(records)

    def test_exact_duplicate_cannot_silently_cross_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            positive = root / "Redness"
            negative = root / "verified_negative"
            positive.mkdir()
            negative.mkdir()
            image_path = positive / "same.jpg"
            Image.new("RGB", (16, 16), "red").save(image_path)
            (negative / "same-again.jpg").write_bytes(image_path.read_bytes())

            with self.assertRaisesRegex(ValueError, "conflicting binary labels"):
                gather_records(positive, [negative])

    def test_empty_negative_directory_is_not_accepted_as_absence_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            positive = root / "Redness"
            negative = root / "verified_negative"
            positive.mkdir()
            negative.mkdir()
            Image.new("RGB", (16, 16), "red").save(positive / "positive.jpg")

            with self.assertRaisesRegex(ValueError, "No verified negative"):
                gather_records(positive, [negative])

    def test_existing_category_folder_cannot_be_passed_as_negative(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "dataset copy"
            positive = root / "Redness"
            negative_category = root / "dark spots"
            positive.mkdir(parents=True)
            negative_category.mkdir()

            with self.assertRaisesRegex(ValueError, "folder-label category"):
                _validate_negative_directory(
                    negative_category, root, {"Redness", "dark spots"}
                )


if __name__ == "__main__":
    unittest.main()
