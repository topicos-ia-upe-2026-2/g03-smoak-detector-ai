import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.create_dfire_subset import select_records
from src.prepare_dfire import compare_official_splits, inspect, render_examples


class DataAuditTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "dataset"
        colors = {"train": "red", "val": "green", "test": "blue"}
        for split, color in colors.items():
            images = self.root / split / "images"
            labels = self.root / split / "labels"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            Image.new("RGB", (32, 24), color).save(images / f"{split}_001.jpg")
            (labels / f"{split}_001.txt").write_text(
                "0 0.5 0.5 0.25 0.25\n", encoding="utf-8"
            )

    def tearDown(self):
        self.temporary.cleanup()

    def audit(self):
        return inspect(self.root, ("fumaça", "fogo"))

    def test_accepts_valid_dataset_and_renders_examples(self):
        records, errors, duplicates, repeated_ids = self.audit()
        self.assertEqual(errors, [])
        self.assertEqual(duplicates, [])
        self.assertEqual(repeated_ids, {})
        examples = render_examples(self.root, records, self.root / "audit", 1)
        self.assertEqual(len(examples), 1)
        self.assertTrue(Path(examples[0]).is_file())

    def test_rejects_invalid_class_id(self):
        (self.root / "train/labels/train_001.txt").write_text(
            "2 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
        _, errors, _, _ = self.audit()
        self.assertTrue(any("classe deve ser 0 ou 1" in error for error in errors))

    def test_rejects_zero_area_box(self):
        (self.root / "train/labels/train_001.txt").write_text(
            "0 0.5 0.5 0 0.2\n", encoding="utf-8"
        )
        _, errors, _, _ = self.audit()
        self.assertTrue(any("coordenadas fora" in error for error in errors))

    def test_rejects_box_outside_image(self):
        (self.root / "train/labels/train_001.txt").write_text(
            "0 0.95 0.5 0.2 0.2\n", encoding="utf-8"
        )
        _, errors, _, _ = self.audit()
        self.assertTrue(any("caixa ultrapassa" in error for error in errors))

    def test_detects_duplicate_across_splits(self):
        source = self.root / "train/images/train_001.jpg"
        target = self.root / "test/images/test_001.jpg"
        target.write_bytes(source.read_bytes())
        _, errors, duplicates, _ = self.audit()
        self.assertTrue(duplicates[0]["cross_split"])
        self.assertTrue(any("entre partições" in error for error in errors))

    def test_compares_official_split_ids(self):
        records, _, _, _ = self.audit()
        official = self.root / "official"
        official.mkdir()
        for split in ("train", "val", "test"):
            (official / f"{split}.txt").write_text(f"{split}_001.jpg\n", encoding="utf-8")
        comparison, errors = compare_official_splits(records, official)
        self.assertEqual(errors, [])
        self.assertEqual(comparison["test"]["missing_count"], 0)

    def test_stratified_selection_is_reproducible(self):
        groups = {
            "fumaça": [(Path(f"i{i}.jpg"), Path(f"i{i}.txt"), Path(f"i{i}.jpg")) for i in range(10)],
            "fogo": [(Path(f"f{i}.jpg"), Path(f"f{i}.txt"), Path(f"f{i}.jpg")) for i in range(10)],
        }
        first = select_records(groups, 8, 42)
        second = select_records(groups, 8, 42)
        third = select_records(groups, 8, 43)
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)


if __name__ == "__main__":
    unittest.main()
