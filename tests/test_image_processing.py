import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.domain import Detection, PredictionResult
from src.image_processing import annotate_image, normalize_image, write_csv


class ImageProcessingTest(unittest.TestCase):
    def test_normalizes_rgba_to_rgb(self):
        image = Image.new("RGBA", (20, 10), (255, 0, 0, 120))
        self.assertEqual(normalize_image(image).mode, "RGB")

    def test_annotation_preserves_size(self):
        image = Image.new("RGB", (100, 80), "white")
        detected = Detection(1, "fogo", 0.9, 10, 10, 60, 50)
        self.assertEqual(annotate_image(image, [detected]).size, image.size)

    def test_csv_records_threshold_without_detection(self):
        result = PredictionResult((), 12.3, "CPU", 0.25)
        with tempfile.TemporaryDirectory() as directory:
            path = write_csv(Path(directory) / "result.csv", result)
            with path.open(encoding="utf-8-sig", newline="") as source:
                rows = list(csv.DictReader(source))
        self.assertEqual(rows[0]["detectado"], "False")
        self.assertEqual(rows[0]["limiar"], "0.25")


if __name__ == "__main__":
    unittest.main()
