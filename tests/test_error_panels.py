import unittest
from pathlib import Path

from PIL import Image

from scripts.generate_error_panels import classify_case


class ErrorPanelTest(unittest.TestCase):
    def test_classifies_all_binary_cases(self):
        self.assertEqual(classify_case(1, 0.8, 0.5), "true_positive")
        self.assertEqual(classify_case(0, 0.8, 0.5), "false_positive")
        self.assertEqual(classify_case(1, 0.2, 0.5), "false_negative")
        self.assertEqual(classify_case(0, 0.2, 0.5), "true_negative")

    def test_example_images_are_valid(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        expected = (
            "fire_smoke_cc0.jpg",
            "forest_fire_cc0.png",
            "distant_smoke_cc0.jpg",
            "forest_fog_public_domain.jpg",
        )
        for filename in expected:
            with self.subTest(filename=filename), Image.open(root / filename) as image:
                image.verify()


if __name__ == "__main__":
    unittest.main()
