import unittest

from src.alert_service import classify_alert
from src.domain import Detection


def detection(class_id: int) -> Detection:
    return Detection(class_id, "fumaça" if class_id == 0 else "fogo", 0.8, 1, 2, 3, 4)


class AlertServiceTest(unittest.TestCase):
    def test_no_detection_is_normal(self):
        self.assertEqual(classify_alert([]).level, "normal")

    def test_smoke_is_attention(self):
        self.assertEqual(classify_alert([detection(0)]).level, "atenção")

    def test_fire_is_high(self):
        self.assertEqual(classify_alert([detection(1)]).level, "alto")

    def test_smoke_and_fire_is_elevated(self):
        self.assertEqual(classify_alert([detection(0), detection(1)]).level, "elevado")


if __name__ == "__main__":
    unittest.main()
