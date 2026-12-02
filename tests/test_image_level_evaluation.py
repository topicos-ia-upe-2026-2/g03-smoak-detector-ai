import unittest

from src.evaluate_image_level import (
    average_precision,
    evaluate,
    metrics_at_threshold,
    select_f1_threshold,
)


class ImageLevelEvaluationTest(unittest.TestCase):
    def test_average_precision_is_perfect_for_ordered_scores(self):
        self.assertEqual(average_precision([1, 0, 1], [0.9, 0.1, 0.8]), 1.0)

    def test_metrics_count_false_alerts(self):
        metrics = metrics_at_threshold([1, 0, 0], [0.9, 0.8, 0.1], 0.5)
        self.assertEqual(metrics.true_positive, 1)
        self.assertEqual(metrics.false_positive, 1)
        self.assertEqual(metrics.negative_alert_rate, 0.5)

    def test_threshold_is_selected_on_best_f1(self):
        metrics = select_f1_threshold([1, 1, 0, 0], [0.9, 0.8, 0.4, 0.1])
        self.assertEqual(metrics.threshold, 0.8)
        self.assertEqual(metrics.f1, 1.0)

    def test_evaluate_separates_smoke_and_fire(self):
        samples = [
            {"target_0": 1, "target_1": 0, "score_0": 0.8, "score_1": 0.1},
            {"target_0": 0, "target_1": 1, "score_0": 0.2, "score_1": 0.9},
        ]
        results = evaluate(samples)
        self.assertEqual(results["fumaça"]["f1"], 1.0)
        self.assertEqual(results["fogo"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
