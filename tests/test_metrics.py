"""Hand-calculated tests for binary classification and ROC metrics."""

import unittest

from src.network_anomaly_detection.evaluation.metrics import (
    classification_metrics, confusion_matrix, evaluate_binary, roc_curve_auc,
)


class MetricTests(unittest.TestCase):
    def test_confusion_and_all_binary_formulas(self) -> None:
        actual, predicted = [0, 0, 1, 1], [0, 1, 0, 1]
        self.assertEqual(confusion_matrix(actual, predicted), {"TN": 1, "FP": 1, "FN": 1, "TP": 1})
        metrics = classification_metrics(actual, predicted)
        self.assertEqual(metrics["support"], 4)
        for key in ("accuracy", "precision", "recall", "f1", "specificity", "false_positive_rate",
                    "false_negative_rate", "balanced_accuracy", "macro_f1"):
            self.assertAlmostEqual(metrics[key], 0.5)
        self.assertEqual(metrics["per_class"]["0"], {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2})
        self.assertEqual(metrics["per_class"]["1"], {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2})

    def test_zero_denominators_and_single_class_are_stable(self) -> None:
        metrics = classification_metrics([0, 0], [0, 0])
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1"], 0.0)
        self.assertEqual(metrics["specificity"], 1.0)
        self.assertEqual(metrics["per_class"]["1"]["support"], 0)
        roc = roc_curve_auc([0, 0], [0.1, 0.2])
        self.assertIsNone(roc["auc"])
        self.assertIn("positive class is absent", roc["undefined_reason"])

    def test_roc_perfect_reversed_and_tied_scores(self) -> None:
        perfect = roc_curve_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        reversed_scores = roc_curve_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
        tied = roc_curve_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(perfect["auc"], 1.0)
        self.assertAlmostEqual(reversed_scores["auc"], 0.0)
        self.assertAlmostEqual(tied["auc"], 0.5)
        self.assertEqual((perfect["false_positive_rate"][0], perfect["true_positive_rate"][0]), (0.0, 0.0))
        self.assertEqual((perfect["false_positive_rate"][-1], perfect["true_positive_rate"][-1]), (1.0, 1.0))
        self.assertEqual(len(tied["false_positive_rate"]), 2)

    def test_input_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            confusion_matrix([], [])
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            classification_metrics([0, 1], [0])
        with self.assertRaisesRegex(ValueError, "binary integers"):
            classification_metrics([0, 2], [0, 1])
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            roc_curve_auc([0, 1], [0.2, 1.1])
        self.assertEqual(evaluate_binary([0, 1], [0, 1], [0.1, 0.9])["confusion_matrix"]["TP"], 1)


if __name__ == "__main__":
    unittest.main()
