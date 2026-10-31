"""Binary classification metrics and ROC/AUC implemented with core Python."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def _validated_labels(y_true: Iterable[int], y_pred: Iterable[int]) -> tuple[list[int], list[int]]:
    actual, predicted = list(y_true), list(y_pred)
    if not actual:
        raise ValueError("Cannot evaluate an empty label collection.")
    if len(actual) != len(predicted):
        raise ValueError(f"Target and prediction lengths differ ({len(actual)} != {len(predicted)}).")
    if any(type(label) is not int or label not in (0, 1) for label in actual + predicted):
        raise ValueError("Labels and predictions must be binary integers: 0 (normal) or 1 (attack).")
    return actual, predicted


def confusion_matrix(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[str, int]:
    """Return binary counts with attack as positive: TN, FP, FN, TP."""
    actual, predicted = _validated_labels(y_true, y_pred)
    tn = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp}


def _ratio(numerator: int | float, denominator: int | float) -> float:
    # Undefined positive-class denominators map to zero, a conventional stable
    # choice for reporting classifiers that never make a positive prediction.
    return numerator / denominator if denominator else 0.0


def _class_metrics(support: int, predicted_count: int, correct: int) -> dict[str, float | int]:
    precision = _ratio(correct, predicted_count)
    recall = _ratio(correct, support)
    f1 = _ratio(2.0 * precision * recall, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "support": support}


def classification_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[str, Any]:
    """Return standard attack-positive metrics and per-class scores.

    A zero denominator yields 0 for that ratio. Balanced accuracy averages the
    two class recalls, so a missing class contributes a zero recall by convention.
    """
    actual, predicted = _validated_labels(y_true, y_pred)
    counts = confusion_matrix(actual, predicted)
    tn, fp, fn, tp = (counts[key] for key in ("TN", "FP", "FN", "TP"))
    accuracy = (tp + tn) / len(actual)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2.0 * precision * recall, precision + recall)
    specificity = _ratio(tn, tn + fp)
    class_zero = _class_metrics(tn + fp, tn + fn, tn)
    class_one = _class_metrics(tp + fn, tp + fp, tp)
    return {
        "confusion_matrix": counts,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "false_positive_rate": _ratio(fp, fp + tn),
        "false_negative_rate": _ratio(fn, fn + tp),
        "balanced_accuracy": (class_zero["recall"] + class_one["recall"]) / 2.0,
        "per_class": {"0": class_zero, "1": class_one},
        "macro_f1": (class_zero["f1"] + class_one["f1"]) / 2.0,
        "support": len(actual),
    }


def roc_curve_auc(y_true: Iterable[int], attack_scores: Iterable[float]) -> dict[str, Any]:
    """Build grouped-score ROC coordinates and trapezoidal AUC.

    If either true class is absent, the curve is undefined and returns empty
    coordinate arrays with ``auc=None`` and a reason; no score is fabricated.
    """
    actual, scores = list(y_true), list(attack_scores)
    if not actual:
        raise ValueError("Cannot calculate ROC for an empty label collection.")
    if len(actual) != len(scores):
        raise ValueError(f"Target and score lengths differ ({len(actual)} != {len(scores)}).")
    if any(type(label) is not int or label not in (0, 1) for label in actual):
        raise ValueError("ROC targets must be binary integers: 0 (normal) or 1 (attack).")
    clean_scores: list[float] = []
    for index, score in enumerate(scores, start=1):
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"Attack score at position {index} is not numeric.")
        normalized = float(score)
        if not 0.0 <= normalized <= 1.0:
            raise ValueError(f"Attack score at position {index} must be between 0 and 1.")
        clean_scores.append(normalized)

    positives = sum(label == 1 for label in actual)
    negatives = len(actual) - positives
    if not positives or not negatives:
        missing = "positive" if not positives else "negative"
        return {"false_positive_rate": [], "true_positive_rate": [], "thresholds": [], "auc": None,
                "undefined_reason": f"ROC/AUC undefined because the {missing} class is absent."}

    sorted_pairs = sorted(zip(clean_scores, actual), key=lambda pair: pair[0], reverse=True)
    fpr, tpr, thresholds = [0.0], [0.0], [None]
    tp = fp = 0
    position = 0
    while position < len(sorted_pairs):
        threshold = sorted_pairs[position][0]
        while position < len(sorted_pairs) and sorted_pairs[position][0] == threshold:
            if sorted_pairs[position][1] == 1:
                tp += 1
            else:
                fp += 1
            position += 1
        tpr.append(tp / positives)
        fpr.append(fp / negatives)
        thresholds.append(threshold)
    auc = sum(
        (fpr[index] - fpr[index - 1]) * (tpr[index] + tpr[index - 1]) / 2.0
        for index in range(1, len(fpr))
    )
    return {"false_positive_rate": fpr, "true_positive_rate": tpr,
            "thresholds": thresholds, "auc": auc, "undefined_reason": None}


def evaluate_binary(y_true: Iterable[int], y_pred: Iterable[int], attack_scores: Iterable[float]) -> dict[str, Any]:
    """Combine thresholded classification metrics with score-based ROC/AUC."""
    actual, predicted = _validated_labels(y_true, y_pred)
    scores = list(attack_scores)
    if len(scores) != len(actual):
        raise ValueError(f"Target and score lengths differ ({len(actual)} != {len(scores)}).")
    return {**classification_metrics(actual, predicted), "roc": roc_curve_auc(actual, scores)}
