"""Deterministic data splitting and validation-only tree-depth selection."""

from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from ..data.dataset import Dataset
from ..data.preprocessing import FeaturePreprocessor
from ..models.decision_tree import DecisionTreeClassifier
from .metrics import classification_metrics, evaluate_binary


@dataclass(frozen=True)
class StratifiedIndices:
    """Original dataset indices split without breaking feature/label alignment."""

    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    seed: int
    validation_fraction: float


def stratified_split_indices(
    targets: Sequence[int], validation_fraction: float = 0.2, seed: int = 42
) -> StratifiedIndices:
    """Split each binary class separately, rounding validation counts half-up.

    For every class with at least two rows, each partition receives at least one.
    Original indexes are sorted before return; the local seeded RNG determines
    membership and does not mutate process-global random state.
    """
    if not targets:
        raise ValueError("Cannot split an empty target sequence.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1.")
    if type(seed) is not int:
        raise ValueError("seed must be an integer.")
    if any(type(label) is not int or label not in (0, 1) for label in targets):
        raise ValueError("Targets must use binary integer labels 0 and 1.")

    grouped: dict[int, list[int]] = {0: [], 1: []}
    for index, label in enumerate(targets):
        grouped[label].append(index)
    if any(len(indices) < 2 for indices in grouped.values()):
        raise ValueError("A stratified split needs at least two records from each class.")

    rng = random.Random(seed)
    train_indices: list[int] = []
    validation_indices: list[int] = []
    for label in (0, 1):
        class_indices = grouped[label][:]
        rng.shuffle(class_indices)
        count = int(len(class_indices) * validation_fraction + 0.5)
        count = max(1, min(len(class_indices) - 1, count))
        validation_indices.extend(class_indices[:count])
        train_indices.extend(class_indices[count:])

    return StratifiedIndices(tuple(sorted(train_indices)), tuple(sorted(validation_indices)), seed, validation_fraction)


def majority_class(targets: Iterable[int]) -> int:
    """Return the training majority; class 0 wins ties deterministically."""
    counts = Counter(targets)
    if not counts:
        raise ValueError("Cannot calculate a baseline from empty training labels.")
    return 1 if counts.get(1, 0) > counts.get(0, 0) else 0


def _subset(dataset: Dataset, indices: Sequence[int]) -> tuple[list[tuple[Any, ...]], list[int]]:
    return [dataset.features[index] for index in indices], [dataset.targets[index] for index in indices]


def select_tree_depth(
    dataset: Dataset,
    split: StratifiedIndices,
    candidate_depths: Sequence[int] = (2, 4, 6, 8, 10),
    min_samples_split: int = 4,
    min_samples_leaf: int = 2,
    min_impurity_decrease: float = 0.0,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Select depth by validation attack F1, recall, then shallower depth.

    A single max-depth tree is fitted and evaluated at shallower cutoffs. CART's
    choices through depth *d* are identical to an independent tree stopped at
    *d*, because the stopping limit cannot change any earlier node. This shares
    the expensive training prefix while retaining real fit time and separate
    timed predictions for each candidate depth.
    """
    depths = tuple(candidate_depths)
    if not depths or any(type(depth) is not int or depth < 0 for depth in depths):
        raise ValueError("candidate_depths must contain nonnegative integers.")
    if len(set(depths)) != len(depths):
        raise ValueError("candidate_depths must not contain duplicates.")
    max_depth = max(depths)
    train_rows, train_targets = _subset(dataset, split.train_indices)
    validation_rows, validation_targets = _subset(dataset, split.validation_indices)
    preprocessor = FeaturePreprocessor().fit(train_rows, dataset.feature_names, dataset.feature_types)
    x_train = preprocessor.transform(train_rows)
    x_validation = preprocessor.transform(validation_rows)

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        min_impurity_decrease=min_impurity_decrease,
    )
    started = time.perf_counter()
    model.fit(x_train, train_targets, preprocessor.feature_names, preprocessor.feature_types)
    shared_fit_seconds = time.perf_counter() - started
    if progress:
        progress(f"Shared nested candidate tree fit complete in {shared_fit_seconds:.2f}s.")

    majority = majority_class(train_targets)
    baseline_predictions = [majority] * len(validation_targets)
    baseline = classification_metrics(validation_targets, baseline_predictions)
    candidates: list[dict[str, Any]] = []
    for depth in sorted(depths):
        if progress:
            progress(f"Scoring candidate maximum depth {depth} on internal train and validation partitions.")
        started = time.perf_counter()
        train_predictions = model.predict(x_train, max_depth=depth)
        train_prediction_seconds = time.perf_counter() - started
        started = time.perf_counter()
        validation_predictions = model.predict(x_validation, max_depth=depth)
        validation_prediction_seconds = time.perf_counter() - started
        train_metrics = classification_metrics(train_targets, train_predictions)
        validation_metrics = classification_metrics(validation_targets, validation_predictions)
        candidates.append({
            "max_depth": depth,
            "min_samples_split": min_samples_split,
            "min_samples_leaf": min_samples_leaf,
            "min_impurity_decrease": min_impurity_decrease,
            "train_size": len(train_targets),
            "validation_size": len(validation_targets),
            "training_metrics": train_metrics,
            "validation_metrics": validation_metrics,
            "fit_duration_seconds": shared_fit_seconds,
            "fit_duration_note": f"Shared nested tree fit once at max_depth={max_depth}; predictions truncated at candidate depth.",
            "training_prediction_seconds": train_prediction_seconds,
            "validation_prediction_seconds": validation_prediction_seconds,
        })
        if progress:
            progress(f"Depth {depth}: validation attack F1={validation_metrics['f1']:.4f}, recall={validation_metrics['recall']:.4f}.")

    selected = max(candidates, key=lambda candidate: (
        candidate["validation_metrics"]["f1"],
        candidate["validation_metrics"]["recall"],
        -candidate["max_depth"],
    ))
    return {
        "split": {
            "seed": split.seed,
            "validation_fraction": split.validation_fraction,
            "train_indices": list(split.train_indices),
            "validation_indices": list(split.validation_indices),
        },
        "baseline": {"predicted_class": majority, "validation_metrics": baseline},
        "candidates": candidates,
        "selection_metric": "validation attack-class F1; ties by higher attack recall, then shallower max_depth",
        "selected_max_depth": selected["max_depth"],
        "selection_metrics": selected["validation_metrics"],
        "preprocessor": preprocessor,
        "shared_candidate_model": model,
    }


def fit_final_model(dataset: Dataset, parameters: dict[str, Any]) -> tuple[FeaturePreprocessor, DecisionTreeClassifier, float]:
    """Fit fresh preprocessing and a fresh tree on the complete official train split."""
    preprocessor = FeaturePreprocessor().fit(dataset.features, dataset.feature_names, dataset.feature_types)
    matrix = preprocessor.transform(dataset.features)
    model = DecisionTreeClassifier(**parameters)
    started = time.perf_counter()
    model.fit(matrix, dataset.targets, preprocessor.feature_names, preprocessor.feature_types)
    return preprocessor, model, time.perf_counter() - started


def evaluate_model_on_dataset(
    model: DecisionTreeClassifier, preprocessor: FeaturePreprocessor, dataset: Dataset
) -> dict[str, Any]:
    """Evaluate a saved/fitted pair on a held-out dataset without refitting state."""
    if model.feature_names != preprocessor.feature_names or model.feature_types != preprocessor.feature_types:
        raise ValueError("Model and preprocessor feature schemas do not match.")
    if dataset.feature_names != preprocessor.feature_names or dataset.feature_types != preprocessor.feature_types:
        raise ValueError("Evaluation dataset schema does not match the fitted model artifacts.")
    matrix = preprocessor.transform(dataset.features)
    started = time.perf_counter()
    predictions = model.predict(matrix)
    prediction_seconds = time.perf_counter() - started
    started = time.perf_counter()
    probabilities = model.predict_proba(matrix)
    probability_seconds = time.perf_counter() - started
    attack_scores = [pair[1] for pair in probabilities]
    metrics = evaluate_binary(dataset.targets, predictions, attack_scores)
    if sum(metrics["confusion_matrix"].values()) != len(dataset) or len(predictions) != len(dataset):
        raise RuntimeError("Evaluation prediction counts do not match the dataset row count.")
    return {
        "metrics": metrics,
        "predictions": predictions,
        "attack_probabilities": attack_scores,
        "prediction_seconds": prediction_seconds,
        "probability_seconds": probability_seconds,
        "row_count": len(dataset),
    }
