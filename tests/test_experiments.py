"""Tests for stratification and validation-based depth selection."""

import unittest

from src.network_anomaly_detection.data.dataset import Dataset
from src.network_anomaly_detection.evaluation.experiments import (
    select_tree_depth, stratified_split_indices,
)


def sample_dataset() -> Dataset:
    rows, targets, labels = [], [], []
    for target in (0, 1):
        for index in range(20):
            rows.append((float(index + 30 * target), f"unique-{target}-{index}"))
            targets.append(target)
            labels.append("normal" if target == 0 else "attack")
    return Dataset(("duration", "service"), ("numerical", "categorical"), tuple(rows), tuple(targets), tuple(labels))


class ExperimentTests(unittest.TestCase):
    def test_stratified_split_is_deterministic_disjoint_and_aligned(self) -> None:
        targets = [0] * 10 + [1] * 10
        first = stratified_split_indices(targets, 0.2, 7)
        second = stratified_split_indices(targets, 0.2, 7)
        self.assertEqual(first, second)
        self.assertEqual(set(first.train_indices) & set(first.validation_indices), set())
        self.assertEqual(set(first.train_indices) | set(first.validation_indices), set(range(len(targets))))
        self.assertEqual([targets[index] for index in first.validation_indices].count(0), 2)
        self.assertEqual([targets[index] for index in first.validation_indices].count(1), 2)
        self.assertNotEqual(first, stratified_split_indices(targets, 0.2, 8))

    def test_rare_class_and_invalid_fraction_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two records"):
            stratified_split_indices([0, 0, 0, 1], 0.2, 1)
        with self.assertRaisesRegex(ValueError, "strictly between"):
            stratified_split_indices([0, 0, 1, 1], 1.0, 1)

    def test_selection_is_deterministic_uses_training_fit_and_ties_choose_shallow(self) -> None:
        dataset = sample_dataset()
        split = stratified_split_indices(dataset.targets, 0.25, 13)
        first = select_tree_depth(dataset, split, [0, 1, 2], min_samples_split=2, min_samples_leaf=1)
        second = select_tree_depth(dataset, split, [0, 1, 2], min_samples_split=2, min_samples_leaf=1)
        self.assertEqual(first["selected_max_depth"], second["selected_max_depth"])
        self.assertEqual(
            [item["validation_metrics"] for item in first["candidates"]],
            [item["validation_metrics"] for item in second["candidates"]],
        )
        self.assertEqual(first["selection_metric"].split(";")[0], "validation attack-class F1")
        validation_rows = [dataset.features[i] for i in split.validation_indices]
        transformed = first["preprocessor"].transform(validation_rows)
        self.assertTrue(any(row[1] == first["preprocessor"].UNKNOWN_CATEGORY_ID for row in transformed))

        constant = Dataset(("x",), ("numerical",), ((1.0,),) * 20, tuple([0] * 10 + [1] * 10),
                           tuple(["normal"] * 10 + ["attack"] * 10))
        tie_split = stratified_split_indices(constant.targets, 0.2, 4)
        tied = select_tree_depth(constant, tie_split, [0, 1, 2], min_samples_split=2, min_samples_leaf=1)
        self.assertEqual(tied["selected_max_depth"], 0)

    def test_invalid_stratified_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            stratified_split_indices([], 0.2, 42)
        with self.assertRaisesRegex(ValueError, "binary"):
            stratified_split_indices([0, 0, 2, 2], 0.2, 42)


if __name__ == "__main__":
    unittest.main()
