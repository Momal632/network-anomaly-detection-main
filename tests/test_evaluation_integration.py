"""Saved-artifact evaluation agrees with the original fitted model."""

import tempfile
import unittest
from pathlib import Path

from src.network_anomaly_detection.data.dataset import Dataset
from src.network_anomaly_detection.evaluation.experiments import (
    evaluate_model_on_dataset, fit_final_model, select_tree_depth, stratified_split_indices,
)
from src.network_anomaly_detection.utils.serialization import (
    load_model, load_preprocessor, save_model, save_preprocessor,
)


def miniature_split(offset: int) -> Dataset:
    rows, targets, labels = [], [], []
    for target in (0, 1):
        for index in range(8):
            rows.append((float(index + target * 20 + offset), "known" if index % 2 == 0 else "other"))
            targets.append(target)
            labels.append("normal" if target == 0 else "attack")
    return Dataset(("duration", "service"), ("numerical", "categorical"), tuple(rows), tuple(targets), tuple(labels))


class EvaluationIntegrationTests(unittest.TestCase):
    def test_round_trip_metrics_and_prediction_counts_match(self) -> None:
        training, test = miniature_split(0), miniature_split(1)
        split = stratified_split_indices(training.targets, 0.25, 42)
        selected = select_tree_depth(training, split, [1, 2], min_samples_split=2, min_samples_leaf=1)
        parameters = {"max_depth": selected["selected_max_depth"], "min_samples_split": 2,
                      "min_samples_leaf": 1, "min_impurity_decrease": 0.0}
        preprocessor, model, _ = fit_final_model(training, parameters)
        immediate = evaluate_model_on_dataset(model, preprocessor, test)
        self.assertEqual(sum(immediate["metrics"]["confusion_matrix"].values()), len(test))
        self.assertEqual(len(immediate["predictions"]), len(test))
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            model_path, prep_path = Path(directory) / "tree.json", Path(directory) / "prep.json"
            save_model(model, model_path)
            save_preprocessor(preprocessor, prep_path)
            loaded = evaluate_model_on_dataset(load_model(model_path), load_preprocessor(prep_path), test)
        self.assertEqual(loaded["predictions"], immediate["predictions"])
        self.assertEqual(loaded["metrics"], immediate["metrics"])
        self.assertEqual(len(loaded["attack_probabilities"]), len(test))

    def test_artifact_schema_mismatch_is_rejected(self) -> None:
        training = miniature_split(0)
        processor, model, _ = fit_final_model(training, {"max_depth": 1, "min_samples_split": 2, "min_samples_leaf": 1})
        wrong_schema = Dataset(("other",), ("numerical",), ((1.0,),), (0,), ("normal",))
        with self.assertRaisesRegex(ValueError, "Evaluation dataset schema"):
            evaluate_model_on_dataset(model, processor, wrong_schema)


if __name__ == "__main__":
    unittest.main()
