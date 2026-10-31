"""Tests for JSON artifact persistence and malformed-file handling."""

import json
import tempfile
import unittest
from pathlib import Path

from src.network_anomaly_detection.data.preprocessing import FeaturePreprocessor
from src.network_anomaly_detection.models.decision_tree import DecisionTreeClassifier
from src.network_anomaly_detection.utils.serialization import (
    load_model, load_preprocessor, save_model, save_preprocessor,
)


class SerializationTests(unittest.TestCase):
    def test_tree_round_trip_preserves_predictions_probabilities_and_importance(self) -> None:
        X, y = [[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1]
        model = DecisionTreeClassifier(min_samples_split=2, min_samples_leaf=1).fit(X, y, ["bytes"], ["numerical"])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            destination = Path(directory) / "tree.json"
            save_model(model, destination)
            restored = load_model(destination)
            self.assertEqual(restored.predict(X), model.predict(X))
            self.assertEqual(restored.predict_proba(X), model.predict_proba(X))
            self.assertEqual(restored.feature_importances_, model.feature_importances_)

    def test_preprocessor_round_trip_preserves_values(self) -> None:
        rows = [[1, "http"], [None, "ftp"]]
        processor = FeaturePreprocessor().fit(rows, ["bytes", "service"], ["numerical", "categorical"])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            destination = Path(directory) / "nested" / "features.json"
            save_preprocessor(processor, destination)
            restored = load_preprocessor(destination)
            self.assertEqual(restored.transform(rows), processor.transform(rows))

    def test_malformed_json_and_invalid_tree_schema_are_reported(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            path = Path(directory) / "bad.json"
            path.write_text("{bad", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Could not read decision tree JSON"):
                load_model(path)
            path.write_text(json.dumps({"format_version": 999}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "format version"):
                load_model(path)


if __name__ == "__main__":
    unittest.main()
