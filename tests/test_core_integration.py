"""A small end-to-end data, preprocessing, tree and persistence workflow."""

import tempfile
import unittest
from pathlib import Path

from src.network_anomaly_detection.data.dataset import FEATURE_NAMES, load_nsl_kdd
from src.network_anomaly_detection.data.preprocessing import FeaturePreprocessor
from src.network_anomaly_detection.models.decision_tree import DecisionTreeClassifier
from src.network_anomaly_detection.utils.serialization import (
    load_model, load_preprocessor, save_model, save_preprocessor,
)


def benchmark_row(duration: str, service: str, label: str) -> str:
    fields = ["0"] * 41
    fields[0], fields[1], fields[2], fields[3] = duration, "tcp", service, "SF"
    return ",".join(fields + [label, "1"])


class CoreIntegrationTests(unittest.TestCase):
    def test_load_transform_train_predict_and_reload(self) -> None:
        contents = "\n".join([
            benchmark_row("0", "http", "normal."),
            benchmark_row("1", "http", "normal."),
            benchmark_row("9", "private", "neptune."),
            benchmark_row("10", "private", "neptune."),
        ]) + "\n"
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory)
            data_path = root / "mini.txt"
            data_path.write_text(contents, encoding="utf-8")
            dataset = load_nsl_kdd(data_path)
            processor = FeaturePreprocessor().fit(dataset.features, dataset.feature_names, dataset.feature_types)
            matrix = processor.transform(dataset.features)
            tree = DecisionTreeClassifier(max_depth=2, min_samples_split=2, min_samples_leaf=1).fit(
                matrix, dataset.targets, processor.feature_names, processor.feature_types
            )
            model_path, processor_path = root / "model.json", root / "processor.json"
            save_model(tree, model_path)
            save_preprocessor(processor, processor_path)
            loaded_tree, loaded_processor = load_model(model_path), load_preprocessor(processor_path)
            reencoded = loaded_processor.transform(dataset.features)
            self.assertEqual(loaded_tree.predict(reencoded), list(dataset.targets))
            for normal_probability, attack_probability in loaded_tree.predict_proba(reencoded):
                self.assertAlmostEqual(normal_probability + attack_probability, 1.0)
            self.assertEqual(loaded_tree.predict_proba(reencoded), tree.predict_proba(matrix))
            self.assertEqual(len(FEATURE_NAMES), len(dataset.features[0]))


if __name__ == "__main__":
    unittest.main()
