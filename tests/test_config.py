"""Tests for stable project configuration paths."""

import unittest
from pathlib import Path

from src.network_anomaly_detection import config


class ProjectConfigTests(unittest.TestCase):
    def test_project_root_is_derived_from_package_location(self) -> None:
        expected_root = Path(config.__file__).resolve().parents[2]
        self.assertEqual(config.PROJECT_ROOT, expected_root)
        self.assertTrue((config.PROJECT_ROOT / "app.py").is_file())

    def test_data_paths_are_inside_project_data_directories(self) -> None:
        self.assertEqual(config.DATA_DIR, config.PROJECT_ROOT / "data")
        self.assertEqual(config.RAW_DATA_DIR.parent, config.DATA_DIR)
        self.assertEqual(config.TRAIN_DATA_PATH.parent, config.RAW_DATA_DIR)
        self.assertEqual(config.TEST_DATA_PATH.parent, config.RAW_DATA_DIR)
        self.assertEqual(config.TRAIN_DATA_PATH.name, "KDDTrain+.txt")
        self.assertEqual(config.TEST_DATA_PATH.name, "KDDTest+.txt")

    def test_generated_paths_are_separate_from_raw_data(self) -> None:
        self.assertEqual(config.ARTIFACTS_DIR, config.PROJECT_ROOT / "artifacts")
        self.assertEqual(config.MODEL_ARTIFACTS_DIR.parent, config.ARTIFACTS_DIR)
        self.assertEqual(config.PREPROCESSING_ARTIFACTS_DIR.parent, config.ARTIFACTS_DIR)
        self.assertEqual(config.METRICS_ARTIFACTS_DIR.parent, config.ARTIFACTS_DIR)
        self.assertEqual(config.OUTPUTS_DIR, config.PROJECT_ROOT / "outputs")
        self.assertNotEqual(config.ARTIFACTS_DIR, config.RAW_DATA_DIR)


if __name__ == "__main__":
    unittest.main()
