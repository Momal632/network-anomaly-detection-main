"""Tests for the standard-library NSL-KDD reader."""

import tempfile
import unittest
from pathlib import Path

from src.network_anomaly_detection.data.dataset import FEATURE_NAMES, load_nsl_kdd


def record(label: str = "normal.") -> list[str]:
    fields = ["0"] * 41
    fields[1], fields[2], fields[3] = "tcp", "http", "SF"
    fields.extend([label, "20"])
    return fields


class DatasetLoaderTests(unittest.TestCase):
    def write_rows(self, rows: list[list[str]]) -> Path:
        temporary = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False)
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        for row in rows:
            temporary.write(",".join(row) + "\n")
        temporary.close()
        return Path(temporary.name)

    def test_loads_features_and_keeps_targets_and_attack_names_separate(self) -> None:
        path = self.write_rows([record(" normal. "), record("neptune.")])
        data = load_nsl_kdd(path)
        self.assertEqual(len(data.feature_names), 41)
        self.assertEqual(data.feature_names, FEATURE_NAMES)
        self.assertEqual(len(data.features[0]), 41)
        self.assertEqual(data.targets, (0, 1))
        self.assertEqual(data.labels, ("normal", "neptune"))
        self.assertNotIn("label", data.feature_names)
        self.assertNotIn("difficulty", data.feature_names)
        self.assertEqual(data.features[0][0], 0.0)
        self.assertEqual(data.feature_types[1:4], ("categorical",) * 3)

    def test_missing_values_are_none_and_bad_numeric_values_are_rejected(self) -> None:
        row = record()
        row[0], row[5] = "?", ""
        data = load_nsl_kdd(self.write_rows([row]))
        self.assertIsNone(data.features[0][0])
        self.assertIsNone(data.features[0][5])
        row[0] = "not-a-number"
        path = self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "duration.*line 1"):
            load_nsl_kdd(path)

    def test_malformed_width_includes_path_and_line(self) -> None:
        row = record()
        path = self.write_rows([record(), row[:-1]])
        with self.assertRaisesRegex(ValueError, "line 2: expected 43 fields, found 42"):
            load_nsl_kdd(path)

    def test_empty_file_and_empty_label_are_rejected(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as temporary:
            empty_path = Path(temporary.name)
        self.addCleanup(empty_path.unlink, missing_ok=True)
        with self.assertRaisesRegex(ValueError, "dataset is empty"):
            load_nsl_kdd(empty_path)
        bad = record("")
        with self.assertRaisesRegex(ValueError, "Empty target label"):
            load_nsl_kdd(self.write_rows([bad]))


if __name__ == "__main__":
    unittest.main()
