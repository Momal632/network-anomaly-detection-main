"""Tests for feature upload parsing and application inference services."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.network_anomaly_detection.config import PROJECT_ROOT, MODEL_PATH, PREPROCESSOR_PATH, EXPERIMENT_PATH, FINAL_METRICS_PATH
from src.network_anomaly_detection.dashboard.services import (
    AppArtifacts, ArtifactError, load_app_artifacts, prediction_csv, prediction_summary,
    predict_rows, sample_feature_csv,
)
from src.network_anomaly_detection.dashboard.uploads import UploadValidationError, parse_feature_csv
from src.network_anomaly_detection.data.dataset import FEATURE_NAMES, load_nsl_kdd
from src.network_anomaly_detection.data.preprocessing import FeaturePreprocessor
from src.network_anomaly_detection.models.decision_tree import DecisionTreeClassifier


def sample_row():
    return ["0" if name not in {"protocol_type", "service", "flag"} else {"protocol_type": "tcp", "service": "http", "flag": "SF"}[name] for name in FEATURE_NAMES]


def fitted_pair():
    row = sample_row()
    features = [None if value == "" else (value if name in {"protocol_type", "service", "flag"} else float(value)) for name, value in zip(FEATURE_NAMES, row)]
    preprocessor = FeaturePreprocessor().fit([features, features], FEATURE_NAMES)
    model = DecisionTreeClassifier(max_depth=1).fit(preprocessor.transform([features, features]), [0, 1], FEATURE_NAMES, preprocessor.feature_types)
    return AppArtifacts(model, preprocessor, {"timestamp_utc": "test"}, {"metrics": {}, "row_count": 0})


class UploadTests(unittest.TestCase):
    def test_headered_and_headerless(self):
        row = sample_row()
        rows, headed = parse_feature_csv(",".join(FEATURE_NAMES) + "\n" + ",".join(row))
        self.assertTrue(headed)
        self.assertEqual(len(rows[0]), 41)
        rows, headed = parse_feature_csv(",".join(row))
        self.assertFalse(headed)
        self.assertEqual(rows[0][0], 0.0)

    def test_reorders_complete_schema(self):
        row = sample_row()
        reverse_names, reverse_values = list(reversed(FEATURE_NAMES)), list(reversed(row))
        rows, headed = parse_feature_csv(",".join(reverse_names) + "\n" + ",".join(reverse_values))
        self.assertTrue(headed)
        self.assertEqual(rows[0][0], 0.0)

    def test_rejects_wrong_width_headers_and_bad_numeric(self):
        with self.assertRaisesRegex(UploadValidationError, "41 feature columns"):
            parse_feature_csv("a,b,c")
        duplicate = list(FEATURE_NAMES)
        duplicate[-1] = duplicate[0]
        with self.assertRaises(UploadValidationError):
            parse_feature_csv(",".join(duplicate) + "\n" + ",".join(sample_row()))
        missing = list(FEATURE_NAMES[:-1])
        with self.assertRaisesRegex(UploadValidationError, "missing"):
            parse_feature_csv(",".join(missing))
        row = sample_row()
        row[0] = "nope"
        with self.assertRaisesRegex(UploadValidationError, "Row 1.*duration"):
            parse_feature_csv(",".join(row))
        row = sample_row() + ["extra"]
        with self.assertRaises(UploadValidationError):
            parse_feature_csv(",".join(row))

    def test_missing_values_and_label_difficulty_rejected(self):
        row = sample_row()
        row[0], row[1] = "?", ""
        parsed, _ = parse_feature_csv(",".join(row))
        self.assertIsNone(parsed[0][0])
        self.assertIsNone(parsed[0][1])
        with self.assertRaisesRegex(UploadValidationError, "label and difficulty"):
            parse_feature_csv(",".join(list(FEATURE_NAMES) + ["label", "difficulty"]))


class ServiceTests(unittest.TestCase):
    def test_predictions_probability_order_csv_and_sample(self):
        artifacts = fitted_pair()
        rows = [[float(value) if name not in {"protocol_type", "service", "flag"} else value for name, value in zip(FEATURE_NAMES, sample_row())] for _ in range(2)]
        rows[0][0] = None
        rows[0][1] = None
        results, unseen = predict_rows(artifacts, rows)
        self.assertFalse(unseen)
        self.assertEqual([result["Input row"] for result in results], [1, 2])
        for result in results:
            self.assertIn(result["Predicted class"], (0, 1))
            self.assertAlmostEqual(result["Normal probability"] + result["Attack probability"], 1.0)
        self.assertEqual(prediction_summary(results)["records"], 2)
        downloaded = list(csv.DictReader(io.StringIO(prediction_csv(results, "test-run"))))
        self.assertEqual(len(downloaded), 2)
        self.assertIn("Attack probability", downloaded[0])
        sample = list(csv.reader(io.StringIO(sample_feature_csv(2))))
        self.assertEqual(len(sample[0]), 41)
        self.assertEqual(sample[0], list(FEATURE_NAMES))
        self.assertNotIn("label", sample[0])
        self.assertNotIn("difficulty", sample[0])

    def test_unseen_categories_follow_saved_unknown_policy(self):
        artifacts = fitted_pair()
        row = [float(value) if name not in {"protocol_type", "service", "flag"} else value for name, value in zip(FEATURE_NAMES, sample_row())]
        row[1] = "new-protocol"
        _, unseen = predict_rows(artifacts, [row])
        self.assertTrue(unseen)

    def test_actual_artifacts_and_missing_artifact_error(self):
        artifacts = load_app_artifacts(MODEL_PATH, PREPROCESSOR_PATH, EXPERIMENT_PATH, FINAL_METRICS_PATH)
        data = load_nsl_kdd(Path("data/raw/KDDTrain+.txt"))
        result, _ = predict_rows(artifacts, data.features[:2])
        self.assertEqual(len(result), 2)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            with self.assertRaisesRegex(ArtifactError, "python scripts/train.py"):
                load_app_artifacts(Path(directory) / "missing.json", PREPROCESSOR_PATH, EXPERIMENT_PATH, FINAL_METRICS_PATH)

    def test_official_recalculation_uses_full_test_set_and_saved_pair(self):
        from src.network_anomaly_detection.dashboard.services import recalculate_official_test
        artifacts = load_app_artifacts(MODEL_PATH, PREPROCESSOR_PATH, EXPERIMENT_PATH, FINAL_METRICS_PATH)
        result = recalculate_official_test(artifacts)
        self.assertEqual(result["rows"], artifacts.metrics_record["row_count"])
        self.assertTrue(result["matches"])

    def test_mismatched_metadata_rejected(self):
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            changed = Path(directory) / "experiment.json"
            payload = json.loads(EXPERIMENT_PATH.read_text(encoding="utf-8"))
            payload["selected_parameters"]["max_depth"] = 9
            changed.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ArtifactError, "configuration"):
                load_app_artifacts(MODEL_PATH, PREPROCESSOR_PATH, changed, FINAL_METRICS_PATH)


if __name__ == "__main__":
    unittest.main()
