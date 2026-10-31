"""Tests for fitted standard-library feature transformations."""

import unittest

from src.network_anomaly_detection.data.preprocessing import FeaturePreprocessor


class PreprocessorTests(unittest.TestCase):
    names = ("bytes", "service", "protocol")
    kinds = ("numerical", "categorical", "categorical")

    def test_median_imputation_and_categorical_mapping_are_deterministic(self) -> None:
        rows = [[1, "zeta", "tcp"], [None, "alpha", "udp"], [9, "zeta", "tcp"]]
        processor = FeaturePreprocessor().fit(rows, self.names, self.kinds)
        transformed = processor.transform(rows)
        self.assertEqual(processor.numeric_imputations["bytes"], 5.0)
        self.assertEqual(transformed[1][0], 5.0)
        self.assertEqual(transformed[0][1], transformed[2][1])
        self.assertLess(transformed[1][1], transformed[0][1])
        self.assertEqual(processor.feature_types, self.kinds)
        self.assertEqual(len(transformed[0]), 3)
        self.assertEqual(transformed, FeaturePreprocessor().fit(rows, self.names, self.kinds).transform(rows))

    def test_missing_and_unknown_categories_have_stable_ids(self) -> None:
        processor = FeaturePreprocessor().fit([[1, "known", "tcp"]], self.names, self.kinds)
        encoded = processor.transform([[None, None, "unseen"]])[0]
        self.assertEqual(encoded, [1.0, processor.MISSING_CATEGORY_ID, processor.UNKNOWN_CATEGORY_ID])

    def test_transform_does_not_learn_from_validation_rows(self) -> None:
        processor = FeaturePreprocessor().fit([[2, "train", "tcp"]], self.names, self.kinds)
        encoded = processor.transform([[1000, "test-only", "icmp"]])[0]
        self.assertEqual(processor.numeric_imputations["bytes"], 2.0)
        self.assertEqual(processor.category_vocabularies["service"], ("train",))
        self.assertEqual(encoded[1], FeaturePreprocessor.UNKNOWN_CATEGORY_ID)
        self.assertEqual(encoded[2], FeaturePreprocessor.UNKNOWN_CATEGORY_ID)

    def test_all_missing_numeric_feature_uses_documented_zero_default(self) -> None:
        processor = FeaturePreprocessor().fit([[None, "svc", "tcp"], ["?", "svc", "tcp"]], self.names, self.kinds)
        self.assertEqual(processor.transform([[None, "svc", "tcp"]])[0][0], 0.0)

    def test_rejects_empty_inconsistent_and_malformed_rows(self) -> None:
        with self.assertRaises(ValueError):
            FeaturePreprocessor().fit([])
        with self.assertRaises(ValueError):
            FeaturePreprocessor().fit([[1, "a"], [1]])
        processor = FeaturePreprocessor().fit([[1, "a", "tcp"]], self.names, self.kinds)
        with self.assertRaisesRegex(ValueError, "malformed"):
            processor.transform([["bad", "a", "tcp"]])
        with self.assertRaisesRegex(ValueError, "expected 3"):
            processor.transform([[1]])

    def test_dict_round_trip_preserves_encoding(self) -> None:
        rows = [[1, "z", "tcp"], [None, "a", "udp"]]
        processor = FeaturePreprocessor().fit(rows, self.names, self.kinds)
        restored = FeaturePreprocessor.from_dict(processor.to_dict())
        self.assertEqual(restored.transform(rows), processor.transform(rows))
        with self.assertRaises(ValueError):
            FeaturePreprocessor.from_dict({"format_version": 99})


if __name__ == "__main__":
    unittest.main()
