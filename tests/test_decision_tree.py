"""Mathematical and behavioral tests for the custom CART classifier."""

import unittest

from src.network_anomaly_detection.models.decision_tree import DecisionTreeClassifier, gini_impurity


class DecisionTreeTests(unittest.TestCase):
    def test_gini_hand_calculations(self) -> None:
        self.assertEqual(gini_impurity([5, 0]), 0.0)
        self.assertEqual(gini_impurity([2, 2]), 0.5)
        self.assertEqual(gini_impurity([]), 0.0)

    def test_numeric_tree_classifies_ordered_values_and_probabilities(self) -> None:
        X = [[0.0], [1.0], [2.0], [3.0]]
        y = [0, 0, 1, 1]
        model = DecisionTreeClassifier(max_depth=2, min_samples_split=2, min_samples_leaf=1).fit(X, y, ["x"], ["numerical"])
        self.assertEqual(model.predict(X), y)
        probabilities = model.predict_proba(X)
        for pair in probabilities:
            self.assertTrue(all(0.0 <= value <= 1.0 for value in pair))
            self.assertAlmostEqual(sum(pair), 1.0)
        self.assertEqual(model.predict([[3.0], [0.0]]), [1, 0])
        self.assertEqual(model.predict([]), [])

    def test_nominal_split_is_equality_not_numeric_threshold(self) -> None:
        X = [[1], [2], [3], [2], [1], [3]]
        y = [0, 1, 0, 1, 0, 0]
        model = DecisionTreeClassifier(max_depth=1, min_samples_split=2, min_samples_leaf=1).fit(X, y, ["service"], ["categorical"])
        self.assertIsNone(model.root.threshold)
        self.assertIn(model.root.category_value, {1, 2, 3})
        self.assertEqual(model.predict(X), y)

    def test_pure_node_depth_limit_and_minimum_leaf(self) -> None:
        pure = DecisionTreeClassifier(min_samples_split=2, min_samples_leaf=1).fit([[1], [2]], [1, 1])
        self.assertTrue(pure.root.is_leaf)
        shallow = DecisionTreeClassifier(max_depth=0, min_samples_split=2, min_samples_leaf=1).fit([[0], [1], [2], [3]], [0, 0, 1, 1])
        self.assertTrue(shallow.root.is_leaf)
        constrained = DecisionTreeClassifier(max_depth=1, min_samples_split=2, min_samples_leaf=3).fit([[0], [1], [2], [3]], [0, 0, 1, 1])
        self.assertTrue(constrained.root.is_leaf)
        self.assertEqual(constrained.predict([[0]]), [0])

    def test_tie_is_deterministic_and_no_gain_returns_leaf(self) -> None:
        model = DecisionTreeClassifier(min_samples_split=2, min_samples_leaf=1).fit([[1], [1]], [0, 1])
        self.assertTrue(model.root.is_leaf)
        self.assertEqual(model.root.prediction, 0)
        self.assertEqual(model.predict([[1]]), [0])

    def test_importance_depth_and_repeatability(self) -> None:
        X = [[0, 5], [1, 5], [2, 5], [3, 5]]
        y = [0, 0, 1, 1]
        first = DecisionTreeClassifier(min_samples_split=2, min_samples_leaf=1).fit(X, y)
        second = DecisionTreeClassifier(min_samples_split=2, min_samples_leaf=1).fit(X, y)
        self.assertEqual(first.predict(X), second.predict(X))
        self.assertEqual(first.feature_importances_, second.feature_importances_)
        self.assertEqual(len(first.feature_importances_), 2)
        self.assertAlmostEqual(sum(first.feature_importances_), 1.0)
        self.assertGreater(first.feature_importances_[0], first.feature_importances_[1])
        self.assertLessEqual(self._depth(first.root), first.max_depth)
        constant = DecisionTreeClassifier(min_samples_split=2, min_samples_leaf=1).fit([[1], [1]], [0, 1])
        self.assertEqual(constant.feature_importances_, [0.0])

    @staticmethod
    def _depth(node) -> int:
        if node.is_leaf:
            return 0
        return 1 + max(DecisionTreeTests._depth(node.left), DecisionTreeTests._depth(node.right))

    def test_invalid_training_and_prediction_rows_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            DecisionTreeClassifier().fit([], [])
        with self.assertRaisesRegex(ValueError, "counts differ"):
            DecisionTreeClassifier().fit([[1]], [])
        with self.assertRaisesRegex(ValueError, "binary integer"):
            DecisionTreeClassifier().fit([[1]], [2])
        with self.assertRaisesRegex(ValueError, "consistent"):
            DecisionTreeClassifier().fit([[1], [1, 2]], [0, 1])
        model = DecisionTreeClassifier().fit([[1]], [0])
        with self.assertRaisesRegex(ValueError, "expected 1"):
            model.predict([[1, 2]])
        with self.assertRaises(ValueError):
            DecisionTreeClassifier().fit([[float("nan")]], [0])


if __name__ == "__main__":
    unittest.main()
