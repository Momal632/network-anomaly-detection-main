"""A small binary CART classifier using only Python's standard library."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def gini_impurity(class_counts: Iterable[int] | Mapping[Any, int]) -> float:
    """Return Gini impurity; empty counts have impurity zero by convention."""
    counts = list(class_counts.values()) if isinstance(class_counts, Mapping) else list(class_counts)
    if any(count < 0 for count in counts):
        raise ValueError("Class counts cannot be negative.")
    total = sum(counts)
    if total == 0:
        return 0.0
    return 1.0 - sum((count / total) ** 2 for count in counts)


@dataclass
class TreeNode:
    """One leaf or one binary feature test in the fitted tree."""

    prediction: int
    counts: tuple[int, int]
    feature_index: int | None = None
    threshold: float | None = None
    category_value: int | str | float | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None

    @property
    def is_leaf(self) -> bool:
        return self.feature_index is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction,
            "counts": list(self.counts),
            "feature_index": self.feature_index,
            "threshold": self.threshold,
            "category_value": self.category_value,
            "left": self.left.to_dict() if self.left else None,
            "right": self.right.to_dict() if self.right else None,
        }

    @classmethod
    def from_dict(
        cls, data: Any, feature_types: Sequence[str], depth: int, max_depth: int
    ) -> TreeNode:
        if not isinstance(data, dict):
            raise ValueError("Tree node must be a JSON object.")
        prediction, counts = data.get("prediction"), data.get("counts")
        if type(prediction) is not int or prediction not in (0, 1) or not isinstance(counts, list) or len(counts) != 2:
            raise ValueError("Tree node has an invalid prediction or class-count pair.")
        if any(type(count) is not int or count < 0 for count in counts) or sum(counts) == 0:
            raise ValueError("Tree node class counts must be nonnegative integers with a positive total.")
        feature_index = data.get("feature_index")
        left_data, right_data = data.get("left"), data.get("right")
        if feature_index is None:
            if any(value is not None for value in (data.get("threshold"), data.get("category_value"), left_data, right_data)):
                raise ValueError("Leaf node cannot contain a split or children.")
            return cls(prediction, tuple(counts))
        if depth >= max_depth:
            raise ValueError("Tree structure exceeds its configured maximum depth.")
        if type(feature_index) is not int or not 0 <= feature_index < len(feature_types):
            raise ValueError("Tree node references an invalid feature index.")
        if left_data is None or right_data is None:
            raise ValueError("Split node must have both children.")
        threshold, category = data.get("threshold"), data.get("category_value")
        if (threshold is None) == (category is None):
            raise ValueError("Split node must define exactly one numerical or categorical condition.")
        if threshold is not None and not _finite_number(threshold):
            raise ValueError("Split threshold must be finite numeric data.")
        if category is not None and (not isinstance(category, (str, int, float)) or isinstance(category, bool)):
            raise ValueError("Categorical split value must be a JSON scalar.")
        if (feature_types[feature_index] == "numerical") != (threshold is not None):
            raise ValueError("Tree split condition does not match the feature's declared type.")
        left = cls.from_dict(left_data, feature_types, depth + 1, max_depth)
        right = cls.from_dict(right_data, feature_types, depth + 1, max_depth)
        if any(left.counts[index] + right.counts[index] != counts[index] for index in (0, 1)):
            raise ValueError("Child class counts do not sum to the parent class counts.")
        return cls(prediction, tuple(counts), feature_index, float(threshold) if threshold is not None else None,
                   category, left, right)


class DecisionTreeClassifier:
    """CART-style binary tree with Gini splits and explicit nominal features.

    Numeric splits use ``value <= threshold``. Categorical splits use
    ``value == category_value`` versus every other category; encoded category IDs
    are never compared by magnitude. A leaf's probability pair is its observed
    ``[normal, attack]`` class proportions and is not calibrated risk.
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        max_depth: int = 8,
        min_samples_split: int = 4,
        min_samples_leaf: int = 2,
        min_impurity_decrease: float = 0.0,
    ) -> None:
        if type(max_depth) is not int or max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer.")
        if type(min_samples_split) is not int or min_samples_split < 2:
            raise ValueError("min_samples_split must be an integer of at least 2.")
        if type(min_samples_leaf) is not int or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer.")
        if isinstance(min_impurity_decrease, bool) or not isinstance(min_impurity_decrease, (int, float)) or not math.isfinite(min_impurity_decrease) or min_impurity_decrease < 0:
            raise ValueError("min_impurity_decrease must be a finite nonnegative number.")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = float(min_impurity_decrease)
        self.feature_names: tuple[str, ...] = ()
        self.feature_types: tuple[str, ...] = ()
        self.root: TreeNode | None = None
        self._importance: list[float] = []
        self._sample_count = 0
        self._training_rows: list[tuple[Any, ...]] = []
        self._training_targets: list[int] = []

    @property
    def is_fitted(self) -> bool:
        return self.root is not None

    def fit(
        self,
        X: Iterable[Sequence[Any]],
        y: Iterable[int],
        feature_names: Sequence[str] | None = None,
        feature_types: Sequence[str] | None = None,
    ) -> DecisionTreeClassifier:
        rows = [tuple(row) for row in X]
        targets = list(y)
        if not rows:
            raise ValueError("Cannot fit decision tree on empty training data.")
        width = len(rows[0])
        if width == 0 or any(len(row) != width for row in rows):
            raise ValueError("Training feature rows must have one consistent, non-zero width.")
        if len(targets) != len(rows):
            raise ValueError(f"Feature and target counts differ ({len(rows)} != {len(targets)}).")
        if any(type(target) is not int or target not in (0, 1) for target in targets):
            raise ValueError("Targets must use binary integer labels 0 (normal) and 1 (attack).")
        names = tuple(feature_names) if feature_names is not None else tuple(f"feature_{i}" for i in range(width))
        kinds = tuple(feature_types) if feature_types is not None else ("numerical",) * width
        if len(names) != width or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != width:
            raise ValueError("Feature names must be non-empty, unique, and match the feature width.")
        if len(kinds) != width or any(not isinstance(kind, str) or kind not in {"numerical", "categorical"} for kind in kinds):
            raise ValueError("Feature types must be 'numerical' or 'categorical' and match the feature width.")
        for feature_index, kind in enumerate(kinds):
            for row_number, row in enumerate(rows, start=1):
                value = row[feature_index]
                if kind == "numerical":
                    if not _finite_number(value):
                        raise ValueError(f"Numerical feature {names[feature_index]!r} has invalid value {value!r} in row {row_number}.")
                elif value is None or not isinstance(value, (str, int, float)) or isinstance(value, bool) or (isinstance(value, float) and not math.isfinite(value)):
                    raise ValueError(f"Categorical feature {names[feature_index]!r} has invalid value {value!r} in row {row_number}.")

        self.feature_names, self.feature_types = names, kinds
        self._sample_count = len(rows)
        self._importance = [0.0] * width
        self._training_rows, self._training_targets = rows, targets
        root_indices = list(range(len(rows)))
        numeric_orders = {
            index: sorted(root_indices, key=lambda row_index: rows[row_index][index])
            for index, kind in enumerate(kinds) if kind == "numerical"
        }
        self.root = self._build(root_indices, numeric_orders, depth=0)
        total_importance = sum(self._importance)
        if total_importance > 0:
            self._importance = [value / total_importance for value in self._importance]
        return self

    @staticmethod
    def _leaf(targets: Sequence[int]) -> TreeNode:
        counts = Counter(targets)
        count_pair = (counts.get(0, 0), counts.get(1, 0))
        # In a tie, choosing normal (0) is deterministic and avoids optimistic attack calls.
        prediction = 1 if count_pair[1] > count_pair[0] else 0
        return TreeNode(prediction, count_pair)

    @staticmethod
    def _weighted_impurity(left_counts: tuple[int, int], right_counts: tuple[int, int], total: int) -> float:
        left_size, right_size = sum(left_counts), sum(right_counts)
        return (left_size * gini_impurity(left_counts) + right_size * gini_impurity(right_counts)) / total

    def _best_split(
        self, indices: list[int], numeric_orders: dict[int, list[int]]
    ) -> tuple[int, str, Any, float] | None:
        total = len(indices)
        parent_counts = [0, 0]
        for row_index in indices:
            parent_counts[self._training_targets[row_index]] += 1
        parent_counts = (parent_counts[0], parent_counts[1])
        parent_impurity = gini_impurity(parent_counts)
        best: tuple[int, str, Any, float] | None = None
        best_gain = -1.0

        for feature_index, kind in enumerate(self.feature_types):
            if kind == "numerical":
                ordered = numeric_orders[feature_index]
                left_counts = [0, 0]
                for position, row_index in enumerate(ordered[:-1], start=1):
                    value = self._training_rows[row_index][feature_index]
                    target = self._training_targets[row_index]
                    left_counts[target] += 1
                    next_value = self._training_rows[ordered[position]][feature_index]
                    if value == next_value or position < self.min_samples_leaf or total - position < self.min_samples_leaf:
                        continue
                    right_counts = [parent_counts[0] - left_counts[0], parent_counts[1] - left_counts[1]]
                    child_impurity = self._weighted_impurity(tuple(left_counts), tuple(right_counts), total)
                    gain = parent_impurity - child_impurity
                    if gain > best_gain:
                        best_gain = gain
                        lower, upper = float(value), float(next_value)
                        threshold = lower / 2.0 + upper / 2.0
                        # Adjacent floating-point values may have no representable midpoint.
                        # The lower value still gives the exact same nonempty partition.
                        if not lower <= threshold < upper:
                            threshold = lower
                        best = (feature_index, "numerical", threshold, gain)
            else:
                grouped: dict[Any, list[int]] = {}
                for row_index in indices:
                    category = self._training_rows[row_index][feature_index]
                    target = self._training_targets[row_index]
                    counts = grouped.setdefault(category, [0, 0])
                    counts[target] += 1
                for category in sorted(grouped, key=lambda item: (type(item).__name__, str(item))):
                    left_counts = grouped[category]
                    left_size = sum(left_counts)
                    right_counts = [parent_counts[0] - left_counts[0], parent_counts[1] - left_counts[1]]
                    right_size = total - left_size
                    if left_size < self.min_samples_leaf or right_size < self.min_samples_leaf:
                        continue
                    child_impurity = self._weighted_impurity(tuple(left_counts), tuple(right_counts), total)
                    gain = parent_impurity - child_impurity
                    if gain > best_gain:
                        best_gain = gain
                        best = (feature_index, "categorical", category, gain)
        return best

    def _build(self, indices: list[int], numeric_orders: dict[int, list[int]], depth: int) -> TreeNode:
        targets = [self._training_targets[index] for index in indices]
        leaf = self._leaf(targets)
        if (depth >= self.max_depth or len(targets) < self.min_samples_split
                or leaf.counts[0] == 0 or leaf.counts[1] == 0):
            return leaf
        candidate = self._best_split(indices, numeric_orders)
        if candidate is None:
            return leaf
        feature_index, split_kind, split_value, gain = candidate
        if gain <= 0.0 or gain < self.min_impurity_decrease:
            return leaf

        if split_kind == "numerical":
            goes_left = lambda row_index: self._training_rows[row_index][feature_index] <= split_value
        else:
            goes_left = lambda row_index: self._training_rows[row_index][feature_index] == split_value
        left_indices, right_indices = [], []
        for row_index in indices:
            (left_indices if goes_left(row_index) else right_indices).append(row_index)
        # Candidate validation guarantees nonempty, adequately sized children.
        if not left_indices or not right_indices:
            return leaf
        left_members = set(left_indices)
        left_orders: dict[int, list[int]] = {}
        right_orders: dict[int, list[int]] = {}
        for numeric_index, order in numeric_orders.items():
            left_order, right_order = [], []
            for row_index in order:
                (left_order if row_index in left_members else right_order).append(row_index)
            left_orders[numeric_index] = left_order
            right_orders[numeric_index] = right_order
        self._importance[feature_index] += (len(indices) / self._sample_count) * gain
        left = self._build(left_indices, left_orders, depth + 1)
        right = self._build(right_indices, right_orders, depth + 1)
        return TreeNode(leaf.prediction, leaf.counts, feature_index,
                        float(split_value) if split_kind == "numerical" else None,
                        split_value if split_kind == "categorical" else None, left, right)

    def _leaf_for(self, row: Sequence[Any], max_depth: int | None = None) -> TreeNode:
        if self.root is None:
            raise RuntimeError("Decision tree must be fitted before prediction.")
        if len(row) != len(self.feature_names):
            raise ValueError(f"Prediction row has {len(row)} features; expected {len(self.feature_names)}.")
        for index, (value, kind) in enumerate(zip(row, self.feature_types)):
            if kind == "numerical":
                if not _finite_number(value):
                    raise ValueError(f"Invalid numerical prediction value {value!r} for {self.feature_names[index]!r}.")
            elif value is None or not isinstance(value, (str, int, float)) or isinstance(value, bool) or (isinstance(value, float) and not math.isfinite(value)):
                raise ValueError(f"Invalid categorical prediction value {value!r} for {self.feature_names[index]!r}.")
        node = self.root
        depth = 0
        while not node.is_leaf and (max_depth is None or depth < max_depth):
            index = node.feature_index
            assert index is not None and node.left is not None and node.right is not None
            value = row[index]
            if self.feature_types[index] == "numerical":
                node = node.left if value <= node.threshold else node.right  # type: ignore[operator]
            else:
                node = node.left if value == node.category_value else node.right
            depth += 1
        return node

    def predict(self, X: Iterable[Sequence[Any]], max_depth: int | None = None) -> list[int]:
        if self.root is None:
            raise RuntimeError("Decision tree must be fitted before prediction.")
        if max_depth is not None and (type(max_depth) is not int or max_depth < 0):
            raise ValueError("max_depth override must be a nonnegative integer.")
        return [self._leaf_for(row, max_depth).prediction for row in X]

    def predict_proba(self, X: Iterable[Sequence[Any]], max_depth: int | None = None) -> list[list[float]]:
        if self.root is None:
            raise RuntimeError("Decision tree must be fitted before prediction.")
        if max_depth is not None and (type(max_depth) is not int or max_depth < 0):
            raise ValueError("max_depth override must be a nonnegative integer.")
        results = []
        for row in X:
            counts = self._leaf_for(row, max_depth).counts
            total = sum(counts)
            results.append([counts[0] / total, counts[1] / total])
        return results

    @property
    def feature_importances_(self) -> list[float]:
        """Normalized split gains; diagnostic only and not causal attribution."""
        if self.root is None:
            raise RuntimeError("Decision tree must be fitted before reading importance.")
        return list(self._importance)

    def to_dict(self) -> dict[str, Any]:
        if self.root is None:
            raise RuntimeError("Cannot serialize an unfitted decision tree.")
        return {
            "format_version": self.FORMAT_VERSION,
            "configuration": {
                "max_depth": self.max_depth,
                "min_samples_split": self.min_samples_split,
                "min_samples_leaf": self.min_samples_leaf,
                "min_impurity_decrease": self.min_impurity_decrease,
            },
            "feature_names": list(self.feature_names),
            "feature_types": list(self.feature_types),
            "sample_count": self._sample_count,
            "root": self.root.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Any) -> DecisionTreeClassifier:
        if not isinstance(data, dict) or data.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported or malformed decision-tree format version.")
        configuration = data.get("configuration")
        names, kinds, sample_count = data.get("feature_names"), data.get("feature_types"), data.get("sample_count")
        if not isinstance(configuration, dict) or not isinstance(names, list) or not names or not isinstance(kinds, list):
            raise ValueError("Decision-tree metadata is incomplete.")
        if len(names) != len(kinds) or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError("Decision-tree feature metadata is inconsistent.")
        if any(not isinstance(kind, str) or kind not in {"numerical", "categorical"} for kind in kinds):
            raise ValueError("Decision-tree feature types are invalid.")
        if type(sample_count) is not int or sample_count <= 0:
            raise ValueError("Decision-tree sample_count must be a positive integer.")
        try:
            instance = cls(**configuration)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid decision-tree configuration: {error}") from error
        instance.feature_names, instance.feature_types = tuple(names), tuple(kinds)
        instance._sample_count = sample_count
        instance.root = TreeNode.from_dict(data.get("root"), instance.feature_types, 0, instance.max_depth)
        if sum(instance.root.counts) != sample_count:
            raise ValueError("Root class counts do not match saved sample_count.")
        instance._importance = [0.0] * len(names)
        instance._restore_importance(instance.root)
        importance_total = sum(instance._importance)
        if importance_total > 0:
            instance._importance = [value / importance_total for value in instance._importance]
        return instance

    def _restore_importance(self, node: TreeNode) -> None:
        if node.is_leaf:
            return
        assert node.feature_index is not None and node.left is not None and node.right is not None
        node_impurity = gini_impurity(node.counts)
        child_impurity = self._weighted_impurity(node.left.counts, node.right.counts, sum(node.counts))
        self._importance[node.feature_index] += (sum(node.counts) / self._sample_count) * max(0.0, node_impurity - child_impurity)
        self._restore_importance(node.left)
        self._restore_importance(node.right)
