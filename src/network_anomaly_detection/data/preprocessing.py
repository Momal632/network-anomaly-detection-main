"""Leakage-safe median imputation and nominal category encoding."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from statistics import median
from typing import Any

from .dataset import CATEGORICAL_FEATURES, FEATURE_NAMES, MISSING_TOKENS


class FeaturePreprocessor:
    """Fit feature metadata on training rows, then reuse it unchanged at inference.

    Categories map deterministically to nonnegative integer IDs. Missing categories
    use ID 0, and previously unseen categories use -1; the model receives feature
    types separately and therefore only makes equality-versus-rest category splits.
    Numeric features are median-imputed and otherwise left unscaled.
    """

    FORMAT_VERSION = 1
    MISSING_CATEGORY_ID = 0
    UNKNOWN_CATEGORY_ID = -1
    ALL_MISSING_MEDIAN = 0.0

    def __init__(self) -> None:
        self.feature_names: tuple[str, ...] = ()
        self.feature_types: tuple[str, ...] = ()
        self.numeric_imputations: dict[str, float] = {}
        self.category_vocabularies: dict[str, tuple[str, ...]] = {}
        self._category_maps: dict[str, dict[str, int]] = {}
        self.is_fitted = False

    @staticmethod
    def _default_schema(width: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if width == len(FEATURE_NAMES):
            names = FEATURE_NAMES
        else:
            names = tuple(f"feature_{index}" for index in range(width))
        kinds = tuple("categorical" if name in CATEGORICAL_FEATURES else "numerical" for name in names)
        return tuple(names), kinds

    def fit(
        self,
        rows: Iterable[Sequence[Any]],
        feature_names: Sequence[str] | None = None,
        feature_types: Sequence[str] | None = None,
    ) -> FeaturePreprocessor:
        materialized = [tuple(row) for row in rows]
        if not materialized:
            raise ValueError("Cannot fit preprocessor on an empty row collection.")
        width = len(materialized[0])
        if width == 0 or any(len(row) != width for row in materialized):
            raise ValueError("Training rows must have one consistent, non-zero feature width.")

        defaults_names, defaults_types = self._default_schema(width)
        names = tuple(feature_names) if feature_names is not None else defaults_names
        kinds = tuple(feature_types) if feature_types is not None else defaults_types
        if len(names) != width or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != width:
            raise ValueError("Feature names must be non-empty, unique, and match the row width.")
        if len(kinds) != width or any(not isinstance(kind, str) or kind not in {"numerical", "categorical"} for kind in kinds):
            raise ValueError("Feature types must be 'numerical' or 'categorical' and match the row width.")

        imputations: dict[str, float] = {}
        vocabularies: dict[str, tuple[str, ...]] = {}
        for index, (name, kind) in enumerate(zip(names, kinds)):
            values = [row[index] for row in materialized]
            if kind == "numerical":
                observed = [self._numeric_value(value, name) for value in values if not self._is_missing(value)]
                imputations[name] = float(median(observed)) if observed else self.ALL_MISSING_MEDIAN
            else:
                observed_categories = set()
                for value in values:
                    if self._is_missing(value):
                        continue
                    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                        raise TypeError(f"Categorical feature {name!r} must contain strings or numbers.")
                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError(f"Categorical feature {name!r} contains a non-finite value.")
                    observed_categories.add(str(value))
                vocabularies[name] = tuple(sorted(observed_categories))

        self.feature_names = names
        self.feature_types = kinds
        self.numeric_imputations = imputations
        self.category_vocabularies = vocabularies
        self._category_maps = {
            name: {value: index + 1 for index, value in enumerate(vocabulary)}
            for name, vocabulary in vocabularies.items()
        }
        self.is_fitted = True
        return self

    @staticmethod
    def _is_missing(value: Any) -> bool:
        return value is None or (isinstance(value, str) and value.strip() in MISSING_TOKENS)

    @staticmethod
    def _numeric_value(value: Any, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ValueError(f"Numerical feature {name!r} contains a malformed value: {value!r}.")
        try:
            result = float(value)
        except (ValueError, OverflowError) as error:
            raise ValueError(f"Numerical feature {name!r} contains a malformed value: {value!r}.") from error
        if not math.isfinite(result):
            raise ValueError(f"Numerical feature {name!r} contains a non-finite value: {value!r}.")
        return result

    def transform(self, rows: Iterable[Sequence[Any]]) -> list[list[float | int]]:
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform().")
        transformed: list[list[float | int]] = []
        for row_number, row in enumerate(rows, start=1):
            values = tuple(row)
            if len(values) != len(self.feature_names):
                raise ValueError(
                    f"Row {row_number} has {len(values)} features; expected {len(self.feature_names)}."
                )
            result: list[float | int] = []
            for index, (name, kind) in enumerate(zip(self.feature_names, self.feature_types)):
                value = values[index]
                if kind == "numerical":
                    result.append(self.numeric_imputations[name] if self._is_missing(value) else self._numeric_value(value, name))
                elif self._is_missing(value):
                    result.append(self.MISSING_CATEGORY_ID)
                else:
                    result.append(self._category_maps[name].get(str(value), self.UNKNOWN_CATEGORY_ID))
            transformed.append(result)
        return transformed

    def fit_transform(
        self,
        rows: Iterable[Sequence[Any]],
        feature_names: Sequence[str] | None = None,
        feature_types: Sequence[str] | None = None,
    ) -> list[list[float | int]]:
        materialized = [tuple(row) for row in rows]
        self.fit(materialized, feature_names, feature_types)
        return self.transform(materialized)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize an unfitted preprocessor.")
        return {
            "format_version": self.FORMAT_VERSION,
            "feature_names": list(self.feature_names),
            "feature_types": list(self.feature_types),
            "numeric_imputations": dict(self.numeric_imputations),
            "category_vocabularies": {name: list(values) for name, values in self.category_vocabularies.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeaturePreprocessor:
        if not isinstance(data, dict) or data.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported or malformed preprocessor format version.")
        names, kinds = data.get("feature_names"), data.get("feature_types")
        imputations, vocabularies = data.get("numeric_imputations"), data.get("category_vocabularies")
        if not isinstance(names, list) or not names or not isinstance(kinds, list):
            raise ValueError("Preprocessor metadata must contain feature_names and feature_types lists.")
        if len(names) != len(kinds) or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError("Preprocessor feature names and types are inconsistent.")
        if any(not isinstance(kind, str) or kind not in {"numerical", "categorical"} for kind in kinds):
            raise ValueError("Preprocessor contains an unsupported feature type.")
        if not isinstance(imputations, dict) or not isinstance(vocabularies, dict):
            raise ValueError("Preprocessor imputation and vocabulary data must be objects.")
        expected_numeric = {name for name, kind in zip(names, kinds) if kind == "numerical"}
        expected_categories = {name for name, kind in zip(names, kinds) if kind == "categorical"}
        if set(imputations) != expected_numeric or set(vocabularies) != expected_categories:
            raise ValueError("Preprocessor learned state does not match its feature types.")

        instance = cls()
        instance.feature_names = tuple(names)
        instance.feature_types = tuple(kinds)
        for name, value in imputations.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Invalid numeric imputation value for {name!r}.")
            try:
                if not math.isfinite(float(value)):
                    raise ValueError(f"Invalid numeric imputation value for {name!r}.")
            except (OverflowError, ValueError) as error:
                raise ValueError(f"Invalid numeric imputation value for {name!r}.") from error
        instance.numeric_imputations = {name: float(value) for name, value in imputations.items()}
        clean_vocabularies: dict[str, tuple[str, ...]] = {}
        for name, values in vocabularies.items():
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise ValueError(f"Invalid category vocabulary for {name!r}.")
            if values != sorted(set(values)):
                raise ValueError(f"Category vocabulary for {name!r} must be sorted and unique.")
            clean_vocabularies[name] = tuple(values)
        instance.category_vocabularies = clean_vocabularies
        instance._category_maps = {
            name: {value: index + 1 for index, value in enumerate(values)}
            for name, values in clean_vocabularies.items()
        }
        instance.is_fitted = True
        return instance
