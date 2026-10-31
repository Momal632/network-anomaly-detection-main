"""Versioned JSON persistence for the custom tree and fitted preprocessor."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from ..data.preprocessing import FeaturePreprocessor
from ..models.decision_tree import DecisionTreeClassifier


def _write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = temporary.name
            json.dump(payload, temporary, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
    except (OSError, TypeError, ValueError):
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
        raise
    return destination


def _read_json(path: str | Path, artifact_name: str) -> dict[str, Any]:
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {artifact_name} JSON from {source}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Malformed {artifact_name} file at {source}: expected a JSON object.")
    return data


def save_json_artifact(data: dict[str, Any], path: str | Path) -> Path:
    """Atomically write a JSON-serializable experiment or metric dictionary."""
    if not isinstance(data, dict):
        raise TypeError("JSON artifact must be a dictionary.")
    return _write_json(path, data)


def save_model(model: DecisionTreeClassifier, path: str | Path) -> Path:
    """Atomically save a fitted decision tree as versioned JSON."""
    if not isinstance(model, DecisionTreeClassifier):
        raise TypeError("model must be a DecisionTreeClassifier.")
    return _write_json(path, model.to_dict())


def load_model(path: str | Path) -> DecisionTreeClassifier:
    """Load and validate a JSON decision tree; no object deserialization is used."""
    return DecisionTreeClassifier.from_dict(_read_json(path, "decision tree"))


def save_preprocessor(preprocessor: FeaturePreprocessor, path: str | Path) -> Path:
    """Atomically save a fitted preprocessor as versioned JSON."""
    if not isinstance(preprocessor, FeaturePreprocessor):
        raise TypeError("preprocessor must be a FeaturePreprocessor.")
    return _write_json(path, preprocessor.to_dict())


def load_preprocessor(path: str | Path) -> FeaturePreprocessor:
    """Load and validate JSON preprocessing metadata."""
    return FeaturePreprocessor.from_dict(_read_json(path, "preprocessor"))
