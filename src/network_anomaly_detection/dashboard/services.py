"""Reusable artifact, inference, and dataset services for the dashboard."""

from __future__ import annotations

import csv
import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..config import EXPERIMENT_PATH, FINAL_METRICS_PATH, MODEL_PATH, PREPROCESSOR_PATH, TEST_DATA_PATH, TRAIN_DATA_PATH
from ..data.dataset import CATEGORICAL_FEATURES, FEATURE_NAMES, load_nsl_kdd
from ..data.preprocessing import FeaturePreprocessor
from ..evaluation.experiments import evaluate_model_on_dataset
from ..evaluation.metrics import evaluate_binary
from ..models.decision_tree import DecisionTreeClassifier
from ..utils.serialization import load_model, load_preprocessor

class ArtifactError(RuntimeError):
    """Saved artifacts are absent, malformed, or inconsistent."""


@dataclass(frozen=True)
class AppArtifacts:
    model: DecisionTreeClassifier
    preprocessor: FeaturePreprocessor
    experiment: dict[str, Any]
    metrics_record: dict[str, Any]


def _read_object(path: Path, name: str) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as source:
            value = json.load(source)
    except FileNotFoundError as error:
        raise ArtifactError(f"Missing {name} artifact: {path}. Run `python scripts/train.py` to create it.") from error
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"Could not read {name} artifact at {path}: {error}") from error
    if not isinstance(value, dict):
        raise ArtifactError(f"Malformed {name} artifact at {path}; expected a JSON object.")
    return value


def load_app_artifacts(model_path: Path = MODEL_PATH, preprocessor_path: Path = PREPROCESSOR_PATH,
                       experiment_path: Path = EXPERIMENT_PATH, metrics_path: Path = FINAL_METRICS_PATH) -> AppArtifacts:
    try:
        model, preprocessor = load_model(model_path), load_preprocessor(preprocessor_path)
    except FileNotFoundError as error:
        raise ArtifactError(f"Required model artifact is missing: {error}. Run `python scripts/train.py`.") from error
    except (ValueError, OSError) as error:
        raise ArtifactError(f"Model artifacts could not be loaded: {error}. Run `python scripts/train.py` to regenerate them.") from error
    experiment = _read_object(experiment_path, "experiment metadata")
    metrics = _read_object(metrics_path, "final metrics")
    if experiment.get("schema") != "network_anomaly_experiment_v1" or metrics.get("schema") != "network_anomaly_final_metrics_v1":
        raise ArtifactError("Unsupported experiment or metric schema. Regenerate artifacts with `python scripts/train.py`.")
    if model.feature_names != tuple(FEATURE_NAMES) or preprocessor.feature_names != tuple(FEATURE_NAMES):
        raise ArtifactError("Model/preprocessor feature names do not match the canonical NSL-KDD 41-feature schema.")
    expected_types = tuple("categorical" if name in CATEGORICAL_FEATURES else "numerical" for name in FEATURE_NAMES)
    if model.feature_types != expected_types or preprocessor.feature_types != expected_types:
        raise ArtifactError("Model/preprocessor feature types do not match the canonical NSL-KDD schema.")
    if model.feature_names != preprocessor.feature_names or model.feature_types != preprocessor.feature_types:
        raise ArtifactError("Model and preprocessor feature schemas do not match.")
    if tuple(experiment.get("feature_names", ())) != model.feature_names or tuple(experiment.get("feature_types", ())) != model.feature_types:
        raise ArtifactError("Experiment metadata feature schema does not match the saved model artifacts.")
    expected_parameters = {"max_depth": model.max_depth, "min_samples_split": model.min_samples_split,
                           "min_samples_leaf": model.min_samples_leaf, "min_impurity_decrease": model.min_impurity_decrease}
    if experiment.get("selected_parameters") != expected_parameters or metrics.get("selected_parameters") != expected_parameters:
        raise ArtifactError("Saved model configuration disagrees with experiment or metric metadata.")
    if metrics.get("model_artifact") != model_path.name or metrics.get("preprocessor_artifact") != preprocessor_path.name:
        raise ArtifactError("Metric artifact references a different model/preprocessor file.")
    expected_artifacts = experiment.get("artifacts", {})
    if expected_artifacts.get("model") != model_path.name or expected_artifacts.get("preprocessor") != preprocessor_path.name:
        raise ArtifactError("Experiment metadata references a different model/preprocessor file.")
    if metrics.get("metrics") is None or metrics.get("row_count") != experiment.get("final_test_rows"):
        raise ArtifactError("Saved test metrics are incomplete or have inconsistent row counts.")
    datasets = experiment.get("datasets", {})
    if datasets.get("training", {}).get("rows") != model.to_dict().get("sample_count"):
        raise ArtifactError("Saved model training row count does not match experiment metadata.")
    if datasets.get("test", {}).get("rows") != metrics.get("row_count"):
        raise ArtifactError("Saved metric row count does not match the official test dataset metadata.")
    if experiment.get("test_split_used_for_selection") is not False or metrics.get("evaluation_split") != "full official KDDTest+":
        raise ArtifactError("Saved evaluation metadata does not identify a leakage-free full official test evaluation.")
    if experiment.get("timestamp_utc") != metrics.get("timestamp_utc"):
        raise ArtifactError("Experiment and final metric timestamps do not match; regenerate artifacts with `python scripts/train.py`.")
    return AppArtifacts(model, preprocessor, experiment, metrics)


def predict_rows(artifacts: AppArtifacts, rows: Sequence[Sequence[Any]]) -> tuple[list[dict[str, Any]], bool]:
    encoded = artifacts.preprocessor.transform(rows)
    predictions = artifacts.model.predict(encoded)
    probabilities = artifacts.model.predict_proba(encoded)
    if not (len(rows) == len(predictions) == len(probabilities)):
        raise RuntimeError("Prediction output length did not match input rows.")
    results = []
    unseen = False
    for index, (row, prediction, pair) in enumerate(zip(rows, predictions, probabilities), start=1):
        if prediction not in (0, 1) or len(pair) != 2 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in pair) or abs(sum(pair) - 1) > 1e-9:
            raise RuntimeError(f"Model returned an invalid prediction or probability pair for row {index}.")
        for name in artifacts.preprocessor.category_vocabularies:
            value = row[artifacts.preprocessor.feature_names.index(name)]
            if value is not None and str(value) not in artifacts.preprocessor.category_vocabularies[name]:
                unseen = True
        results.append({"Input row": index, "Predicted class": prediction,
                        "Prediction": "Attack" if prediction else "Normal",
                        "Normal probability": pair[0], "Attack probability": pair[1],
                        "Probability meaning": "Fraction of training classes in the reached tree leaf"})
    return results, unseen


def prediction_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    attacks = sum(row["Predicted class"] == 1 for row in results)
    total = len(results)
    return {"records": total, "normal": total - attacks, "attack": attacks,
            "attack_percentage": attacks * 100 / total if total else None}


def prediction_csv(results: Sequence[dict[str, Any]], experiment_id: str) -> str:
    output = io.StringIO(newline="")
    fields = ["Input row", "Predicted class", "Prediction", "Normal probability", "Attack probability", "Probability meaning", "Experiment timestamp"]
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\r\n")
    writer.writeheader()
    for result in results:
        writer.writerow({**result, "Experiment timestamp": experiment_id})
    return output.getvalue()


def sample_feature_csv(rows: int = 5) -> str:
    dataset = load_nsl_kdd(TRAIN_DATA_PATH)
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\r\n")
    writer.writerow(FEATURE_NAMES)
    for row in dataset.features[:rows]:
        writer.writerow(["" if value is None else value for value in row])
    return output.getvalue()


def recalculate_official_test(artifacts: AppArtifacts) -> dict[str, Any]:
    dataset = load_nsl_kdd(TEST_DATA_PATH)
    started = time.perf_counter()
    result = evaluate_model_on_dataset(artifacts.model, artifacts.preprocessor, dataset)
    elapsed = time.perf_counter() - started
    recorded = artifacts.metrics_record["metrics"]
    comparison = {key: {"recorded": recorded.get(key), "recalculated": result["metrics"].get(key)}
                  for key in ("accuracy", "precision", "recall", "f1", "specificity", "balanced_accuracy", "false_positive_rate", "false_negative_rate")}
    comparison["roc_auc"] = {"recorded": recorded.get("roc", {}).get("auc"), "recalculated": result["metrics"].get("roc", {}).get("auc")}
    return {"rows": result["row_count"], "elapsed_seconds": elapsed, "comparison": comparison,
            "matches": recorded == result["metrics"] and result["row_count"] == artifacts.metrics_record["row_count"]}
