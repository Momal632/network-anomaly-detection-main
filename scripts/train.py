"""Run validation-based tree-depth selection and full official test evaluation."""

from __future__ import annotations

import argparse
import hashlib
import platform
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.network_anomaly_detection.config import (
    ANALYSIS_PATH, CANDIDATE_DEPTHS, EXPERIMENT_PATH, FINAL_METRICS_PATH,
    METRICS_ARTIFACTS_DIR, MIN_IMPURITY_DECREASE, MIN_SAMPLES_LEAF,
    MIN_SAMPLES_SPLIT, MODEL_PATH, PLOTS_DIR, PREPROCESSOR_PATH,
    TEST_DATA_PATH, TRAIN_DATA_PATH, VALIDATION_FRACTION, SEED,
)
from src.network_anomaly_detection.data.dataset import Dataset, load_nsl_kdd
from src.network_anomaly_detection.evaluation.experiments import (
    evaluate_model_on_dataset, fit_final_model, select_tree_depth, stratified_split_indices,
)
from src.network_anomaly_detection.utils.serialization import save_json_artifact, save_model, save_preprocessor
from src.network_anomaly_detection.visualization.eda import summarize_dataset
from src.network_anomaly_detection.visualization.plots import save_dataset_plots, save_evaluation_plots


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_analysis(candidates: list[dict[str, Any]], baseline: dict[str, Any], selected_depth: int, path: Path) -> None:
    lines = [
        "# Tree complexity analysis (internal training and validation only)", "",
        "The official test split was not used to choose depth. Scores below come from the stratified split of KDDTrain+.",
        "Each candidate uses one shared nested tree fit to the deepest candidate; shallower predictions stop at that depth.", "",
        "| Depth | Train accuracy | Validation accuracy | Train attack F1 | Validation attack F1 | Validation recall | F1 gap |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate in candidates:
        train = candidate["training_metrics"]
        valid = candidate["validation_metrics"]
        gap = train["f1"] - valid["f1"]
        lines.append(
            f"| {candidate['max_depth']} | {train['accuracy']:.4f} | {valid['accuracy']:.4f} | "
            f"{train['f1']:.4f} | {valid['f1']:.4f} | {valid['recall']:.4f} | {gap:+.4f} |"
        )
    base = baseline["validation_metrics"]
    chosen = next(candidate for candidate in candidates if candidate["max_depth"] == selected_depth)
    train_f1 = [candidate["training_metrics"]["f1"] for candidate in candidates]
    valid_f1 = [candidate["validation_metrics"]["f1"] for candidate in candidates]
    gaps = [train - valid for train, valid in zip(train_f1, valid_f1)]
    lines.extend([
        "", "## Observed interpretation", "",
        f"The validation majority-class baseline had attack F1 **{base['f1']:.4f}** and accuracy **{base['accuracy']:.4f}**. "
        f"The selected depth was **{selected_depth}**, with validation attack F1 **{chosen['validation_metrics']['f1']:.4f}** "
        f"and recall **{chosen['validation_metrics']['recall']:.4f}**.", "",
    ])
    if all(value <= base["f1"] for value in valid_f1):
        lines.append("Validation attack F1 did not exceed the majority baseline at the tested depths; the current depth range does not demonstrate useful attack-class improvement.")
    elif max(train_f1) - min(train_f1) > 0.01 and (max(gaps) - min(gaps) > 0.03 or valid_f1[-1] < max(valid_f1) - 0.02):
        lines.append("Training attack F1 rose more than validation performance and the train-validation gap widened or validation F1 fell. This is evidence of overfitting at deeper settings; a shallower depth is supported when its validation score is comparable.")
    elif max(valid_f1) > base["f1"] and max(gaps) <= 0.03:
        lines.append("Validation attack F1 improved over the majority baseline without a large observed train-validation F1 gap at the tested depths. These results do not show clear overfitting; they do not establish behavior beyond this depth range.")
    else:
        lines.append("The train/validation scores do not fit a clear underfitting or overfitting pattern across these candidates. Use the recorded validation scores and gaps rather than inferring a diagnosis from depth alone.")
    simple_close = [candidate for candidate in candidates
                    if candidate["validation_metrics"]["f1"] >= chosen["validation_metrics"]["f1"] - 0.01
                    and candidate["max_depth"] < selected_depth]
    if simple_close:
        lines.append(f"A simpler candidate (depth {min(item['max_depth'] for item in simple_close)}) was within 0.01 validation attack F1 of the best score, so a simpler tree is a reasonable preference if interpretability is prioritized.")
    lines.extend([
        "", "### Regularization strategies", "",
        "Maximum depth is the only complexity parameter varied here. Larger minimum leaf/split sizes and a positive impurity threshold were not varied, so their effects are not established by this run; test them on validation data in a later controlled experiment if the observed gap warrants it.",
        "Leaf probabilities are class proportions and are not calibrated security-risk estimates.",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dataset_metadata(dataset: Dataset, path: Path) -> dict[str, Any]:
    return {"filename": path.name, "rows": len(dataset), "sha256": _sha256(path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--validation-fraction", type=float, default=VALIDATION_FRACTION)
    parser.add_argument("--depths", type=int, nargs="+", default=list(CANDIDATE_DEPTHS))
    parser.add_argument("--train", type=Path, default=TRAIN_DATA_PATH)
    parser.add_argument("--test", type=Path, default=TEST_DATA_PATH)
    args = parser.parse_args()

    started = time.perf_counter()
    print(f"[1/7] Loading training split: {args.train.name}.", flush=True)
    train_data = load_nsl_kdd(args.train)
    print(f"      Loaded {len(train_data):,} rows and {len(train_data.feature_names)} features.", flush=True)

    print("[2/7] Summarizing training split and generating EDA charts.", flush=True)
    eda = summarize_dataset(train_data)
    eda_plots = save_dataset_plots(eda, PLOTS_DIR)
    save_json_artifact(eda, METRICS_ARTIFACTS_DIR / "training_eda.json")

    print("[3/7] Creating deterministic stratified internal split.", flush=True)
    split = stratified_split_indices(train_data.targets, args.validation_fraction, args.seed)
    print(f"      Internal train={len(split.train_indices):,}; validation={len(split.validation_indices):,}; seed={args.seed}.", flush=True)

    print(f"[4/7] Selecting depth from {sorted(args.depths)} with validation attack F1.", flush=True)
    selection = select_tree_depth(
        train_data, split, args.depths, MIN_SAMPLES_SPLIT, MIN_SAMPLES_LEAF,
        MIN_IMPURITY_DECREASE, progress=lambda message: print(f"      {message}", flush=True),
    )
    selected_depth = selection["selected_max_depth"]
    selected_parameters = {
        "max_depth": selected_depth,
        "min_samples_split": MIN_SAMPLES_SPLIT,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "min_impurity_decrease": MIN_IMPURITY_DECREASE,
    }
    _write_analysis(selection["candidates"], selection["baseline"], selected_depth, ANALYSIS_PATH)
    print(f"      Selected depth={selected_depth} from validation only.", flush=True)

    print("[5/7] Fitting fresh preprocessor and selected tree on all official training rows.", flush=True)
    final_preprocessor, final_model, final_fit_seconds = fit_final_model(train_data, selected_parameters)

    print(f"[6/7] Loading and evaluating full test split: {args.test.name}.", flush=True)
    test_data = load_nsl_kdd(args.test)
    test_result = evaluate_model_on_dataset(final_model, final_preprocessor, test_data)
    final_metrics = test_result["metrics"]

    print("[7/7] Saving model, preprocessor, metrics, run record and plots.", flush=True)
    save_model(final_model, MODEL_PATH)
    save_preprocessor(final_preprocessor, PREPROCESSOR_PATH)
    timestamp = datetime.now(timezone.utc).isoformat()
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as metadata_file:
        project_version = tomllib.load(metadata_file)["project"]["version"]
    experiment = {
        "schema": "network_anomaly_experiment_v1",
        "timestamp_utc": timestamp,
        "project_version": project_version,
        "source_revision": None,
        "python_version": platform.python_version(),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "datasets": {"training": _dataset_metadata(train_data, args.train), "test": _dataset_metadata(test_data, args.test)},
        "feature_names": list(final_preprocessor.feature_names),
        "feature_types": list(final_preprocessor.feature_types),
        "preprocessing": {
            "numeric_imputation": "training median; 0.0 for all-missing feature",
            "categorical_mapping": "sorted training vocabulary; missing=0; unknown=-1",
            "scaling": "none",
            "fit_scope": "internal training partition for model selection; full official training split for final artifacts",
        },
        "baseline": selection["baseline"],
        "candidate_depths": selection["candidates"],
        "selection_metric": selection["selection_metric"],
        "selected_parameters": selected_parameters,
        "final_training_seconds": final_fit_seconds,
        "final_test_rows": test_result["row_count"],
        "test_prediction_seconds": test_result["prediction_seconds"],
        "test_probability_seconds": test_result["probability_seconds"],
        "artifacts": {"model": MODEL_PATH.name, "preprocessor": PREPROCESSOR_PATH.name, "metrics": FINAL_METRICS_PATH.name},
        "test_split_used_for_selection": False,
    }
    save_json_artifact(experiment, EXPERIMENT_PATH)
    final_record = {
        "schema": "network_anomaly_final_metrics_v1",
        "timestamp_utc": timestamp,
        "evaluation_split": "full official KDDTest+",
        "row_count": test_result["row_count"],
        "selected_parameters": selected_parameters,
        "metrics": final_metrics,
        "prediction_seconds": test_result["prediction_seconds"],
        "probability_seconds": test_result["probability_seconds"],
        "model_artifact": MODEL_PATH.name,
        "preprocessor_artifact": PREPROCESSOR_PATH.name,
    }
    save_json_artifact(final_record, FINAL_METRICS_PATH)
    evaluation_plots = save_evaluation_plots(
        final_metrics, selection["candidates"], final_model.feature_names,
        final_model.feature_importances_, PLOTS_DIR,
    )
    elapsed = time.perf_counter() - started
    print(f"      EDA charts: {len(eda_plots)}; evaluation charts: {len(evaluation_plots)}.", flush=True)
    print(f"      Final test rows: {test_result['row_count']:,}; confusion={final_metrics['confusion_matrix']}.", flush=True)
    print(f"      Test accuracy={final_metrics['accuracy']:.4f}, precision={final_metrics['precision']:.4f}, "
          f"recall={final_metrics['recall']:.4f}, F1={final_metrics['f1']:.4f}, "
          f"specificity={final_metrics['specificity']:.4f}, balanced_accuracy={final_metrics['balanced_accuracy']:.4f}, "
          f"AUC={final_metrics['roc']['auc']}.", flush=True)
    print(f"      Total elapsed={elapsed:.2f}s; final training={final_fit_seconds:.2f}s; analysis: {ANALYSIS_PATH.relative_to(PROJECT_ROOT)}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
