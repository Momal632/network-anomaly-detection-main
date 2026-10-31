"""Re-evaluate saved custom-tree artifacts on the full official test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.network_anomaly_detection.config import METRICS_ARTIFACTS_DIR, MODEL_PATH, PREPROCESSOR_PATH, TEST_DATA_PATH
from src.network_anomaly_detection.data.dataset import load_nsl_kdd
from src.network_anomaly_detection.evaluation.experiments import evaluate_model_on_dataset
from src.network_anomaly_detection.utils.serialization import load_model, load_preprocessor, save_json_artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=TEST_DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--preprocessor", type=Path, default=PREPROCESSOR_PATH)
    args = parser.parse_args()

    print("Loading saved model and preprocessing metadata.", flush=True)
    model, preprocessor = load_model(args.model), load_preprocessor(args.preprocessor)
    dataset = load_nsl_kdd(args.test)
    print(f"Evaluating {len(dataset):,} rows from {args.test.name} without fitting.", flush=True)
    result = evaluate_model_on_dataset(model, preprocessor, dataset)

    training_record_path = METRICS_ARTIFACTS_DIR / "final_metrics.json"
    reproduced: bool | None = None
    if training_record_path.exists():
        with training_record_path.open("r", encoding="utf-8") as source:
            training_record = json.load(source)
        reproduced = (
            training_record.get("metrics") == result["metrics"]
            and training_record.get("row_count") == result["row_count"]
        )
        print(f"Matches training-time saved metrics and row count: {reproduced}.", flush=True)
        if not reproduced:
            raise RuntimeError("Saved-artifact evaluation differs from the recorded training-time test metrics.")

    reevaluation = {
        "schema": "network_anomaly_reevaluation_v1",
        "evaluation_split": "full official KDDTest+",
        "row_count": result["row_count"],
        "metrics": result["metrics"],
        "prediction_seconds": result["prediction_seconds"],
        "probability_seconds": result["probability_seconds"],
        "model_artifact": args.model.name,
        "preprocessor_artifact": args.preprocessor.name,
        "reproduced_training_metrics": reproduced,
    }
    output_path = METRICS_ARTIFACTS_DIR / "reevaluation_metrics.json"
    save_json_artifact(reevaluation, output_path)
    metrics = result["metrics"]
    print(f"Confusion={metrics['confusion_matrix']}; accuracy={metrics['accuracy']:.4f}; "
          f"precision={metrics['precision']:.4f}; recall={metrics['recall']:.4f}; "
          f"F1={metrics['f1']:.4f}; AUC={metrics['roc']['auc']}.")
    print(f"Saved independent re-evaluation to {output_path.relative_to(PROJECT_ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
