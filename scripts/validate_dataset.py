"""Validate official NSL-KDD splits and write standard-library summaries."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.network_anomaly_detection.config import METRICS_ARTIFACTS_DIR, TEST_DATA_PATH, TRAIN_DATA_PATH
from src.network_anomaly_detection.data.dataset import FEATURE_NAMES, load_nsl_kdd
from src.network_anomaly_detection.utils.serialization import save_json_artifact
from src.network_anomaly_detection.visualization.eda import summarize_dataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_split(name: str, path: Path) -> dict[str, Any]:
    dataset = load_nsl_kdd(path)
    if dataset.feature_names != FEATURE_NAMES or len(dataset.feature_names) != 41:
        raise RuntimeError(f"{name} schema does not match the canonical 41-feature layout.")
    if "label" in dataset.feature_names or "difficulty" in dataset.feature_names:
        raise RuntimeError("Target and difficulty fields must remain excluded from model features.")
    summary = summarize_dataset(dataset, histogram_bins=20)
    return {
        "split": name,
        "filename": path.name,
        "sha256": _sha256(path),
        "row_count": len(dataset),
        "feature_count": len(dataset.feature_names),
        "schema_valid": True,
        "target_and_difficulty_excluded": True,
        "class_distribution": summary["binary_class_distribution"],
        "original_label_distribution": summary["attack_label_distribution"],
        "missing_feature_values": summary["missing_feature_values"],
        "duplicate_feature_and_label_rows": summary["duplicate_feature_and_label_rows"],
        "numerical_summaries": {
            feature: {key: value[key] for key in ("count", "missing", "minimum", "maximum", "mean", "median")}
            for feature, value in summary["numerical_features"].items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_DATA_PATH)
    parser.add_argument("--test", type=Path, default=TEST_DATA_PATH)
    args = parser.parse_args()
    results = [validate_split("train", args.train), validate_split("test", args.test)]
    report = {"schema": "nsl_kdd_validation_v1", "splits": results}
    output_path = METRICS_ARTIFACTS_DIR / "dataset_validation.json"
    save_json_artifact(report, output_path)
    for result in results:
        print(
            f"{result['split']}: {result['row_count']:,} rows, {result['feature_count']} features, "
            f"normal={result['class_distribution']['normal']:,}, attack={result['class_distribution']['attack']:,}, "
            f"missing={result['missing_feature_values']:,}, duplicates={result['duplicate_feature_and_label_rows']:,}"
        )
        print(f"  sha256={result['sha256']}")
    print(f"Validation report: {output_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
