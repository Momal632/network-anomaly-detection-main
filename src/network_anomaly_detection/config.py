"""Central project paths for the standard-library implementation."""

from pathlib import Path

# Resolve from this module so scripts work regardless of the shell directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_ARTIFACTS_DIR = ARTIFACTS_DIR / "model"
PREPROCESSING_ARTIFACTS_DIR = ARTIFACTS_DIR / "preprocessing"
METRICS_ARTIFACTS_DIR = ARTIFACTS_DIR / "metrics"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = PROJECT_ROOT / "reports"
PRESENTATION_DIR = PROJECT_ROOT / "presentation"

TRAIN_DATA_PATH = RAW_DATA_DIR / "KDDTrain+.txt"
TEST_DATA_PATH = RAW_DATA_DIR / "KDDTest+.txt"

SEED = 42
VALIDATION_FRACTION = 0.2
CANDIDATE_DEPTHS = (2, 4, 6, 8, 10)
MIN_SAMPLES_SPLIT = 4
MIN_SAMPLES_LEAF = 2
MIN_IMPURITY_DECREASE = 0.0

MODEL_PATH = MODEL_ARTIFACTS_DIR / "decision_tree.json"
PREPROCESSOR_PATH = PREPROCESSING_ARTIFACTS_DIR / "preprocessor.json"
FINAL_METRICS_PATH = METRICS_ARTIFACTS_DIR / "final_metrics.json"
EXPERIMENT_PATH = METRICS_ARTIFACTS_DIR / "experiment.json"
ANALYSIS_PATH = METRICS_ARTIFACTS_DIR / "overfitting_analysis.md"
