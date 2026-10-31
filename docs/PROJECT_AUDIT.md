# Historical Phase 1 repository audit

> **Historical Phase 1 baseline (2026-10-25).** The inventory below describes the repository before migration and cleanup. Its descriptions of the active app and retained legacy files are not current. The final implementation and removal record are in `docs/FINAL_AUDIT.md`, `docs/DEPENDENCY_AUDIT.md`, and `docs/LEGACY_CLEANUP_MANIFEST.csv`.

**Audit date:** 2026-10-25  
**Scope:** Phase 1 repository and data inspection; no legacy model or dataset was modified.  
**Evidence:** filesystem inventory, source inspection, notebook text search, and streaming scans of the two raw dataset files. Findings below distinguish inspected facts from conclusions that require later execution.

## Verified repository contents

The project root is the current workspace directory. It is not a Git checkout in this environment (`git status --short` returned “fatal: not a git repository”), so branch history and uncommitted-change status could not be inspected.

Before this phase the repository contained:

- `app.py`, `readme.md`, `LICENSE`, `.gitignore`, and `requirements.txt`; no `pyproject.toml`, `.python-version`, test suite, or `AGENTS.md` was found.
- Legacy configuration in `configs/config.py`.
- Python modules in `src/data`, `src/models`, `src/evaluation`, `src/visualization`, `src/dashboard`, and `src/utils`. These legacy packages have `__init__.py`; the new target package is added separately under `src/network_anomaly_detection/`.
- Eight notebooks: dataset loading, EDA, preprocessing, Isolation Forest, DBSCAN, autoencoder, model comparison, and `TEMPLATE.ipynb`.
- Raw dataset text files, three processed binary files, three saved model/metric groups, four `assets` images, four `results` images, and six HTML plots under `outputs/plots`.
- No existing test files or packaging metadata were found. The installed interpreter reported Python 3.13.11.

The raw data files were scanned line by line with Python's standard-library CSV reader; the full datasets were not retained in memory. Each record has 43 fields. The established schema in `src/data/dataset.py` names 41 feature fields followed by `label` and `difficulty`.

| File | Bytes | Rows | Record widths | SHA-256 |
|---|---:|---:|---|---|
| `data/raw/KDDTrain+.txt` | 19,109,424 | 125,973 | all 43 | `1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95` |
| `data/raw/KDDTest+.txt` | 3,441,513 | 22,544 | all 43 | `fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84` |

No malformed widths or CSV decode/parse errors were found in these scans. The label column is the penultimate field; the final field is difficulty. `dataset.py` drops difficulty. Label distributions observed by the streaming scan are not reproduced here because the project does not yet have an authoritative data-validation report.

## Active application and import path

`app.py` is the Streamlit entry point. It appends the project root to `sys.path`, imports `configs.config`, loads both NSL-KDD splits through `src.data.dataset`, applies `src.data.preprocessing`, invokes Isolation Forest, DBSCAN, or autoencoder modules, and calculates metrics. It also creates tables, Plotly figures, and exports predictions/reports directly in the UI module.

The active app directly imports pandas and NumPy, and imports Plotly Express and Graph Objects. Its run-detection path directly imports scikit-learn metrics. It also imports TensorFlow transitively through `src.models.autoencoder`. Thus the current app is not compliant with the final standard-library core restriction. Whether it runs successfully in this environment was not tested; the installed availability of all pinned dependencies was not established.

The app catches and suppresses exceptions while preloading datasets and loading metric files, and then reports a generic initialization warning or uses hard-coded fallback values. These paths can hide the underlying failure and make displayed metrics look current when they are not.

## Legacy libraries and implementations

Direct imports/usages found in Python files and notebooks:

| Area | Files | Legacy dependencies / notes |
|---|---|---|
| UI | `app.py`, `src/dashboard/components.py`, `src/dashboard/theme.py` | Streamlit; app also pandas, NumPy, Plotly Express/Graph Objects; direct scikit-learn metrics imports in app. |
| Data | `src/data/dataset.py`, `src/data/preprocessing.py` | pandas; preprocessing also NumPy, scikit-learn encoders/scalers, joblib serialization. |
| Models | `src/models/isolation_forest.py`, `src/models/dbscan.py`, `src/models/autoencoder.py` | scikit-learn; NumPy/pandas; TensorFlow/Keras; joblib persistence. |
| Evaluation | `src/evaluation/metrics.py`, `src/evaluation/comparison.py` | scikit-learn metrics and pandas tables. |
| Visualization | `src/visualization/pca.py`, `src/visualization/plotly_plots.py` | scikit-learn PCA, NumPy/pandas, Plotly Express and Graph Objects. |
| Notebooks | all numbered model/data notebooks and template | Imports include pandas/NumPy; autoencoder notebook uses TensorFlow and scikit-learn metrics; notebook cells discuss joblib/pickle. These are historical legacy workflows and need deliberate migration or labelling. |

The dependency file pins Streamlit, TensorFlow, NumPy, pandas, scikit-learn, Matplotlib, Seaborn, Plotly, joblib, and protobuf. Keep it intact for now because the existing app and notebooks still use legacy dependencies. The final approved direct runtime set and dependency cleanup belong to Phase 5.

## Verified defects and risks for later phases

- **Preprocessing fit scope:** `prepare_training_data` encodes and scales every row passed to it. It does not filter to normal rows before fitting the encoders or scaler, despite documentation language describing a normal-only fit. The autoencoder separately filters to normal rows for model fitting. The downstream experiment callers must be checked and corrected in Phase 2/3.
- **Unseen categories:** the saved `LabelEncoder` transform raises for feature categories absent in the fitted data. This is a concrete inference failure mode for new traffic and must get an explicit, tested policy in the standard-library replacement.
- **DBSCAN workflow:** DBSCAN is transductive and the app clusters at most the first 5,000 test records, while UI labels/metrics are presented like ordinary held-out inference. It cannot predict unseen records with the current implementation.
- **Conflicting configuration:** `configs/config.py` sets DBSCAN `eps=0.8`, while the README/UI describe `eps=3.0`; these claims and archived results need reconciliation, not assumption.
- **Hard-coded results:** the README includes specific model metrics and timings, while `app.py` has fallback values and displays fixed dataset counts/model specs. This phase did not reproduce or validate those numbers.
- **Serialization migration:** the existing `joblib`, `.npy`, `.keras`, and model files are legacy artifacts. The target standard-library pipeline should use documented JSON-compatible state; old binary artifacts should not be loaded by the new pipeline.
- **PCA/plots:** current PCA uses scikit-learn and NumPy. Existing image/HTML outputs are preserved but are not verified as products of current code.
- **App reliability:** broad exception handling around data and metric reads obscures root causes. Most pipeline and export logic is embedded in `app.py`; Phase 4 should move it into tested package services.
- **Potential test protocol risk:** the test split contains attack labels absent from the training split. Encoders and threshold/model selection must not be fitted or tuned on test data. Existing test/validation usage in notebooks should be audited during Phase 3 before trusting reported test metrics.

## Secrets and credentials inventory

A filename/configuration scan found no `.env*`, credential-named, or secret-named files in the listed project files. `.streamlit/secrets.toml` is now excluded by `.gitignore`. No secret values were read or printed. This is a filename-based check, not a full content scan or a claim that credentials are absent from all files/history.

## Retain, migrate, and retire

- **Retain unchanged:** `LICENSE`, both raw dataset files, useful notebooks, assets, result images, and HTML visualizations until their references and provenance are reviewed.
- **Migrate:** legacy loader/preprocessing, models, evaluation, PCA/visualization, and app behavior into the target `src/network_anomaly_detection/` structure in later phases.
- **Retire only after replacement:** old model modules and model binaries; legacy `configs/config.py`; old processed `.joblib` and `.npy` files; metric JSON after reproducible regeneration; and prohibited dependency declarations after all legacy workflows are removed or explicitly archived.

## Phase 1 outcome and limits

Added package-rooted standard-library path configuration, package initializers, initial `unittest` coverage, packaging metadata, an environment version file, improved ignore rules, and architecture/migration documentation. The README now identifies the legacy migration state. No Decision Tree, preprocessing replacement, evaluation pipeline, or Streamlit rewrite was implemented. Passing foundation tests therefore do not establish that the full application runs or that the target project is dependency-compliant.

