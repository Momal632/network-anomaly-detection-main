# Migration and release status

Phases 1-5 produced and verified a custom NSL-KDD loader/preprocessor, CART Decision Tree, reproducible training/evaluation workflow, JSON artifacts, training EDA, and Streamlit app integrated with the saved model services. The legacy cleanup is complete, with every removed file inventoried and backed up outside the project.

## Supported project path

- `src/network_anomaly_detection/` is the canonical standard-library pipeline and dashboard service package.
- `scripts/validate_dataset.py`, `scripts/train.py` and `scripts/evaluate.py` are the supported command-line workflow.
- `app.py` is the Streamlit entry point. It imports the saved custom tree and matching preprocessor; startup does not retrain the model or automatically recompute the official test metrics.
- `requirements.txt` and `pyproject.toml` declare Streamlit and Plotly as direct runtime dependencies.
- Official raw files, current model/preprocessor/metrics/experiment JSON files, and current EDA/evaluation HTML plots are retained.
- `LICENSE`, dataset attribution, original-project provenance, final report and presentation sources are retained.

## Legacy cleanup

Reference search covered Python imports, configuration and JSON metadata, README and documentation, report sources, presentation sources, dashboard code, and tests. `configs/` and the old `src/` packages were only referenced by the obsolete notebooks and each other. Old `.joblib`, `.keras`, `.npy`, metrics, screenshots and result images were not used by the supported path or final deliverables. Six stale QA/PCA HTML files were not generated or loaded by current scripts. Each removed file appears in `docs/LEGACY_CLEANUP_MANIFEST.csv` with its original path, size, SHA-256, reason, and backup-relative path.

The timestamped backup is outside the project submission. The original LICENSE and both raw NSL-KDD data files remain byte-for-byte unchanged. The active custom Decision Tree and its matching preprocessor are preserved under `artifacts/`.

## Acceptance and remaining environment limits

The final post-cleanup unit, compile, dataset-validation, saved-artifact reevaluation, prohibited-import checks and Streamlit AppTest results are recorded in `docs/FINAL_AUDIT.md`. The project `.venv` has the declared Streamlit/Plotly versions and passes `pip check`. A live app health check/browser inspection remains blocked because the sandbox denies local socket access; AppTest checked all four views and the valid/malformed upload paths. Presentation PDF export and visual slide inspection remain unavailable because the local office export was denied and the bundled renderer could not load its required font module. The report PDF is separately rendered and inspected.
