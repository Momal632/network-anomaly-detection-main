# Dependency audit after legacy cleanup

## Scope and method

The audit parses every remaining Python source file and any remaining notebook code cell using Python's `ast` module. It checks direct imports of pandas, NumPy, scikit-learn, SciPy, TensorFlow/Keras, XGBoost/LightGBM, joblib and pickle. Notebook prose and generated output do not count as imports. The timestamped source backup is outside the project root and is not part of the final submission or scan.

## Results

The post-cleanup scan found no prohibited imports in the project. The supported application uses Python's standard library for data loading, preprocessing, Decision Tree training/inference, evaluation, serialization and dashboard services. The only direct third-party runtime dependencies are Streamlit and Plotly as declared in `requirements.txt` and `pyproject.toml`.

The old notebooks, legacy source packages, configs, binary models, processed arrays, unreferenced screenshots/results, and stale plot files were removed after reference review. The per-file removal manifest is `docs/LEGACY_CLEANUP_MANIFEST.csv`. The original files are preserved at the external backup path recorded in `docs/FINAL_AUDIT.md`; they are not active project files.

## Runtime verification and limitation

The project `.venv` contains the declared Streamlit 1.58.0 and Plotly 6.8.0 dependencies, NumPy 2.5.4 as a transitive dependency, and passes `pip check`. The project Python source uses Plotly and Streamlit directly; it does not import NumPy. Standalone NumPy and Plotly Heatmap diagnostics passed. The earlier partially initialized NumPy error did not reproduce in Streamlit AppTest.

AppTest visited all four application views without Streamlit exceptions and verified a sample CSV prediction plus malformed CSV validation. A real server/browser review remains unavailable: local socket access was denied by the sandbox, and the default user Python's Streamlit import fails due to a Starlette symbol mismatch. The project virtual environment's imports succeed. No dependency versions were modified.

## Optional report-generation dependencies

Report generation is a separate optional workflow. `requirements-report.txt` lists Pillow, python-docx and ReportLab for `scripts/generate_report.py`; these packages are not application runtime dependencies and are not used by training/evaluation. The PDF is generated from the Markdown report with ReportLab. A Word-native DOCX render remains unavailable because LibreOffice is not installed.
