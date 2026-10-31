# Architecture

The supported implementation is a standard-library training and evaluation package with a Streamlit interface.

```text
KDDTrain+ -> standard-library loader -> train-only preprocessor -> custom CART tree
                                        |                         |
                                        +-> training EDA           +-> versioned JSON
internal train/validation -> depth selection -> final fit on all KDDTrain+
KDDTest+ -> saved preprocessor/tree -> custom metrics, ROC and diagnostics
feature-only CSV -> schema validation -> saved preprocessor/tree -> downloadable results
```

- `src/network_anomaly_detection/data/dataset.py` reads the original 43-field NSL-KDD rows, returns the 41 features separately from the target/difficulty, maps normal to 0 and attacks to 1, and preserves normalized original labels.
- `data/preprocessing.py` learns numeric medians and sorted category vocabularies from fitting rows. Missing numeric values use their learned median, all-missing numeric columns use 0.0, missing categories use 0, and unknown categories use -1.
- `models/decision_tree.py` implements binary CART with Gini impurity, numeric boundary search, categorical equality-versus-rest splits, stopping limits, prediction, leaf class proportions and normalized impurity importance.
- `evaluation/experiments.py` controls stratified internal selection, fresh final fit and saved-pair evaluation. `evaluation/metrics.py` implements confusion, binary and per-class metrics, ROC coordinates and AUC.
- `visualization/eda.py` summarizes training-only records. `visualization/plots.py` writes Plotly.js Graph Object HTML without DataFrames. The HTML needs internet to retrieve Plotly.js from its CDN.
- `utils/serialization.py` validates versioned JSON trees and preprocessing state.
- `dashboard/services.py` validates artifact metadata, predicts using the saved pair, summarizes and exports results, and offers explicitly requested full-test recomputation. `dashboard/uploads.py` uses `csv` to validate feature-only input.
- `scripts/validate_dataset.py`, `scripts/train.py` and `scripts/evaluate.py` are the supported data, training and independent evaluation commands. `app.py` contains four Streamlit views.

The final artifacts belong to one run: `artifacts/model/decision_tree.json`, `artifacts/preprocessing/preprocessor.json`, `artifacts/metrics/experiment.json`, and `artifacts/metrics/final_metrics.json`. The model is selected on an internal validation split from KDDTrain+; the complete KDDTest+ file is evaluated after selection. App startup loads saved files and does not train or automatically recompute test metrics.

The active app imports no legacy Isolation Forest, DBSCAN, autoencoder, pandas, NumPy, scikit-learn, TensorFlow/Keras, joblib or pickle code. The obsolete implementations, notebooks and old binary outputs were removed after per-file backup and dependency review. Their manifest and external backup location are recorded in `docs/FINAL_AUDIT.md`. The runtime dependency declarations include only Streamlit and Plotly.
