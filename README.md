# Network Intrusion Detection Using a Decision Tree Implemented From Scratch

An offline network connection classification project built around a custom CART-style binary Decision Tree. It uses the NSL-KDD benchmark and predicts **normal traffic (0)** or **attack traffic (1)**. The implementation includes a standard-library data loader, fitted preprocessor, model selection and evaluation pipeline, saved JSON artifacts, training and evaluation charts, automated tests, and a Streamlit demonstration app.

This is a benchmark project. It does not capture live packets, monitor a production network, issue live alerts, or block traffic.

## Key features

- Custom Decision Tree using Gini impurity, numeric threshold search and categorical equality-versus-rest splits.
- Python standard-library data parsing, missing-value handling, stratified splitting, metrics, ROC/AUC and JSON persistence.
- Preprocessing fitted only on the relevant training data.
- Validation-based model selection and evaluation on the complete independent official test split.
- Training-only dataset exploration and saved diagnostic plots.
- Streamlit overview, dataset, performance and 41-feature prediction pages.
- Feature-only CSV parser, probability interpretation, prediction summary and result download.

## Verified final run

The controlled final run used Python 3.13.11, seed `42`, and an 80/20 stratified internal split from `KDDTrain+`. It selected depth 10 from `[2, 4, 6, 8, 10]` using validation attack F1, with `min_samples_split=4`, `min_samples_leaf=2`, and `min_impurity_decrease=0.0`.

The complete official `KDDTest+` file (22,544 rows) was evaluated after selection. Confusion counts were TN 9,434, FP 277, FN 4,619 and TP 8,214. Accuracy was 0.7828, attack precision 0.9674, recall 0.6401, F1 0.7704, specificity 0.9715, balanced accuracy 0.8058 and ROC AUC 0.7841. Validation attack F1 was 0.9971. The validation/test gap is substantial and its cause is not established. Seventeen original attack subtype names appear in test but not training; both binary classes appear in both sets.

## Architecture and project layout

```text
app.py
src/network_anomaly_detection/
  config.py
  data/             # NSL-KDD loading and fitted preprocessing
  models/           # custom Decision Tree
  evaluation/       # split, model selection, metrics and test evaluation
  visualization/    # standard-library EDA and Plotly.js HTML output
  dashboard/        # artifact services and strict upload parsing
  utils/            # versioned JSON serialization
scripts/             # validate_dataset.py, train.py, evaluate.py
tests/               # unittest unit and integration suite
data/raw/            # official KDDTrain+.txt and KDDTest+.txt
artifacts/           # saved model, preprocessor, metrics and experiment
outputs/plots/       # current generated EDA and evaluation HTML charts
docs/                # audits, architecture, migration, final audit and viva guide
reports/              # editable report source, DOCX and PDF
presentation/         # editable PPTX and slide content
```

The verified cleanup removed the obsolete notebook workflows, legacy implementations, old model/processed-data artifacts, unreferenced screenshots/results, and six stale HTML plots. The original files were backed up outside the project; `docs/LEGACY_CLEANUP_MANIFEST.csv` records every removed file, its original size and SHA-256, reason, and backup-relative path. The raw datasets, active JSON artifacts, current plots, license, and provenance documents remain.

The final report source, editable Word file, PDF and original PNG figures are in `reports/`; the editable 15-slide presentation is in `presentation/`. The report is 22 PDF pages. Its DOCX is structurally validated but could not be rendered through LibreOffice because it is unavailable here. The presentation PDF export could not be completed because local PowerPoint export was denied and the bundled renderer lacks a required font module; see the final audit for details.

## Dataset and attribution

The NSL-KDD source page is maintained by the Canadian Institute for Cybersecurity at the University of New Brunswick. It describes NSL-KDD as a benchmark and requires dataset and paper citation when redistributing the data. The source page cites M. Tavallaee, E. Bagheri, W. Lu and A. Ghorbani, “A Detailed Analysis of the KDD CUP 99 Data Set,” submitted to CISDA 2009.

The original project repository used as the starting point is [Jenish Upadhyay's network-anomaly-detection](https://github.com/Jenish045/network-anomaly-detection). The included [LICENSE](LICENSE) retains its MIT notice. The raw NSL-KDD files are distributed under the attribution condition stated on the [UNB dataset page](https://www.unb.ca/cic/datasets/nsl.html).

## Python and dependencies

The final run used Python **3.13.11** (`.python-version` specifies `3.13`; `pyproject.toml` supports Python 3.10+). Direct runtime requirements are:

- `streamlit==1.58.0`
- `plotly==6.8.0`

The project code does not import or call pandas, NumPy, scikit-learn, SciPy, TensorFlow/Keras, joblib or pickle. Streamlit may install transitive dependencies; application code does not use their APIs. Documentation generation tools are not runtime requirements.

## Install and run

From the project root, with Python 3.13 recommended:

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Then run the supported workflows:

```bash
python scripts/validate_dataset.py
python -m unittest discover -s tests -v
python -m compileall -q src scripts tests
python scripts/train.py
python scripts/evaluate.py
streamlit run app.py
```

`train.py` selects depth using the internal validation split, refits preprocessing and the tree on all official training rows, evaluates the full official test split, and updates the model, preprocessor, experiment, metrics and generated plots. `evaluate.py` reloads the saved artifacts, evaluates the full test file without fitting, and checks the result against the recorded metrics.

## Prediction CSV

Upload exactly the 41 feature columns. Headered input may use any unique order if all canonical feature names are present. Headerless input must follow the order in `src/network_anomaly_detection/data/dataset.py`. Original NSL-KDD rows have 43 fields; remove `label` and `difficulty` before upload. CSV size is limited to 5 MB and 5,000 rows.

On **Predict Traffic**, download `nsl_kdd_sample_features.csv`, upload it, inspect the class and probability results, then download the prediction CSV. Sample records are illustrative inputs, not an accuracy demonstration. The preprocessor uses its saved training medians and category vocabulary. Unknown categories follow the saved `-1` policy. Probabilities show class proportions among training samples in the reached tree leaf; they are not calibrated real-world risk scores. The Dataset Explorer table shows count, missing values, minimum, maximum, mean and median; its selectable histograms use saved training-only bins and a logarithmic count axis for skewed features.

## Artifacts and plots

- `artifacts/model/decision_tree.json`
- `artifacts/preprocessing/preprocessor.json`
- `artifacts/metrics/experiment.json`
- `artifacts/metrics/final_metrics.json`
- `artifacts/metrics/reevaluation_metrics.json`
- `artifacts/metrics/training_eda.json`
- `outputs/plots/`

Saved values in JSON are the source for dashboard and report metrics. Current HTML plots are generated from the active scripts and load Plotly.js from its CDN, so interactive viewing requires internet. The app uses Plotly Graph Objects from the declared Plotly Python dependency.

## Limitations

NSL-KDD is a historical benchmark. Its test set has a different original attack subtype mix, and test F1 is substantially below internal validation F1. The run does not establish the cause. The binary target removes subtype detail, one tree may miss attacks, and leaf proportions are not calibrated probabilities. This application is an offline demonstrator, not a live intrusion prevention system.

## Submission material

- [Project report source](reports/final_report.md), editable [Word report](reports/final_report.docx), and [PDF report](reports/final_report.pdf).
- [Original report figures](reports/assets/). To regenerate the DOCX, PDF and figures, install the optional packages from `requirements-report.txt`, then run `python scripts/generate_report.py` from the project root. The PDF is generated from the same Markdown source with ReportLab; LibreOffice is not available for a Word-native render in this environment.
- [Presentation slide content](presentation/slide_content.md) and editable [PowerPoint](presentation/final_presentation.pptx). PDF slide export is unavailable in this environment; see `docs/FINAL_AUDIT.md`.
- [Viva and demonstration guide](docs/VIVA_AND_DEMO_GUIDE.md).
- [Final audit](docs/FINAL_AUDIT.md) and [dependency audit](docs/DEPENDENCY_AUDIT.md).

No public deployment is provided. See `LICENSE` and the references in the report for attribution details.
