# Viva and demonstration guide

## Project workflow in plain language

The project reads official NSL-KDD connection rows, keeps the target separate from 41 input features, and converts the normal label to 0 and every attack subtype to 1. During model selection it splits only the official training file into a stratified training and validation set. The preprocessor learns numeric medians and category vocabularies from the fitting partition. A custom Decision Tree chooses splits by reducing Gini impurity. It selects tree depth by validation attack F1, fits the final preprocessor and tree on all official training records, saves them as JSON, then evaluates the held-out official test file. The Streamlit app loads those saved files to explain results and classify feature-only CSV rows.

## Main files

- `src/network_anomaly_detection/data/dataset.py`: 43-field validation, feature parsing and binary/original label separation.
- `src/network_anomaly_detection/data/preprocessing.py`: training-fitted medians and category vocabularies.
- `src/network_anomaly_detection/models/decision_tree.py`: custom binary CART, prediction, probabilities and feature importance.
- `src/network_anomaly_detection/evaluation/experiments.py`: stratified split, validation selection, final training and held-out evaluation orchestration.
- `src/network_anomaly_detection/evaluation/metrics.py`: confusion matrix, classification scores, ROC and AUC.
- `src/network_anomaly_detection/utils/serialization.py`: versioned JSON artifact read/write.
- `src/network_anomaly_detection/visualization/`: training summaries and generated Plotly.js HTML charts.
- `src/network_anomaly_detection/dashboard/services.py` and `uploads.py`: model compatibility, strict CSV parsing, inference and exports.
- `scripts/validate_dataset.py`, `scripts/train.py`, `scripts/evaluate.py`: reproducible command-line workflows.
- `app.py`: Streamlit views and page orchestration.

## Commands

Run from the repository root after installing `requirements.txt`:

```bash
python scripts/validate_dataset.py
python -m unittest discover -s tests -v
python -m compileall -q src scripts tests
python scripts/train.py
python scripts/evaluate.py
streamlit run app.py
```

Use the prediction page's sample download for a headered 41-feature file. Remove both `label` and `difficulty` from original 43-field rows before uploading. The final run artifacts are `artifacts/model/decision_tree.json`, `artifacts/preprocessing/preprocessor.json`, `artifacts/metrics/experiment.json` and `artifacts/metrics/final_metrics.json`.

## Two-to-three-minute demonstration

1. **Overview (20 seconds):** explain binary outputs 0 normal and 1 attack, benchmark dataset, saved model settings and test metrics.
2. **Dataset Explorer (30 seconds):** show the training class balance, common attack subtypes and protocols; state these charts use KDDTrain+.
3. **Model Performance (40 seconds):** show the held-out confusion matrix and validation-by-depth chart. Distinguish internal validation from the complete KDDTest+ result, and describe the gap without claiming a proven cause.
4. **Prediction (40 seconds):** download the sample CSV, upload it, review a prediction and leaf class proportions, then download results. Explain the probability meaning and benchmark limitation.
5. **Questions (20 seconds):** point out that the implementation uses a custom tree and JSON artifacts, but does not capture or block live traffic.

## Concepts to explain

### Gini impurity

For class proportions `p_c`, `Gini = 1 - sum(p_c^2)`. It is zero when a node contains one class only and larger when classes are mixed. A split is useful when its children have lower sample-weighted impurity than the parent. The tree chooses a valid split with maximum impurity reduction.

### Categorical equality-versus-rest

Category IDs have no natural numeric order. Comparing `service_id <= 12` would make an arbitrary encoding order look meaningful. This implementation tests one category against all others, so the category vocabulary's sorted IDs do not imply an ordered scale.

### Training, validation and test

The official training file is split internally with class stratification and seed 42. The fitting part supplies preprocessing state and candidate tree structure; the validation part selects depth. The selected final tree and preprocessor are freshly fit on the complete official training file. KDDTest+ is held until selection is complete and then evaluated in full. It does not select a model or threshold.

### Confusion matrix and precision/recall

The final matrix has TN=9,434, FP=277, FN=4,619 and TP=8,214. Attack precision is high because few normal rows were predicted as attack. Attack recall is lower because many actual attack rows were missed. A high precision score does not mean the classifier finds most attacks; 4,619 test attacks were false negatives.

### Validation/test gap

Selected-depth validation attack F1 is 0.9971 and official test attack F1 is 0.7704. The tree scored very highly on the internal training distribution but performed less strongly on the independently supplied test split. The test set has 17 original attack subtypes absent from training, but this does not prove those subtypes caused the drop. Distribution differences are possible contributors. Both binary classes appear in both datasets.

### Generalization limits

The dataset is historical, and this app classifies static feature records instead of capturing packets. Test performance does not establish effectiveness on current network traffic or every attack family. The probability shown is a training leaf class fraction, not a calibrated risk score.

## Likely viva questions and concise answers

1. **What is the target?** A binary label: normal is 0; every non-normal original subtype is attack class 1.
2. **Why NSL-KDD?** It is a labeled benchmark with official train and test files small enough to evaluate in full. It is historical and not a proxy for all current traffic.
3. **How many features enter the tree?** Forty-one. The original attack label and difficulty value are excluded.
4. **Which fields are categorical?** `protocol_type`, `service` and `flag`; the remaining 38 are numerical.
5. **What does Gini measure?** Class mixture at a node. Pure nodes have Gini 0.
6. **How does the tree choose a split?** It maximizes the reduction from parent Gini to sample-weighted child Gini, subject to its stopping and size rules.
7. **How are numeric splits found?** It checks boundaries between sorted, distinct adjacent numeric values.
8. **How are categories split?** It tests one category against the rest, rather than treating category IDs as ordered numeric measurements.
9. **How are missing numeric values handled?** The preprocessor uses a median learned from fitting training rows, or 0.0 if the feature was all missing.
10. **How are unknown categories handled?** Known categories use saved IDs; missing categorical values use 0 and unseen categories use -1.
11. **What prevents preprocessing leakage?** The experiment fits state only on the fitting partition and transforms validation. Final state uses all official training rows, never test rows or uploads.
12. **Why stratify?** It preserves the approximate class balance in the internal training and validation portions.
13. **Why use validation and test separately?** Validation selects model depth; the untouched test split estimates final performance after selection.
14. **What does precision mean here?** Of rows predicted as attack, 96.74% were attack in this test run.
15. **Why is recall lower than precision?** The classifier missed 4,619 of 12,833 test attacks, so it was conservative about predicting attack.
16. **What is ROC AUC?** The area under the ROC curve, which summarizes ranking across score thresholds. This calculation uses continuous attack leaf proportions and groups tied scores.
17. **What does feature importance mean?** It sums normalized weighted impurity reductions. `src_bytes` is highest in this run; that ranking is not causal evidence.
18. **Does the model overfit?** Training and internal validation F1 are close across the tested depths, with 0.0006 gap at depth 10. The much weaker test F1 shows that this does not guarantee generalization.
19. **Why serialize as JSON?** Tree nodes and preprocessing state are represented as validated data, so loading does not execute pickle code or require a model library.
20. **What do the probabilities mean?** They are the normal and attack class fractions among training rows in the reached leaf, not calibrated real-world risk.
21. **What does the test confusion matrix show?** Correct normal predictions, false alarms, missed attacks and detected attacks; here TN 9,434, FP 277, FN 4,619 and TP 8,214.
22. **Does the app block attacks?** No. It accepts offline 41-feature CSV records and displays model predictions. There is no live sensor or firewall action.
23. **How do you reproduce evaluation?** Run `python scripts/evaluate.py`; it loads the saved tree/preprocessor, evaluates all KDDTest+ rows without refitting, and compares metrics to the recorded run.
24. **Why is the gap large?** The result is measured; the cause is not established. Attack subtype and feature distribution differences are hypotheses, not conclusions.
25. **What is an unseen attack subtype?** A test label name absent from training. Because the classifier predicts binary normal/attack, this is not an unseen binary class.

## Current environment caveat

The package index could not be resolved from the execution environment, so declared runtime dependencies were not installed and a real Streamlit server/browser demonstration was not verified here. Service-level saved-artifact prediction and tests passed. On a connected machine, install `requirements.txt` and start the app using the commands above.
