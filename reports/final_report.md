# NETWORK INTRUSION DETECTION USING A DECISION TREE IMPLEMENTED FROM SCRATCH

## A Custom Machine Learning Approach to Binary Network Traffic Classification

**Student name:** [Enter student name]  
**Roll number:** [Enter roll number]  
**Department:** [Enter department]  
**Institution:** [Enter institution name]  
**Course / subject:** [Enter course or subject]  
**Faculty / project guide:** [Enter faculty or project guide]  
**Academic year:** 2026-2027  
**Submission date:** 25 October 2026

![Abstract network-topology motif for the title page.](assets/cover_art.png)

<!-- PAGEBREAK -->

# Abstract

Network intrusion detection seeks to identify connection records associated with malicious activity while limiting false alarms on normal traffic. This project implements an offline binary classifier using the NSL-KDD benchmark and a Decision Tree developed directly in Python. The loader validates 43-field rows, retains 41 connection features, maps normal to class 0 and every attack subtype to class 1, and keeps the original subtype separately for descriptive analysis. A custom preprocessor learns numerical medians and sorted categorical vocabularies from its fitting partition; a CART-style tree evaluates binary splits using Gini impurity reduction. Model depth is selected on a stratified internal 80/20 split of the official training file with seed 42, after which preprocessing and the selected tree are refit on all 125,973 training records. The saved model is evaluated on all 22,544 official test records. It produced TN=9,434, FP=277, FN=4,619 and TP=8,214; accuracy 0.7828, attack precision 0.9674, attack recall 0.6401, attack F1 0.7704 and ROC AUC 0.7841. Validation attack F1 at the selected depth was 0.9971, substantially above independent test F1; the experiment does not determine the cause of this generalization gap. A Streamlit application loads the saved JSON model and preprocessor for four-view exploration and feature-only CSV prediction. It is an educational benchmark demonstration, not a live packet sensor, firewall or attack-blocking product.

## Contents

1. Abstract
2. Introduction
3. Problem, objectives and scope
4. Dataset description
5. Exploratory data analysis
6. Data preprocessing
7. Custom Decision Tree algorithm
8. System architecture and software design
9. Experimental methodology
10. Evaluation metrics
11. Results and discussion
12. Generalization analysis
13. Streamlit application
14. Testing and reproducibility
15. Limitations and future work
16. Conclusion
References and attribution
Appendix A. Viva preparation notes

## List of figures

1. Training target distribution
2. Frequent original attack subtypes
3. Protocol types in training data
4. Most frequent destination services
5. Selected numerical feature distributions
6. Leakage-safe preprocessing workflow
7. Illustrative binary Decision Tree
8. Worked Gini split illustration
9. System architecture
10. Model-selection and final-evaluation workflow
11. Confusion matrix on the official test split
12. ROC curve from saved official-test scores
13. Training and validation attack F1 by candidate depth
14. Normalized custom-tree feature importance

## List of tables

1. Assignment objectives and evidence
2. NSL-KDD split summary
3. Representative NSL-KDD features
4. Selected training-only numerical summaries
5. Canonical source and script responsibilities
6. Verified model-selection protocol
7. Metric definitions
8. Official test metrics
9. Official test confusion counts
10. Internal train/validation candidate-depth results
11. Saved model configuration
12. Leading feature importances
13. Verification commands and outcomes

## Abbreviations and terminology

| Term | Meaning |
|---|---|
| AUC | Area under the receiver operating characteristic curve |
| CART | Classification and Regression Trees |
| FN / FP | False negative / false positive |
| F1 | Harmonic mean of precision and recall |
| Gini impurity | Measure of class mixture within a node |
| IDS | Intrusion Detection System |
| ROC | Receiver operating characteristic |
| TN / TP | True negative / true positive |
| NSL-KDD | Labeled network connection benchmark described by the Canadian Institute for Cybersecurity |

<!-- PAGEBREAK -->

# 1. Abstract

This project studies binary classification of labeled network connection records. It builds an educational classifier and exposes its behavior for code review and viva discussion. All metrics below describe the saved final model and the complete official KDDTest+ split, not the internal validation partition.

The system uses 41 connection features from headerless NSL-KDD text files. It implements loading, schema checks, preprocessing, tree construction, predictions, metrics and JSON persistence with Python's standard library. The central classifier is a custom CART-style binary Decision Tree. It evaluates numerical threshold and category-versus-rest splits using weighted child Gini impurity; maximum depth is selected by attack-class F1 on a stratified split of KDDTrain+ only. A fresh preprocessor and final tree are then fitted on all official training rows, and the untouched official test set is evaluated once.

On 22,544 test rows, the model classified 9,434 normal records and 8,214 attacks correctly, with 277 false alarms and 4,619 missed attacks. Accuracy was 78.28%, attack precision 96.74%, attack recall 64.01%, attack F1 77.04%, and ROC AUC 0.7841. Validation attack F1 reached 0.9971, a large gap from independent test F1. Seventeen original attack subtype labels occur in test but not training, but this experiment cannot establish that subtype composition caused the gap. The Streamlit dashboard loads the saved tree and matching preprocessing state for four interactive views and CSV predictions. The results demonstrate a complete from-scratch educational pipeline, while the limited attack recall and unresolved generalization gap prevent any claim of production readiness.

# 2. Introduction

## 2.1 Context

A network intrusion detection system (IDS) analyzes network activity and identifies behavior that may correspond to unauthorized access, disruption or misuse. Connection records summarize protocol, service, connection state, byte counts and short-window activity rates. A supervised classifier learns a decision rule from labeled examples and applies it to new records.

Machine learning is relevant because network behavior combines many attributes, and fixed signatures may not express every pattern in a benchmark. A Decision Tree is useful for this educational project because its conditions can be inspected, its split calculations are teachable, and the algorithm can be implemented without an external model-training library.

## 2.2 Scope

The software reads existing NSL-KDD connection records, learns a binary mapping from features to normal or attack, evaluates a saved model, and accepts small feature-only CSV uploads. It does not capture packets from an interface, reconstruct live sessions, inspect encrypted payloads, issue production alerts or block traffic. NSL-KDD is a historical benchmark; its performance is not evidence of effectiveness on modern operational networks.

# 3. Problem, objectives and scope

## 3.1 Problem statement

For each record, let x contain the 41 canonical connection features. The target y is 0 for the original normal label and 1 for every non-normal attack subtype. The task is to learn f(x) to predict y for an unseen record. The label and difficulty fields are not input features.

## 3.2 Objectives and evidence

| Assignment objective | Implemented component | Evidence |
|---|---|---|
| Load and validate the benchmark | src/network_anomaly_detection/data/dataset.py | 43-field validation, normalized labels, dataset validator |
| Prepare features without leakage | src/network_anomaly_detection/data/preprocessing.py | fitted medians and category maps saved to JSON |
| Implement a classifier from scratch | src/network_anomaly_detection/models/decision_tree.py | custom Gini, split search, tree construction and prediction |
| Select settings using validation only | src/network_anomaly_detection/evaluation/experiments.py | seeded stratified split and validation attack-F1 selection |
| Measure final performance | src/network_anomaly_detection/evaluation/metrics.py | confusion counts, metrics, ROC and AUC |
| Explain data/model behavior | src/network_anomaly_detection/visualization/ | training-only summaries and generated charts |
| Provide a user demonstration | app.py and src/network_anomaly_detection/dashboard/ | four Streamlit views and feature-only CSV prediction |
| Verify repeatability | tests/ and scripts/ | 43 tests and saved-artifact reevaluation |

Streamlit and Plotly support interaction and visualization; they do not implement the model's training or inference.

## 3.3 Implemented and proposed scope

Implemented: binary classification, the canonical 41-feature schema, training-only EDA, a saved custom tree/preprocessor, complete held-out test scoring, JSON artifacts and single-file CSV inference. Proposed: subtype prediction, live traffic capture, policy alerts, calibrated risk, contemporary external datasets and production deployment.

# 4. Dataset description

## 4.1 Source files and row structure

The project retains the NSL-KDD full training file KDDTrain+.txt and full test file KDDTest+.txt. The loader treats each source row as 43 headerless comma-separated fields: 41 predictors, one original target label and one difficulty value. Difficulty is excluded from the model matrix. The original target is normalized and converted to the binary y convention; subtype text remains available for EDA.

| Split | Records | Features | Normal | Attack |
|---|---:|---:|---:|---:|
| KDDTrain+ | 125,973 | 41 | 67,343 | 58,630 |
| KDDTest+ | 22,544 | 41 | 9,711 | 12,833 |

The training file contains 22 distinct non-normal subtype labels and test contains 37. Seventeen test subtype names are absent from training. This describes subtype vocabulary only: both binary classes occur in both partitions.

Verified SHA-256: KDDTrain+ `1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95`; KDDTest+ `fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84`.

## 4.2 Representative features

| Feature | Type | Meaning |
|---|---|---|
| duration | Numerical | Connection length in seconds |
| protocol_type | Categorical | Protocol such as TCP, UDP or ICMP |
| service | Categorical | Network service at the destination |
| flag | Categorical | Connection state/status category |
| src_bytes | Numerical | Bytes sent from source to destination |
| dst_bytes | Numerical | Bytes sent from destination back to source |
| logged_in | Numerical indicator | Whether the connection achieved a logged-in state |
| count | Numerical count | Recent connections to the same host in the feature window |
| serror_rate | Numerical rate | Rate of recent connections with SYN errors |
| dst_host_count | Numerical count | Recent connections sharing the destination host |

The schema contains three categorical fields (protocol_type, service and flag) and 38 numerical fields. Encoded category IDs are bookkeeping values, not an ordinal scale.

## 4.3 Benchmark limitations and attribution

The dataset source describes NSL-KDD as a benchmark that may not perfectly represent existing networks, while noting that the full train/test files are manageable for reproducible evaluation. This project scores all rows in the supplied official test split but does not infer contemporary operational performance from that result. Redistribution must retain the attribution and associated-paper citation required by the Canadian Institute for Cybersecurity page [1].

# 5. Exploratory data analysis

All EDA summaries and figures here use KDDTrain+ only. Official test labels were not used for feature selection, depth selection or preprocessing decisions. Original subtype labels remain distinct in descriptive summaries; the model target is binary.

![Figure 1. Binary normal and attack counts in official KDDTrain+. All non-normal labels are grouped as attack for model training.](assets/class_distribution.png)

KDDTrain+ contains 67,343 normal records and 58,630 attacks (53.46% and 46.54%). This is a modest class imbalance; accuracy must still be interpreted with class-specific recall and false-negative counts.

![Figure 2. Twelve most frequent original attack subtype labels in training. The model predicts only normal versus attack.](assets/attack_label_distribution.png)

Neptune is the most frequent training attack subtype (41,214 rows), followed by satan (3,633) and ipsweep (3,599). Frequency alone does not establish predictive importance.

![Figure 3. Protocol type counts in the official training split.](assets/protocol_distribution.png)

TCP accounts for 102,689 rows, UDP for 14,993 and ICMP for 8,291. These are category frequencies, not protocol-specific attack rates.

![Figure 4. Fifteen most frequent destination service categories in training; remaining categories are omitted for readability.](assets/service_distribution.png)

HTTP (40,338) and private (21,853) are the most common service values. The long tail contains rare service categories.

![Figure 5. Training-only histograms for duration, source bytes, destination bytes and count. Exact zeros are separate; positive values use powers-of-ten ranges.](assets/numerical_distributions.png)

The numeric features have different scales and distributions. Source/destination bytes have very large maxima but medians of 44 and 0, respectively, demonstrating strong right skew. Duration has median 0 and maximum 42,908 seconds. Count has median 14 and maximum 511. Explicit log-width bins show orders of magnitude without replacing missing values or hiding exact-zero mass.

| Feature | Count | Missing | Minimum | Maximum | Mean | Median |
|---|---:|---:|---:|---:|---:|---:|
| duration | 125,973 | 0 | 0 | 42,908 | 287.14 | 0 |
| src_bytes | 125,973 | 0 | 0 | 1,379,963,888 | 45,566.74 | 44 |
| dst_bytes | 125,973 | 0 | 0 | 1,309,937,401 | 19,779.11 | 0 |
| count | 125,973 | 0 | 0 | 511 | 84.11 | 14 |

Statistics use observed training values only. Missing cells are counted separately and not treated as zero. The raw files contain no missing feature cells. EDA records 9 repeated training feature/target rows and 3 repeated test feature/target rows.

# 6. Data preprocessing

## 6.1 Loading and validation

The raw files are headerless CSV. data/dataset.py checks the 43-field row width, parses 41 features according to canonical types, normalizes the original label and validates difficulty. Empty strings and the configured missing token become None. Malformed widths, invalid numeric strings and non-finite values produce contextual errors.

## 6.2 Numeric and categorical transformations

FeaturePreprocessor.fit in data/preprocessing.py learns a median per numerical feature from supplied fitting rows. If all fitting values are missing, the documented fallback is 0.0. Transform reuses the saved median for a missing numeric value; it does not learn from validation, test or uploaded data.

Each categorical feature receives a sorted vocabulary learned from fitting rows. Known values map deterministically to positive identifiers; missing values map to 0 and unseen values to -1. The tree receives feature types and applies equality-versus-rest categorical splits, never ordering arbitrary IDs.

No standardization is used. Numeric tree splits compare a feature against thresholds; monotone unit scaling preserves row order and partitions when thresholds are correspondingly transformed. Scaling would add state without being needed by this implementation.

## 6.3 Leakage controls

For selection, only internal training rows are passed to fit; validation rows are transformed using that state. After selection, a fresh preprocessor is fitted on all official training rows for the final model. KDDTest+ and uploads are transform-only. The label and difficulty fields are outside the 41-feature input.

![Figure 6. Preprocessing stages and the boundary between fit-only data and transform-only validation, test and upload data.](assets/preprocessing_workflow.png)

# 7. Custom Decision Tree algorithm

## 7.1 Tree structure

A tree begins at a root and applies a feature condition. Each internal node has a binary split and two branches. A path terminates in a leaf holding class counts and a prediction. For this task, classes are normal (0) and attack (1). It is CART-style in binary recursive partitioning and Gini-based split selection; it is not a third-party CART estimator.

![Figure 7. Illustrative binary Decision Tree conditions. These example thresholds/categories do not depict the saved tree structure.](assets/decision_tree_concept.png)

## 7.2 Gini impurity

For a node S with class proportions p_c:

$$
Gini(S) = 1 - sum over classes c of p_c squared
$$

For the two-class case:

$$
Gini(S) = 1 - p_normal squared - p_attack squared
$$

A pure node has proportions (1, 0) or (0, 1), so impurity is 0. A balanced node has proportions (0.5, 0.5), giving 1 - 0.25 - 0.25 = 0.5. Lower impurity means a more concentrated class mixture.

## 7.3 Weighted impurity and gain

For a split of N rows into left child L and right child R:

$$
Gini_split = (N_L / N) * Gini(L) + (N_R / N) * Gini(R)
$$

The sample-count weights represent the remaining impurity for a randomly chosen parent row. The reduction is:

$$
Gain = Gini(parent) - Gini_split
$$

The implementation selects the valid candidate with greatest gain and splits only when gain is positive and not below min_impurity_decrease.

![Figure 8. Explanatory 4-normal/4-attack parent split into 3/1 and 1/3 children; weighted gain is 0.125.](assets/gini_split_illustration.png)

For this explanatory example, parent Gini is 0.5. Each four-row child has impurity 1 - 0.75² - 0.25² = 0.375. Weighted child impurity is (4/8 × 0.375) + (4/8 × 0.375) = 0.375, so gain is 0.5 - 0.375 = 0.125. These are not observed experiment counts.

## 7.4 Candidate splits and tree growth

For numerical features, the model sorts row indices and scans adjacent values. It considers only distinct boundaries whose two groups meet min_samples_leaf. The threshold is the midpoint; a floating-point fallback to the lower endpoint preserves the same partition when no representable midpoint exists. Cumulative class counts score boundaries without rebuilding each candidate partition. The pre-sorted orders are partitioned for children.

For categorical features, counts are grouped by category and each category is compared against all remaining categories. A deterministic sort of categories ensures stable tie behavior. Category IDs are nominal and are not compared as magnitudes.

Construction stops at max_depth, below min_samples_split, on a pure node, without a valid split, or when the best gain is non-positive/below the configured minimum. Each candidate must satisfy minimum leaf size. A leaf predicts its majority class; a tie resolves to normal (0).

At prediction, a row follows numeric <= threshold or categorical == value tests to a leaf. predict_proba returns the normal/attack proportions among fitting rows at that leaf. These are not calibrated real-world risk estimates.

Feature importance accumulates each split's sample-weighted impurity reduction by feature and normalizes the totals [3]. This ranking is descriptive, not causal; it can reflect the training distribution and candidate split opportunities.

## 7.5 Concise training pseudocode

    fit(rows, targets):
        validate schema and binary targets
        order row indices by each numerical feature
        build(indices, ordered_indices, depth=0)

    build(indices, ordered_indices, depth):
        leaf = majority class and counts
        if depth limit, small node, or pure node: return leaf
        best = none
        for each feature:
            if numerical: scan distinct sorted boundaries using cumulative class counts
            else: group counts and test category versus rest
            retain valid candidate with greatest weighted Gini reduction
        if no candidate or gain is non-positive / below minimum: return leaf
        partition row indices and numeric orderings left/right
        accumulate sample-weighted gain
        recursively build both children
        return split node

models/decision_tree.py implements the classifier. utils/serialization.py persists validated tree and preprocessing metadata as JSON rather than pickle/joblib.

## 7.6 From-scratch boundary

The repository directly implements Gini impurity, weighted split scoring, candidate search, tree construction, leaf decisions, probability proportions and feature importance. Streamlit provides interaction and Plotly provides visualization; neither supplies model fitting or prediction.

# 8. System architecture and software design

![Figure 9. Training, evaluation, saved-artifact and CSV-inference components in the current repository.](assets/architecture_diagram.png)

scripts/train.py loads KDDTrain+, selects depth internally, fits the final preprocessor/tree, evaluates KDDTest+, writes JSON artifacts and generates plots. scripts/evaluate.py reloads the saved pair and scores the complete test split without fitting. app.py loads saved artifacts through dashboard services. Startup does not train or evaluate all test rows; an explicit dashboard action can request reevaluation.

| Canonical path | Responsibility |
|---|---|
| src/network_anomaly_detection/data/dataset.py | 43-field parsing, schema, labels and feature separation |
| src/network_anomaly_detection/data/preprocessing.py | fit-only medians and category state; deterministic transform |
| src/network_anomaly_detection/models/decision_tree.py | split search, tree, prediction and importance |
| src/network_anomaly_detection/evaluation/experiments.py | stratified split, depth selection and final evaluation |
| src/network_anomaly_detection/evaluation/metrics.py | confusion, classification metrics, ROC and AUC |
| src/network_anomaly_detection/visualization/eda.py | standard-library training-only summaries |
| src/network_anomaly_detection/visualization/plots.py | plots from saved metrics and training summaries |
| src/network_anomaly_detection/utils/serialization.py | JSON model and preprocessor persistence |
| src/network_anomaly_detection/dashboard/services.py | artifact checks, predictions, CSV output and optional reevaluation |
| src/network_anomaly_detection/dashboard/uploads.py | upload size, shape, header and numeric validation |
| scripts/train.py / evaluate.py / validate_dataset.py | training, independent evaluation and data validation |
| app.py | four-view Streamlit interface |

The removed notebook/legacy packages are not part of the supported project tree. The original LICENSE, attribution, cleanup manifest and external backup retain provenance.

# 9. Experimental methodology

The run uses seed 42 and validation_fraction 0.2 for a stratified internal split of 125,973 KDDTrain+ rows: 100,778 internal training rows and 25,195 validation rows. Candidate maximum depths are 2, 4, 6, 8 and 10; min_samples_split=4, min_samples_leaf=2 and min_impurity_decrease=0.0 are fixed.

The implementation grows one nested candidate tree to depth 10 on internal training, then evaluates predictions truncated at candidate depths. This shared fit is recorded in experiment metadata. Selection maximizes validation attack F1; ties use attack recall and then shallower depth. The majority baseline predicts normal for each validation row. It has 0.5346 accuracy and 0.0000 attack F1, showing why accuracy is inadequate alone.

After selection, a new preprocessor and final tree are fitted on all KDDTrain+. Only then is untouched KDDTest+ transformed and evaluated. Metadata records test_split_used_for_selection=false. The test set does not choose depth or preprocessing state.

![Figure 10. Validation-only selection followed by refitting on all training data and evaluation of the untouched official test split.](assets/evaluation_workflow.png)

| Protocol item | Verified value |
|---|---|
| Seed | 42 |
| Internal split | Stratified 80/20 |
| Internal training | 100,778 rows |
| Internal validation | 25,195 rows |
| Candidate depths | 2, 4, 6, 8, 10 |
| Selection metric | Validation attack-class F1 |
| Tie break | Higher attack recall, then shallower depth |
| Test labels used for selection | No |

# 10. Evaluation metrics

The positive class is attack (1); normal (0) is negative. True positive (TP) means attack correctly called attack; false negative (FN) means attack called normal; true negative (TN) means normal correctly called normal; false positive (FP) means normal called attack.

| Metric | Definition | Interpretation |
|---|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Fraction of all records correct |
| Attack precision | TP / (TP + FP) | Share of attack predictions that are attacks |
| Attack recall / sensitivity | TP / (TP + FN) | Share of actual attacks detected |
| Attack F1 | 2 × precision × recall / (precision + recall) | Harmonic balance of precision and recall |
| Specificity | TN / (TN + FP) | Share of normal records correctly rejected |
| False-positive rate | FP / (FP + TN) = 1 - specificity | Normal records incorrectly alerted |
| False-negative rate | FN / (FN + TP) = 1 - recall | Attacks missed as normal |
| Balanced accuracy | (recall + specificity) / 2 | Mean of class recalls |
| Macro F1 | Mean of normal and attack F1 | Equal class weight in F1 aggregation |

High precision reduces false alarms among alerts; high recall reduces missed attacks. Both matter: an alert stream dominated by false positives is difficult to use, while false negatives leave malicious records undetected. Accuracy alone hides these different costs. The ROC curve plots true-positive rate against false-positive rate over thresholds on leaf attack proportions. AUC summarizes ranking, not an operational threshold.

# 11. Results and discussion

The saved experiment and final metric JSON agree on settings, row count and metric values. Independent evaluation of the saved pair reproduced the metrics over all 22,544 test rows. Confusion counts sum to the test support.

| Official-test metric | Value |
|---|---:|
| Accuracy | 0.7828 |
| Attack precision | 0.9674 |
| Attack recall | 0.6401 |
| Attack F1 | 0.7704 |
| Specificity | 0.9715 |
| False-positive rate | 0.0285 |
| False-negative rate | 0.3599 |
| Balanced accuracy | 0.8058 |
| Macro F1 | 0.7822 |
| ROC AUC | 0.7841 |

![Figure 11. Confusion matrix on all 22,544 official test records. Rows are actual classes; columns are predictions.](assets/confusion_matrix.png)

| Actual class | Predicted normal | Predicted attack | Row total |
|---|---:|---:|---:|
| Normal | TN = 9,434 | FP = 277 | 9,711 |
| Attack | FN = 4,619 | TP = 8,214 | 12,833 |
| Column total | 14,053 | 8,491 | 22,544 |

Attack precision is 96.74% and there are 277 normal false alarms. Attack recall is 64.01%; 4,619 attacks are missed. Thus the model is selective when it predicts attack but misses a substantial portion of actual attacks.

![Figure 12. Saved ROC points from scores generated by the custom model on the complete official test split.](assets/roc_curve.png)

The AUC is 0.7841, indicating useful but imperfect ranking separation across thresholds. It does not remove the need to choose a threshold based on false-alarm and missed-attack costs.

| Depth | Train attack F1 | Validation attack F1 | Train accuracy | Validation accuracy | Validation attack recall |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.9525 | 0.9532 | 0.9564 | 0.9572 | 0.9377 |
| 4 | 0.9840 | 0.9847 | 0.9852 | 0.9859 | 0.9780 |
| 6 | 0.9928 | 0.9929 | 0.9933 | 0.9933 | 0.9958 |
| 8 | 0.9961 | 0.9960 | 0.9964 | 0.9962 | 0.9966 |
| 10 | 0.9976 | 0.9971 | 0.9978 | 0.9973 | 0.9976 |

![Figure 13. Attack-class F1 across candidate depths on internal training and validation partitions of KDDTrain+.](assets/depth_comparison.png)

Depth 10 maximizes validation attack F1. The internal scores do not reveal the lower independent-test result and must not be presented as external generalization evidence.

| Saved model setting | Value |
|---|---:|
| Maximum depth | 10 |
| Minimum samples to split | 4 |
| Minimum samples per leaf | 2 |
| Minimum impurity decrease | 0.0 |
| Training sample count | 125,973 |

![Figure 14. Largest normalized sample-weighted Gini-reduction importances from the saved custom tree.](assets/feature_importance.png)

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | src_bytes | 0.7434 |
| 2 | service | 0.1437 |
| 3 | dst_host_same_srv_rate | 0.0303 |
| 4 | dst_bytes | 0.0222 |
| 5 | hot | 0.0217 |
| 6 | logged_in | 0.0103 |
| 7 | protocol_type | 0.0044 |
| 8 | dst_host_srv_count | 0.0043 |
| 9 | duration | 0.0037 |
| 10 | dst_host_srv_diff_host_rate | 0.0034 |
| 11 | dst_host_rerror_rate | 0.0032 |
| 12 | flag | 0.0024 |

Source bytes dominate this fitted tree's importance. It is a learned split summary, not proof of causation or future utility.

# 12. Generalization analysis

Underfitting occurs when a rule is too simple to capture useful patterns; overfitting occurs when training performance captures idiosyncrasies that do not transfer. Across candidate depths, training and internal-validation attack F1 remain close. At depth 10 they are 0.9976 and 0.9971, a difference of about 0.0006. The tested sequence does not show a clear conventional train-validation overfit pattern.

Independent test attack F1 is 0.7704, about 0.2267 lower than validation F1. This is a substantial generalization gap despite similar internal scores. Seventeen original attack subtypes in test are absent from training, but the target remains binary. The experiment does not prove subtype composition caused the decline. Distribution differences or benchmark construction are hypotheses requiring further analysis.

Maximum depth, minimum split size, minimum leaf size and minimum impurity reduction control complexity. Future studies can vary them using training-only validation and evaluate a frozen protocol on an additional independent dataset or family-aware split. The official test labels should remain reserved.

# 13. Streamlit application and demonstration

The four views are:

1. **Overview:** benchmark statistics, model settings, saved held-out metrics and offline limitation.
2. **Dataset Explorer:** training-only class, subtype, protocol, service and numerical distributions; a table of count, missing, minimum, maximum, mean and median; selectable histograms.
3. **Model Performance:** saved metrics, test confusion matrix and ROC, internal depth results, importance and validation/test comparison.
4. **Predict Traffic:** exactly 41 canonical features; header/value validation; saved missing/unseen-category policies; predictions, leaf proportions and downloadable CSV.

Artifact services validate model/preprocessor schemas and experiment/metric metadata. Startup loads JSON and does not retrain. A separate user action can recalculate full-test metrics. Upload data never refits preprocessing. Leaf proportions are not calibrated real-world risks.

Streamlit AppTest visited all four views without application exceptions. A valid five-row sample CSV produced predictions; malformed two-column input was rejected. A live browser review was unavailable because local socket access was denied by the sandbox. No application screenshot is included; charts here are generated from real data/artifacts rather than fabricated UI captures.

# 14. Testing and reproducibility

Tests cover configuration, parsing, missing/unknown values, Gini, numeric/categorical split behavior, deterministic selection, metrics/ROC, serialization, artifact compatibility, upload validation, probabilities and full-test reevaluation with saved artifacts.

| Verification command or check | Result |
|---|---|
| .venv\Scripts\python.exe -m unittest discover -s tests -v | Passed: 43 tests |
| .venv\Scripts\python.exe -m compileall -q src scripts tests | Passed |
| .venv\Scripts\python.exe scripts/validate_dataset.py | Passed: counts and hashes verified |
| .venv\Scripts\python.exe scripts/evaluate.py | Passed: exact metric match on 22,544 rows |
| .venv\Scripts\python.exe -m pip check | Passed: no broken requirements |
| NumPy import and ndarray diagnostic | Passed in project .venv; NumPy is transitive and not imported by project code |
| Standalone Plotly Heatmap | Passed in project .venv |
| Prohibited-import AST scan | Passed: no project-owned prohibited imports |
| Streamlit AppTest | Passed: four views, valid sample prediction, malformed CSV handling |
| Live server / browser visual review | Blocked: sandbox denied local socket access |
| scripts/train.py | Not run; the model was not retrained for this report |

Reproducibility is supported by seed 42, row counts and raw-file hashes, saved selected settings, preprocessing metadata, model JSON, experiment record and final metrics. The model and preprocessor were not modified to generate this report. The default user Python has a Streamlit/Starlette import mismatch; the project virtual environment contains the declared Streamlit 1.58.0 and Plotly 6.8.0.

# 15. Limitations and future work

- NSL-KDD is historical and is not guaranteed to represent current network traffic.
- The model predicts normal versus attack, not specific subtypes.
- Attack recall is 0.6401, with 4,619 test attacks missed.
- Internal validation F1 is much higher than independent test F1; this experiment does not determine why.
- A single tree can depend on benchmark composition and selected split conditions.
- Leaf proportions are not calibrated probabilities.
- Impurity importance is descriptive, not causal.
- The app processes supplied records; it does not capture or block live traffic.
- The sandbox prevented a live browser review, so no screenshot-based visual claim is made.

Proposed future work includes family/time-aware tests, error analysis by subtype, controlled tree-constraint studies, a custom multiclass extension, calibration on suitable held-out data and evaluation on contemporary labeled datasets. Live integration would require a separate capture, privacy, security and evaluation design. None of these extensions is implemented.

# 16. Conclusion

The project delivers a custom binary Decision Tree, leakage-aware preprocessing, seeded validation-based depth selection, independent evaluation on all official KDDTest+ records, JSON artifacts, visual analysis, automated tests and a four-view Streamlit interface. Test accuracy is 0.7828 and attack F1 is 0.7704. Precision is high (0.9674), recall is lower (0.6401), and test performance is substantially below internal validation. This is an inspectable educational workflow, not a production intrusion detector. Its measured limitations are part of the result.

<!-- PAGEBREAK -->

# References and attribution

1. Canadian Institute for Cybersecurity, University of New Brunswick. “ISCX NSL-KDD dataset 2009.” https://www.unb.ca/cic/datasets/nsl.html. The page lists the full train/test text files, describes benchmark limitations and requires dataset and associated-paper attribution on redistribution. Accessed 25 October 2026.
2. Tavallaee, M., Bagheri, E., Lu, W. and Ghorbani, A. “A Detailed Analysis of the KDD CUP 99 Data Set.” Submitted to the Second IEEE Symposium on Computational Intelligence for Security and Defense Applications (CISDA), 2009. Citation as listed by the NSL-KDD source page.
3. Breiman, L., Friedman, J. H., Olshen, R. A. and Stone, C. J. Classification and Regression Trees. Wadsworth & Brooks/Cole Advanced Books & Software, 1984.
4. Upadhyay, Jenish. network-anomaly-detection, original starting repository: https://github.com/Jenish045/network-anomaly-detection. The original MIT license and notice remain in LICENSE.

The current implementation adapts the original project. Follow institutional rules for any required disclosure of AI-assisted development; no personal declaration is invented.

# Appendix A. Viva preparation notes

**Why exclude difficulty?** It is not one of the 41 canonical predictors. Including it changes the intended input schema and may expose annotation-related information.

**Why fit medians on training rows only?** Using validation or test values would allow evaluation data to affect learned preprocessing. The saved median is reused unchanged.

**Why are category identifiers not ordered?** They are stable IDs only. Categorical splitting tests equality against one category, not whether one ID is greater than another.

**Why is standardization unnecessary?** Numeric threshold splits depend on ordering. A monotone rescaling preserves the partitions when thresholds change consistently.

**What is a false negative?** An attack predicted as normal. KDDTest+ contains 4,619 such cases, contributing to recall 0.6401.

**Why can precision be high while recall is lower?** Most attack predictions are correct, yet many actual attacks are missed. Their denominators differ.

**Did the experiment overfit?** Internal train/validation scores are close over the tested depths. The lower test score still indicates a generalization gap; the cause is unresolved.

**What does predict_proba mean here?** Class proportions in the reached training leaf, not a calibrated real-world intrusion probability.

**What does the application do?** It explores saved results and predicts supplied feature-only CSVs. It does not capture packets or block connections.

**What next experiment is reasonable?** Use training-only validation to test controlled complexity settings, analyze errors by subtype, then evaluate a frozen procedure on an additional modern dataset.
