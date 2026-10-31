# Slide content

## 1. Title
Network Intrusion Detection Using a Decision Tree Implemented From Scratch
Student name: ____________________  |  Roll number: ____________________
Department: ____________________  |  Institution: ____________________
Course: ____________________  |  Faculty/guide: ____________________
Academic year: 2026–2027  |  Submission date: 25 October 2026

## 2. Problem statement
Network intrusion detection classifies network activity as normal or malicious. This project tests a custom supervised classifier on labeled NSL-KDD connection records. It is an offline benchmark prototype, not a live packet sensor or prevention system.

## 3. Objectives and scope
Implement CART, data parsing and preprocessing from scratch. Select tree depth with internal validation. Evaluate the complete official test split. Visualize data and results. Demonstrate saved-model predictions through Streamlit. Output is normal (0) or attack (1); original attack subtypes are not predicted.

## 4. Dataset
NSL-KDD. KDDTrain+: 125,973 rows. KDDTest+: 22,544 rows. 41 input features, 3 categorical and 38 numeric. Train class counts: 67,343 normal and 58,630 attack. No missing feature cells in either source file. Difficulty is excluded. Source: UNB Canadian Institute for Cybersecurity dataset page.

## 5. System architecture
KDDTrain+ → CSV loader → training-fitted preprocessor → custom CART → JSON tree/preprocessor. Internal validation selects depth. Full KDDTest+ is evaluated only after selection. Streamlit loads the saved pair for offline feature-only CSV inference.

## 6. Preprocessing
Numerical missing values use training medians (0.0 if all missing). Categorical vocabularies are learned on fit rows. Missing category ID 0; unknown category ID -1. Uploads do not refit. No scaling is needed for threshold-based tree splits.

## 7. Custom Decision Tree
Gini(S) = 1 − Σ p(c)². Split score is the weighted child Gini. Select the split with greatest impurity reduction. Numeric values use boundaries between distinct sorted values; categorical values use equality-versus-rest. Stops use depth, sample-size and positive-gain rules. Diagram is conceptual, not the fitted tree.

## 8. Algorithm implementation
Depth 10; minimum split 4; minimum leaf 2; impurity decrease 0.0. Majority class at a leaf is the prediction. Leaf class proportions are the displayed probabilities; they are not calibrated risk. Importance sums normalized weighted impurity reduction.

## 9. Exploratory analysis
Training only: normal/attack balance, original subtype frequencies, protocol and service counts. TCP is most frequent (102,689); neptune is the most frequent attack subtype (41,214); HTTP is the most common service (40,338). Descriptive counts are not test-set feature selection.

## 10. Experimental design
Seed 42. Stratified 80/20 split inside KDDTrain+. Candidate depths 2, 4, 6, 8 and 10. Select validation attack F1; ties by higher recall, then shallower depth. Fit final preprocessor/tree on all KDDTrain+. Evaluate all KDDTest+ records independently.

## 11. Model performance
Full KDDTest+ (n=22,544). TN 9,434; FP 277; FN 4,619; TP 8,214. Accuracy 0.7828; attack precision 0.9674; recall 0.6401; F1 0.7704; specificity 0.9715; balanced accuracy 0.8058; ROC AUC 0.7841.

## 12. Training and validation
Attack F1 by depth: train 0.9525, 0.9840, 0.9928, 0.9961, 0.9976; validation 0.9532, 0.9847, 0.9929, 0.9960, 0.9971. Their small gaps show no clear conventional train/validation overfit pattern over the tested depths. Independent test F1 is much lower.

## 13. Web application
Four views: Overview, Dataset Explorer, Model Performance, Predict Traffic. Feature-only 41-column upload, schema validation, saved preprocessing, predictions, leaf proportions and CSV export. No browser screenshot is included because real Streamlit startup could not be verified in this environment.

## 14. Limitations and future work
Historical benchmark; binary grouping loses subtype detail; test mix differs from training; 4,619 attacks were missed; validation/test gap cause is unknown. Future work: family-aware evaluation, investigate source-bytes importance, custom multiclass model, calibration study and separately designed live traffic integration.

## 15. Conclusion and questions
A reproducible custom Decision Tree and saved-artifact demonstration are available. Final test attack F1 is 0.7704; test recall is 0.6401. The prototype is not production prevention. Questions?

## References
- Canadian Institute for Cybersecurity, University of New Brunswick, “ISCX NSL-KDD dataset 2009,” https://www.unb.ca/cic/datasets/nsl.html.
- M. Tavallaee, E. Bagheri, W. Lu and A. Ghorbani, “A Detailed Analysis of the KDD CUP 99 Data Set,” submitted to CISDA, 2009.
- Starting project: https://github.com/Jenish045/network-anomaly-detection.
