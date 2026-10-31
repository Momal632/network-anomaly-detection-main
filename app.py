"""Streamlit entry point for the custom NSL-KDD intrusion classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import plotly.graph_objects as go

from src.network_anomaly_detection.config import EXPERIMENT_PATH, FINAL_METRICS_PATH, MODEL_PATH, PREPROCESSOR_PATH
from src.network_anomaly_detection.dashboard.services import (
    ArtifactError, load_app_artifacts, prediction_csv,
    prediction_summary, predict_rows, recalculate_official_test, sample_feature_csv,
)
from src.network_anomaly_detection.dashboard.uploads import UploadValidationError, parse_feature_csv
from src.network_anomaly_detection.data.dataset import load_nsl_kdd

st.set_page_config(page_title="Network Intrusion Detection System", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1380px; padding-top: 2rem; padding-bottom: 3rem;}
div[data-testid="stMetric"] {
    background: var(--secondary-background-color);
    color: var(--text-color);
    border: 1px solid color-mix(in srgb, var(--text-color) 14%, transparent);
    padding: 1rem;
    border-radius: 12px;
}
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] div[data-testid="stMetricValue"],
div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
    color: var(--text-color);
}
.small-note {color:var(--text-color); font-size:.92rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the saved decision tree and fitted preprocessor…")
def cached_artifacts(model_path: str, preprocessor_path: str, experiment_path: str, metrics_path: str):
    return load_app_artifacts(Path(model_path), Path(preprocessor_path), Path(experiment_path), Path(metrics_path))

@st.cache_data(show_spinner="Loading official training-set summaries…")
def cached_training_summary():
    eda_path = PROJECT_ROOT / "artifacts" / "metrics" / "training_eda.json"
    if eda_path.is_file():
        with eda_path.open("r", encoding="utf-8") as source:
            return json.load(source)
    from src.network_anomaly_detection.visualization.eda import summarize_dataset
    return summarize_dataset(load_nsl_kdd(PROJECT_ROOT / "data" / "raw" / "KDDTrain+.txt"))

@st.cache_data(show_spinner="Comparing original attack subtype labels for descriptive context…")
def cached_unseen_attack_subtypes():
    from src.network_anomaly_detection.config import TEST_DATA_PATH, TRAIN_DATA_PATH
    train = load_nsl_kdd(TRAIN_DATA_PATH)
    test = load_nsl_kdd(TEST_DATA_PATH)
    train_attacks = {label for label, target in zip(train.labels, train.targets) if target == 1}
    test_attacks = {label for label, target in zip(test.labels, test.targets) if target == 1}
    return sorted(test_attacks - train_attacks)

st.sidebar.title("Network IDS")
st.sidebar.caption("Custom binary Decision Tree · NSL-KDD benchmark")
page = st.sidebar.radio("Navigate", ["Overview", "Dataset Explorer", "Model Performance", "Predict Traffic"])
st.sidebar.divider()
st.sidebar.caption("Offline benchmark demonstration. This app does not inspect live packets or block traffic.")

try:
    artifacts = cached_artifacts(str(MODEL_PATH), str(PREPROCESSOR_PATH), str(EXPERIMENT_PATH), str(FINAL_METRICS_PATH))
except ArtifactError as error:
    st.title("Network Intrusion Detection System")
    st.error(str(error))
    st.info("From the project root, install dependencies and run `python scripts/train.py`, then restart Streamlit to reload artifacts.")
    st.stop()

experiment, record = artifacts.experiment, artifacts.metrics_record
metrics = record["metrics"]
params = experiment["selected_parameters"]

def metric_card(label: str, key: str, percentage: bool = True):
    value = metrics.get(key)
    st.metric(label, f"{value:.2%}" if percentage and isinstance(value, (int, float)) else (f"{value:.4f}" if isinstance(value, (int, float)) else "Unavailable"))

def show_roc(roc: dict, title: str):
    if not roc or not roc.get("false_positive_rate") or not roc.get("true_positive_rate"):
        st.info(roc.get("undefined_reason", "ROC data is unavailable in the saved metrics."))
        return
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roc["false_positive_rate"], y=roc["true_positive_rate"], mode="lines+markers", name="ROC"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"dash": "dash", "color": "#8995a5"}))
    fig.update_layout(title=title, xaxis_title="False-positive rate", yaxis_title="True-positive rate", height=420, margin={"t": 55, "b": 40})
    st.plotly_chart(fig, width="stretch")

def show_cm(counts: dict):
    matrix = [[counts["TN"], counts["FP"]], [counts["FN"], counts["TP"]]]
    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=["Predicted normal", "Predicted attack"],
        y=["Actual normal", "Actual attack"],
        text=matrix,
        texttemplate="%{text:,}",
        textfont={"color": "#172033", "size": 16},
        colorscale=[[0, "#edf3f8"], [1, "#8fb7d4"]],
        showscale=False,
        hovertemplate="%{y} · %{x}: %{z:,}<extra></extra>",
    ))
    fig.update_layout(
        title="Confusion matrix — full official KDDTest+",
        xaxis_title="Predicted class", yaxis_title="Actual class",
        height=350, margin={"t": 55, "b": 55, "l": 25, "r": 20},
    )
    st.plotly_chart(fig, width="stretch")

if page == "Overview":
    st.title("Network Intrusion Detection System")
    st.subheader("Network traffic classification using a Decision Tree implemented from scratch in Python.")
    st.write("A network intrusion detector classifies connection records as normal or attack. This project demonstrates a **binary supervised classifier** trained on the NSL-KDD benchmark; class 0 is normal traffic and class 1 is attack traffic.")
    train_rows = experiment.get("datasets", {}).get("training", {}).get("rows")
    test_rows = experiment.get("datasets", {}).get("test", {}).get("rows")
    if record.get("row_count") != test_rows or experiment.get("selected_parameters") != record.get("selected_parameters"):
        st.warning("Model and recorded evaluation metadata do not fully agree. Regenerate artifacts with `python scripts/train.py` before presenting these results.")
    cols = st.columns(4)
    cols[0].metric("Official training rows", f"{train_rows:,}" if train_rows is not None else "Unavailable")
    cols[1].metric("Official test rows", f"{test_rows:,}" if test_rows is not None else "Unavailable")
    cols[2].metric("Input features", len(artifacts.model.feature_names))
    cols[3].metric("Selected tree depth", artifacts.model.max_depth)
    cols = st.columns(5)
    for col, label, key in zip(cols, ["Test accuracy", "Attack precision", "Attack recall", "Attack F1", "ROC AUC"], ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        if key == "roc_auc":
            auc = metrics.get("roc", {}).get("auc")
            col.metric(label, f"{auc:.4f}" if auc is not None else "Unavailable")
            continue
        with col: metric_card(label, key)
    st.markdown(f"**Selected settings:** max depth {params['max_depth']}, minimum split {params['min_samples_split']}, minimum leaf {params['min_samples_leaf']}, minimum impurity decrease {params['min_impurity_decrease']}.")
    st.caption(f"Experiment run: {experiment.get('timestamp_utc', 'timestamp not recorded')} · Metrics: {record.get('evaluation_split', 'saved evaluation split')}")
    st.info("Use Dataset Explorer to inspect training-only distributions, Model Performance to review held-out results, or Predict Traffic to upload 41 feature columns.")
    st.warning("Offline benchmark demonstration only. It does not capture live packets, block attacks, or guarantee performance on real network traffic.")

elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    st.caption("All distributions and numerical summaries below come from the official KDDTrain+ training split. The test labels are not used for exploration or feature selection.")
    try:
        eda = cached_training_summary()
    except (OSError, ValueError) as error:
        st.error(f"Training dataset summary is unavailable: {error}")
        st.stop()
    a, b, c = st.columns(3)
    a.metric("Training records", f"{eda['rows']:,}")
    b.metric("Input features", eda["feature_count"])
    bclass = eda["binary_class_distribution"]
    c.metric("Original attack subtypes", len(eda["attack_label_distribution"]))
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Bar(x=list(bclass), y=list(bclass.values()), marker_color=["#4c8c70", "#c66b55"]))
        fig.update_layout(title="Binary target distribution — training split", xaxis_title="Class", yaxis_title="Records")
        st.plotly_chart(fig, width="stretch")
    with right:
        protocols = eda["protocol_distribution"]
        fig = go.Figure(go.Bar(x=list(protocols), y=list(protocols.values()), marker_color="#3975a8"))
        fig.update_layout(title="Protocol types — training split", xaxis_title="Protocol", yaxis_title="Records")
        st.plotly_chart(fig, width="stretch")
    left, right = st.columns(2)
    with left:
        labels = list(eda["attack_label_distribution"].items())[:12]
        fig = go.Figure(go.Bar(x=[v for _, v in labels], y=[k for k, _ in labels], orientation="h", marker_color="#c66b55"))
        fig.update_layout(title="Most frequent original labels — training split", xaxis_title="Records", yaxis={"autorange": "reversed"}, height=460)
        st.plotly_chart(fig, width="stretch")
    with right:
        services = list(eda["service_distribution"].items())[:12]
        fig = go.Figure(go.Bar(x=[v for _, v in services], y=[k for k, _ in services], orientation="h", marker_color="#6b80a0"))
        fig.update_layout(title="Most frequent services — training split", xaxis_title="Records", yaxis={"autorange": "reversed"}, height=460)
        st.plotly_chart(fig, width="stretch")
    numerical = eda.get("numerical_features", {})
    if numerical:
        st.subheader("Numerical feature summaries")
        summary_rows = [{
            "Feature": name,
            "Count": values["count"],
            "Missing": values["missing"],
            "Minimum": values["minimum"],
            "Maximum": values["maximum"],
            "Mean": values["mean"],
            "Median": values["median"],
        } for name, values in numerical.items()]
        st.dataframe(summary_rows, hide_index=True, width="stretch")
        feature = st.selectbox("Numerical feature histogram", list(numerical), index=list(numerical).index("src_bytes") if "src_bytes" in numerical else 0)
        histogram = numerical[feature]["histogram"]
        nonempty = [(label, count) for label, count in zip(histogram["bin_labels"], histogram["counts"]) if count]
        if nonempty:
            fig = go.Figure(go.Bar(
                x=[label for label, _ in nonempty], y=[count for _, count in nonempty],
                marker_color="#3975a8",
                hovertemplate="Range: %{x}<br>Training records: %{y:,}<extra></extra>",
            ))
            fig.update_layout(
                title=f"{feature} distribution — training split",
                xaxis_title=f"{feature} range", yaxis_title="Training records (log scale)",
                yaxis_type="log", height=400, margin={"t": 55, "b": 110},
            )
            fig.update_xaxes(tickangle=-45)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info(f"No observed training values are available to plot for {feature}.")
        st.caption("Histogram counts use the saved training-only summary. Empty bins are omitted on the logarithmic count axis; missing feature values are reported separately and are not imputed for exploration.")
    st.write("The training split has a substantial class imbalance and is dominated by a few connection services and attack subtypes. Original labels are preserved for descriptive summaries; the model target groups every non-normal subtype into attack. Difficulty is excluded from the model features.")

elif page == "Model Performance":
    st.title("Model Performance")
    st.caption("Final results are from the complete official KDDTest+ split. Model selection used only an internal stratified split of KDDTrain+.")
    names = [("Accuracy", "accuracy"), ("Attack precision", "precision"), ("Attack recall", "recall"), ("Attack F1", "f1"), ("Specificity", "specificity"), ("Balanced accuracy", "balanced_accuracy"), ("False-positive rate", "false_positive_rate"), ("False-negative rate", "false_negative_rate")]
    for offset in (0, 4):
        cols = st.columns(4)
        for col, (label, key) in zip(cols, names[offset:offset+4]):
            with col: metric_card(label, key)
    cols = st.columns(3)
    cols[0].metric("ROC AUC", f"{metrics['roc']['auc']:.4f}" if metrics.get("roc", {}).get("auc") is not None else "Unavailable")
    for col, key in zip(cols[1:], ["TN", "FP"]): col.metric(key, f"{metrics['confusion_matrix'][key]:,}")
    st.write(f"False negatives: **{metrics['confusion_matrix']['FN']:,}** · True positives: **{metrics['confusion_matrix']['TP']:,}**")
    show_cm(metrics["confusion_matrix"])
    roc_col, depth_col = st.columns(2)
    with roc_col: show_roc(metrics.get("roc", {}), "ROC curve — full official KDDTest+")
    candidates = experiment.get("candidate_depths", [])
    with depth_col:
        if candidates:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[c["max_depth"] for c in candidates], y=[c["training_metrics"]["f1"] for c in candidates], mode="lines+markers", name="Internal training attack F1"))
            fig.add_trace(go.Scatter(x=[c["max_depth"] for c in candidates], y=[c["validation_metrics"]["f1"] for c in candidates], mode="lines+markers", name="Internal validation attack F1"))
            fig.update_layout(title="Depth selection — KDDTrain+ internal split", xaxis_title="Candidate maximum depth", yaxis_title="Attack F1", height=420)
            st.plotly_chart(fig, width="stretch")
    if candidates:
        st.dataframe([{"Depth": c["max_depth"], "Train attack F1": c["training_metrics"]["f1"], "Validation attack F1": c["validation_metrics"]["f1"], "Train seconds": c.get("fit_duration_seconds"), "Train prediction seconds": c.get("training_prediction_seconds"), "Validation prediction seconds": c.get("validation_prediction_seconds")} for c in candidates], hide_index=True, width="stretch")
    baseline = experiment.get("baseline", {}).get("validation_metrics", {})
    st.write(f"Depth was selected by validation attack F1, then recall, then shallower depth. Validation majority baseline attack F1: {baseline.get('f1', float('nan')):.4f}. Final fitting: {experiment.get('final_training_seconds', float('nan')):.2f}s; recorded full-test prediction: {experiment.get('test_prediction_seconds', float('nan')):.2f}s.")
    importances = sorted(zip(artifacts.model.feature_names, artifacts.model.feature_importances_), key=lambda item: item[1], reverse=True)[:15]
    fig = go.Figure(go.Bar(x=[v for _, v in importances], y=[k for k, _ in importances], orientation="h", marker_color="#3975a8"))
    fig.update_layout(title="Highest custom-tree impurity importances", xaxis_title="Normalized split gain", yaxis={"autorange": "reversed"}, height=480)
    st.plotly_chart(fig, width="stretch")
    st.caption("Impurity importance is a diagnostic ranking. It does not establish causality or guarantee predictive value on real network traffic.")
    selected_candidate = next((candidate for candidate in candidates if candidate["max_depth"] == params["max_depth"]), None)
    validation_f1 = selected_candidate["validation_metrics"]["f1"] if selected_candidate else None
    test_f1 = metrics.get("f1")
    missing_subtypes = cached_unseen_attack_subtypes()
    validation_text = f"{validation_f1:.4f}" if validation_f1 is not None else "unavailable"
    test_text = f"{test_f1:.4f}" if test_f1 is not None else "unavailable"
    gap_sentence = ("Held-out test performance is substantially weaker than internal validation. "
                    if validation_f1 is not None and test_f1 is not None and validation_f1 - test_f1 > 0.05
                    else "The saved validation and test scores are shown for comparison. ")
    st.warning(f"Validation attack F1 at the selected depth: {validation_text}; independent test attack F1: {test_text}. "
               f"{gap_sentence}The tested depths did not show a clear conventional train/validation overfit pattern. "
               f"The test split contains {len(missing_subtypes)} original attack subtypes absent from training; these are unseen subtypes, not unseen binary target classes. "
               "Differences in attack-family composition or feature distributions are possible explanations, but this run does not establish the cause.")
    if st.button("Recalculate official test metrics", type="secondary"):
        with st.spinner("Evaluating all official test rows using the saved model and preprocessor…"):
            result = recalculate_official_test(artifacts)
        st.success(f"Processed {result['rows']:,} official test rows in {result['elapsed_seconds']:.2f} seconds. Exact metric match: {result['matches']}.")
        st.dataframe([{"Metric": key, **value} for key, value in result["comparison"].items()], hide_index=True, width="stretch")

else:
    st.title("Predict Network Traffic")
    st.write("Upload a CSV containing exactly the 41 canonical NSL-KDD feature columns. Headered files may use any unique ordering of the full schema; headerless files must follow canonical order.")
    st.info("Do not include `label` or `difficulty`. Original NSL-KDD text rows have 43 fields; prediction inputs deliberately contain features only.")
    st.download_button("Download sample feature-only CSV", sample_feature_csv(), "nsl_kdd_sample_features.csv", "text/csv")
    uploaded = st.file_uploader("Feature-only CSV", type=["csv"], help="Maximum 5 MB and 5,000 records per upload.")
    if uploaded is not None:
        try:
            with st.spinner("Validating feature schema and generating predictions…"):
                rows, had_header = parse_feature_csv(uploaded.getvalue(), artifacts.model.feature_names)
                results, unseen = predict_rows(artifacts, rows)
            summary = prediction_summary(results)
            a, b, c, d = st.columns(4)
            a.metric("Records processed", f"{summary['records']:,}")
            b.metric("Predicted normal", f"{summary['normal']:,}")
            c.metric("Predicted attack", f"{summary['attack']:,}")
            d.metric("Predicted attack share", f"{summary['attack_percentage']:.1f}%")
            if unseen: st.warning("One or more categorical inputs were not present in training. The fitted preprocessor maps these categories to its existing unknown-category value (-1).")
            st.caption("Probabilities are class proportions in each reached training leaf, not calibrated real-world risk estimates. Predictions on live traffic may differ from this benchmark.")
            display_rows = [{**row, "Normal probability": f"{row['Normal probability']:.4f}", "Attack probability": f"{row['Attack probability']:.4f}"} for row in results]
            st.dataframe(display_rows, hide_index=True, width="stretch")
            st.bar_chart([{"Input row": row["Input row"], "Attack probability": row["Attack probability"]} for row in results], x="Input row", y="Attack probability")
            timestamp = experiment.get("timestamp_utc", "unrecorded")
            st.download_button("Download prediction results", prediction_csv(results, timestamp), "network_traffic_predictions.csv", "text/csv")
            st.caption(f"Parsed {'headered' if had_header else 'headerless'} feature-only input · Model configuration: depth {params['max_depth']} · Experiment {timestamp}")
        except UploadValidationError as error:
            st.error(str(error))
        except (ValueError, RuntimeError) as error:
            st.error(f"Could not generate predictions: {error}")
