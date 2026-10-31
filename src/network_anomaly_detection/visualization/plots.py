"""Plotly.js Graph Object charts written as interactive HTML without data frames."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PLOTLY_JS_CDN = "https://cdn.plot.ly/plotly-4.1.1.min.js"


def save_plot(path: str | Path, traces: list[dict[str, Any]], layout: dict[str, Any]) -> Path:
    """Write a Plotly.js chart specification to an HTML file.

    The repository environment does not have the optional Plotly Python package
    installed, so this writes the same trace/layout objects directly for Plotly.js.
    The HTML uses the official CDN and needs internet access to render interactively.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    chart_data = json.dumps(traces, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    chart_layout = json.dumps(layout, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    chart_id = "plotly-chart"
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_html_escape(layout.get("title", "Network anomaly detection chart"))}</title>
<script src="{PLOTLY_JS_CDN}" charset="utf-8"></script>
<style>body{{font-family:Arial,sans-serif;margin:0;padding:16px;background:#fff}}#chart{{width:100%;height:88vh;min-height:440px}}</style>
</head><body><main><div id="{chart_id}" role="img" aria-label="{_html_escape(layout.get('title', 'Interactive chart'))}"></div></main>
<script>Plotly.newPlot('{chart_id}',{chart_data},{chart_layout},{{responsive:true,displaylogo:false}});</script></body></html>'''
    destination.write_text(html, encoding="utf-8", newline="\n")
    return destination


def save_multi_plot(path: str | Path, charts: list[tuple[str, list[dict[str, Any]], dict[str, Any]]]) -> Path:
    """Write several independent Plotly charts into one scrollable HTML page."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sections = []
    scripts = []
    for index, (chart_title, traces, layout) in enumerate(charts):
        chart_id = f"chart-{index}"
        sections.append(
            f'<section><h2>{_html_escape(chart_title)}</h2><div id="{chart_id}" style="height:480px" role="img" aria-label="{_html_escape(chart_title)}"></div></section>'
        )
        data_json = json.dumps(traces, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
        layout_json = json.dumps(layout, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
        scripts.append(f"Plotly.newPlot('{chart_id}',{data_json},{layout_json},{{responsive:true,displaylogo:false}});")
    html = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{_html_escape(destination.stem.replace("_", " ").title())}</title><script src="{PLOTLY_JS_CDN}" charset="utf-8"></script>'
        '<style>body{font-family:Arial,sans-serif;margin:0 auto;padding:18px;max-width:1200px;background:#fff}section{margin:0 0 30px}h2{font-size:18px;color:#1f2937}</style>'
        f"</head><body>{''.join(sections)}<script>{''.join(scripts)}</script></body></html>"
    )
    destination.write_text(html, encoding="utf-8", newline="\n")
    return destination


def save_dataset_plots(summary: dict[str, Any], output_dir: str | Path) -> list[Path]:
    """Generate class, label, protocol, service, numeric, and rate charts."""
    folder = Path(output_dir)
    plots: list[Path] = []
    binary = summary["binary_class_distribution"]
    plots.append(save_plot(folder / "class_distribution.html", [{
        "type": "bar", "x": ["Normal", "Attack"], "y": [binary["normal"], binary["attack"]],
        "marker": {"color": ["#2b8a3e", "#d94841"]},
    }], _layout("Official training split: normal vs attack records", "Binary class", "Records")))

    attack_labels = summary["attack_label_distribution"]
    ordered_attacks = sorted(attack_labels.items(), key=lambda item: (-item[1], item[0]))[:15]
    plots.append(save_plot(folder / "attack_label_distribution.html", [{
        "type": "bar", "x": [item[0] for item in ordered_attacks], "y": [item[1] for item in ordered_attacks],
        "marker": {"color": "#d94841"},
    }], _layout("Official training split: 15 most frequent attack labels", "Original attack label", "Records", x_angle=-35)))

    for filename, title, key, limit in (
        ("protocol_distribution.html", "Official training split: protocol distribution", "protocol_distribution", None),
        ("service_distribution.html", "Official training split: 15 most frequent services", "service_distribution", 15),
    ):
        values = sorted(summary[key].items(), key=lambda item: (-item[1], item[0]))
        if limit:
            values = values[:limit]
        plots.append(save_plot(folder / filename, [{
            "type": "bar", "x": [item[0] for item in values], "y": [item[1] for item in values],
            "marker": {"color": "#4263eb"},
        }], _layout(title, "Category", "Records", x_angle=-35)))

    numerical_charts = []
    for name in ("duration", "src_bytes", "dst_bytes", "count"):
        feature = summary["numerical_features"][name]
        hist = feature["histogram"]
        numerical_charts.append((
            f"Official training split: {name} distribution (missing excluded: {feature['missing']})",
            [{"type": "bar", "x": hist["bin_labels"], "y": hist["counts"], "marker": {"color": "#0c8599"}}],
            _layout(f"{name}: n={feature['count']}, median={_format_number(feature['median'])}", "Value interval", "Records", x_angle=-45),
        ))
    plots.append(save_multi_plot(folder / "numerical_feature_distributions.html", numerical_charts))

    proportions = summary["protocol_attack_proportions"]
    protocols = list(proportions)
    plots.append(save_plot(folder / "protocol_attack_proportions.html", [{
        "type": "bar", "x": protocols,
        "y": [proportions[key]["attack_proportion"] for key in protocols],
        "text": [f"{proportions[key]['attack_count']}/{proportions[key]['total_count']}" for key in protocols],
        "textposition": "auto", "marker": {"color": "#f08c00"},
    }], _layout("Official training split: attack fraction within each protocol", "Protocol", "Attacks / all records in protocol")))
    return plots


def save_evaluation_plots(
    metrics: dict[str, Any], candidates: list[dict[str, Any]],
    feature_names: tuple[str, ...] | list[str], importances: list[float], output_dir: str | Path,
) -> list[Path]:
    """Generate final test diagnostics and validation-only complexity charts."""
    folder = Path(output_dir)
    plots: list[Path] = []
    cm = metrics["confusion_matrix"]
    matrix = [[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]]
    plots.append(save_plot(folder / "confusion_matrix_test.html", [{
        "type": "heatmap", "z": matrix, "x": ["Predicted normal", "Predicted attack"],
        "y": ["Actual normal", "Actual attack"], "text": matrix, "texttemplate": "%{text}",
        "colorscale": "Blues", "showscale": True,
    }], _layout("Independent official test split: confusion matrix", "Prediction", "Ground truth")))

    roc = metrics["roc"]
    if roc["auc"] is None:
        roc_trace = []
        roc_layout = _layout("Independent official test split: ROC unavailable", "False-positive rate", "True-positive rate")
        roc_layout["annotations"] = [{"text": roc["undefined_reason"], "xref": "paper", "yref": "paper", "x": 0.5, "y": 0.5, "showarrow": False}]
    else:
        roc_trace = [
            {"type": "scatter", "mode": "lines", "x": roc["false_positive_rate"], "y": roc["true_positive_rate"],
             "name": f"Custom tree (AUC={roc['auc']:.4f})", "line": {"color": "#1864ab", "width": 3}},
            {"type": "scatter", "mode": "lines", "x": [0, 1], "y": [0, 1], "name": "Chance", "line": {"dash": "dash", "color": "#868e96"}},
        ]
        roc_layout = _layout(f"Independent official test split: ROC (AUC={roc['auc']:.4f})", "False-positive rate", "True-positive rate")
        roc_layout["xaxis"]["range"] = [0, 1]
        roc_layout["yaxis"]["range"] = [0, 1]
    plots.append(save_plot(folder / "roc_curve_test.html", roc_trace, roc_layout))

    depths = [candidate["max_depth"] for candidate in candidates]
    train_accuracy = [candidate["training_metrics"]["accuracy"] for candidate in candidates]
    validation_accuracy = [candidate["validation_metrics"]["accuracy"] for candidate in candidates]
    train_f1 = [candidate["training_metrics"]["f1"] for candidate in candidates]
    validation_f1 = [candidate["validation_metrics"]["f1"] for candidate in candidates]
    learning_traces = [
        {"type": "scatter", "mode": "lines+markers", "x": depths, "y": train_accuracy, "name": "Training accuracy"},
        {"type": "scatter", "mode": "lines+markers", "x": depths, "y": validation_accuracy, "name": "Validation accuracy"},
        {"type": "scatter", "mode": "lines+markers", "x": depths, "y": train_f1, "name": "Training attack F1"},
        {"type": "scatter", "mode": "lines+markers", "x": depths, "y": validation_f1, "name": "Validation attack F1"},
    ]
    plots.append(save_plot(folder / "depth_learning_curves.html", learning_traces,
                          _layout("Internal training/validation performance by tree depth", "Maximum tree depth", "Score")))
    validation_traces = [
        {"type": "scatter", "mode": "lines+markers", "x": depths,
         "y": [candidate["validation_metrics"]["f1"] for candidate in candidates], "name": "Attack F1"},
        {"type": "scatter", "mode": "lines+markers", "x": depths,
         "y": [candidate["validation_metrics"]["balanced_accuracy"] for candidate in candidates], "name": "Balanced accuracy"},
        {"type": "scatter", "mode": "lines+markers", "x": depths,
         "y": [candidate["validation_metrics"]["accuracy"] for candidate in candidates], "name": "Accuracy"},
    ]
    plots.append(save_plot(folder / "validation_performance_by_depth.html", validation_traces,
                          _layout("Validation-only model selection metrics by tree depth", "Maximum tree depth", "Validation score")))
    plots.append(save_plot(folder / "attack_f1_by_depth.html", [
        {"type": "scatter", "mode": "lines+markers", "x": depths, "y": train_f1, "name": "Training attack F1"},
        {"type": "scatter", "mode": "lines+markers", "x": depths, "y": validation_f1, "name": "Validation attack F1"},
    ], _layout("Internal training vs validation attack F1", "Maximum tree depth", "Attack-class F1")))

    importance = sorted(zip(feature_names, importances), key=lambda item: (-item[1], item[0]))[:20]
    plots.append(save_plot(folder / "feature_importance.html", [{
        "type": "bar", "orientation": "h", "x": [item[1] for item in reversed(importance)],
        "y": [item[0] for item in reversed(importance)], "marker": {"color": "#7048e8"},
    }], _layout("Custom tree: top 20 normalized impurity importances (diagnostic only)", "Normalized importance", "Feature")))
    return plots


def _layout(title: str, x_title: str, y_title: str, x_angle: int = 0) -> dict[str, Any]:
    return {
        "title": {"text": title, "x": 0.03, "xanchor": "left"},
        "template": "plotly_white", "autosize": True,
        "margin": {"l": 80, "r": 30, "t": 80, "b": 100 if x_angle else 70},
        "xaxis": {"title": {"text": x_title}, "tickangle": x_angle},
        "yaxis": {"title": {"text": y_title}},
        "font": {"family": "Arial, sans-serif", "size": 12},
    }


def _html_escape(value: Any) -> str:
    text = str(value)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _format_number(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.5g}"
