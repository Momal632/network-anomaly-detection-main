"""Build publication-ready report figures and an editable DOCX from final_report.md.

Document-only dependencies (Pillow and python-docx) are deliberately separate
from the application's requirements. The experiment itself remains untouched.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image as PdfImage, KeepTogether, LongTable, PageBreak, Paragraph, Preformatted,
    SimpleDocTemplate, Spacer, TableStyle,
)

from src.network_anomaly_detection.config import MODEL_PATH  # noqa: E402
from src.network_anomaly_detection.data.dataset import load_nsl_kdd  # noqa: E402
from src.network_anomaly_detection.models.decision_tree import DecisionTreeClassifier  # noqa: E402


PALETTE = {
    "navy": "#14263D", "blue": "#245B83", "teal": "#168C8C",
    "mint": "#DDF3EF", "sky": "#EAF1F7", "gold": "#E6A23C",
    "red": "#C85B58", "green": "#3D8D70", "ink": "#202B38",
    "muted": "#637184", "line": "#CFD8E2", "paper": "#FFFFFF",
    "pale": "#F4F7FA", "lavender": "#E9EAF6",
}

W, H = 1600, 900
ASSET_DIR = ROOT / "reports" / "assets"
REPORT_MD = ROOT / "reports" / "final_report.md"
REPORT_DOCX = ROOT / "reports" / "final_report.docx"
REPORT_PDF = ROOT / "reports" / "final_report.pdf"


def color(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[index:index + 2], 16) for index in (0, 2, 4))


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    choices = [
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for candidate in choices:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def canvas(title: str, subtitle: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (W, H), color(PALETTE["paper"]))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 15), fill=color(PALETTE["teal"]))
    draw.text((72, 50), title, font=font(42, True), fill=color(PALETTE["navy"]))
    if subtitle:
        draw.text((74, 108), subtitle, font=font(23), fill=color(PALETTE["muted"]))
    draw.line((72, 153, W - 72, 153), fill=color(PALETTE["line"]), width=2)
    return image, draw


def save(image: Image.Image, name: str) -> None:
    image.save(ASSET_DIR / name, format="PNG", optimize=True, dpi=(240, 240))


def wrap(draw: ImageDraw.ImageDraw, text: str, f: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        proposed = f"{current} {word}".strip()
        if current and draw.textbbox((0, 0), proposed, font=f)[2] > max_width:
            lines.append(current)
            current = word
        else:
            current = proposed
    if current:
        lines.append(current)
    return lines


def centered(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, f: ImageFont.ImageFont,
             fill: str, max_width: int | None = None, line_gap: int = 8) -> None:
    x, y = xy
    lines = wrap(draw, text, f, max_width) if max_width else text.split("\n")
    line_height = f.size + line_gap if hasattr(f, "size") else 24
    for line in lines:
        box = draw.textbbox((0, 0), line, font=f)
        draw.text((x - (box[2] - box[0]) / 2, y), line, font=f, fill=color(fill))
        y += line_height


def rounded_box(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str,
                body: str = "", fill: str = "#EAF1F7", title_color: str = "#14263D",
                body_color: str = "#637184", radius: int = 22) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=color(fill), outline=color(PALETTE["line"]), width=2)
    left, top, right, bottom = box
    centered(draw, ((left + right) // 2, top + 22), title, font(25, True), title_color,
             max_width=right - left - 36)
    if body:
        centered(draw, ((left + right) // 2, top + 62), body, font(18), body_color,
                 max_width=right - left - 34, line_gap=6)


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int],
          fill: str = "#637184", width: int = 5) -> None:
    draw.line((*start, *end), fill=color(fill), width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    length, spread = 17, math.pi / 7
    points = [end,
              (end[0] - length * math.cos(angle - spread), end[1] - length * math.sin(angle - spread)),
              (end[0] - length * math.cos(angle + spread), end[1] - length * math.sin(angle + spread))]
    draw.polygon(points, fill=color(fill))


def chart_axes(draw: ImageDraw.ImageDraw, plot: tuple[int, int, int, int], y_ticks: list[str] | None = None) -> None:
    left, top, right, bottom = plot
    draw.line((left, top, left, bottom), fill=color(PALETTE["muted"]), width=2)
    draw.line((left, bottom, right, bottom), fill=color(PALETTE["muted"]), width=2)
    if y_ticks:
        for index, label in enumerate(y_ticks):
            y = bottom - index * (bottom - top) / max(1, len(y_ticks) - 1)
            draw.line((left, int(y), right, int(y)), fill=color(PALETTE["pale"]), width=1)
            draw.text((left - 18, int(y) - 12), label, font=font(16), fill=color(PALETTE["muted"]), anchor="ra")


def draw_bar_chart(name: str, title: str, subtitle: str, labels: list[str], values: list[int],
                   x_label: str, horizontal: bool = False, limit: int | None = None,
                   color_value: str = "#245B83") -> None:
    image, draw = canvas(title, subtitle)
    labels, values = labels[:limit], values[:limit]
    if horizontal:
        left, top, right, bottom = 330, 205, 1450, 790
        max_value = max(values or [1])
        row_h = (bottom - top) / max(1, len(labels))
        for i, (label, value) in enumerate(zip(labels, values)):
            y = top + i * row_h
            draw.text((left - 18, int(y + row_h / 2),), label, font=font(19), fill=color(PALETTE["ink"]), anchor="rm")
            width = (right - left - 100) * value / max_value
            draw.rounded_rectangle((left, y + row_h * .22, left + width, y + row_h * .78), radius=8,
                                   fill=color(color_value))
            draw.text((left + width + 12, y + row_h * .24), f"{value:,}", font=font(17, True), fill=color(PALETTE["ink"]))
        draw.text(((left + right) // 2, 820), x_label, font=font(18), fill=color(PALETTE["muted"]), anchor="mm")
    else:
        plot = (170, 230, 1450, 730)
        chart_axes(draw, plot, ["0", "25k", "50k", "75k", "100k", "125k"])
        left, top, right, bottom = plot
        max_value = max(values or [1])
        gap = (right - left) / max(1, len(labels))
        for i, (label, value) in enumerate(zip(labels, values)):
            x = left + gap * (i + .2)
            height = (bottom - top) * value / max_value
            draw.rounded_rectangle((x, bottom - height, x + gap * .58, bottom), radius=8,
                                   fill=color(color_value))
            draw.text((x + gap * .29, bottom + 22), label, font=font(18), fill=color(PALETTE["ink"]), anchor="mt")
            draw.text((x + gap * .29, bottom - height - 30), f"{value:,}", font=font(17, True), fill=color(PALETTE["ink"]), anchor="mm")
        draw.text(((left + right) // 2, 825), x_label, font=font(19), fill=color(PALETTE["muted"]), anchor="mm")
    save(image, name)


def build_architecture() -> None:
    image, d = canvas("System architecture", "Separate model development and saved-artifact inference paths")
    # Training / model selection lane
    d.text((75, 182), "TRAINING AND EVALUATION", font=font(20, True), fill=color(PALETTE["teal"]))
    boxes = [
        (75, 245, 315, 390, "KDDTrain+", "125,973 rows\n43 source fields"),
        (365, 245, 620, 390, "Loader + split", "41 features\nlabels kept separate"),
        (670, 245, 930, 390, "Preprocessor", "fit on train rows\nmedian + vocab"),
        (980, 245, 1240, 390, "Custom CART", "Gini split search\nselected depth 10"),
        (1290, 245, 1525, 390, "Artifacts", "tree + transform\nmetrics + metadata"),
    ]
    for item in boxes:
        x1, y1, x2, y2, title, body = item
        rounded_box(d, (x1, y1, x2, y2), title, body, fill=PALETTE["sky"] if title != "Artifacts" else PALETTE["mint"])
    for a, b in zip(boxes, boxes[1:]):
        arrow(d, (a[2] + 10, 317), (b[0] - 12, 317))
    d.text((90, 414), "Internal stratified validation chooses depth; a fresh preprocessor and final tree are then fit on all KDDTrain+.",
           font=font(18), fill=color(PALETTE["muted"]))
    # Test / dashboard lane
    d.text((75, 510), "INDEPENDENT TEST AND APPLICATION", font=font(20, True), fill=color(PALETTE["teal"]))
    lower = [
        (75, 570, 340, 720, "KDDTest+", "22,544 held-out rows"),
        (410, 570, 705, 720, "Evaluation", "custom metrics\nROC + confusion"),
        (785, 570, 1080, 720, "Streamlit", "four views\nno retraining at startup"),
        (1160, 570, 1525, 720, "CSV prediction", "41-feature schema\nsaved model + preprocessor"),
    ]
    for item in lower:
        rounded_box(d, item[:4], item[4], item[5], fill=PALETTE["pale"])
    arrow(d, (347, 645), (398, 645))
    arrow(d, (1090, 645), (1148, 645), fill=PALETTE["teal"])
    arrow(d, (1400, 400), (940, 558), fill=PALETTE["teal"])
    d.text((80, 775), "Training/evaluation: scripts/train.py and scripts/evaluate.py     |     Inference: app.py + dashboard services",
           font=font(17), fill=color(PALETTE["muted"]))
    save(image, "architecture_diagram.png")


def build_preprocessing() -> None:
    image, d = canvas("Leakage-safe preprocessing", "Learned state is fitted once on an eligible training partition and reused unchanged")
    rounded_box(d, (70, 220, 410, 400), "Headerless source", "43 fields per row\n41 features + label + difficulty", fill=PALETTE["sky"])
    rounded_box(d, (535, 220, 900, 400), "Schema and target", "validate width and values\nseparate X, y, difficulty\nnormal=0; attack=1", fill=PALETTE["lavender"])
    rounded_box(d, (1020, 195, 1515, 415), "Fit on internal training only", "numeric medians\nsorted category vocabularies\nmissing category ID 0", fill=PALETTE["mint"])
    arrow(d, (420, 310), (523, 310)); arrow(d, (910, 310), (1008, 310))
    rounded_box(d, (185, 555, 650, 720), "Validation / official test", "transform with saved medians and IDs\nno fitting, no test-label selection", fill=PALETTE["pale"])
    rounded_box(d, (850, 555, 1330, 720), "Inference / upload", "same 41-column schema\nmissing numeric -> stored median\nunseen category -> -1", fill=PALETTE["pale"])
    arrow(d, (1180, 430), (440, 540), fill=PALETTE["teal"])
    arrow(d, (1270, 430), (1090, 540), fill=PALETTE["teal"])
    d.text((80, 780), "The final fitted preprocessor is refit on all official training rows after model selection; test and upload rows never alter it.",
           font=font(18), fill=color(PALETTE["muted"]))
    save(image, "preprocessing_workflow.png")


def build_tree_concept() -> None:
    image, d = canvas("How a binary decision tree routes records", "Illustrative conditions only - this is not the extracted structure of the saved model")
    rounded_box(d, (525, 210, 1075, 350), "Root condition", "src_bytes <= illustrative threshold", fill=PALETTE["sky"])
    rounded_box(d, (170, 515, 670, 665), "Internal condition", "service == illustrative category", fill=PALETTE["lavender"])
    rounded_box(d, (950, 515, 1400, 665), "Leaf", "predict ATTACK (1)\nleaf class proportions", fill=PALETTE["mint"])
    rounded_box(d, (85, 755, 420, 855), "Leaf: NORMAL (0)", "majority class", fill="#E7F2EB")
    rounded_box(d, (500, 755, 835, 855), "Leaf: ATTACK (1)", "majority class", fill="#F8E8E6")
    arrow(d, (640, 360), (420, 500)); arrow(d, (960, 360), (1160, 500))
    arrow(d, (350, 675), (250, 740)); arrow(d, (500, 675), (665, 740))
    d.text((300, 430), "yes", font=font(19, True), fill=color(PALETTE["teal"]))
    d.text((1010, 430), "no", font=font(19, True), fill=color(PALETTE["teal"]))
    d.text((178, 690), "yes", font=font(18, True), fill=color(PALETTE["teal"]))
    d.text((590, 690), "no", font=font(18, True), fill=color(PALETTE["teal"]))
    save(image, "decision_tree_concept.png")


def build_gini() -> None:
    image, d = canvas("Gini split illustration", "Explanatory counts only - not an observed training node")
    rounded_box(d, (90, 330, 475, 575), "Parent node", "4 normal + 4 attack\nGini = 0.500", fill=PALETTE["lavender"])
    rounded_box(d, (650, 205, 1060, 430), "Left child", "3 normal + 1 attack\nGini = 0.375", fill="#E7F2EB")
    rounded_box(d, (650, 515, 1060, 740), "Right child", "1 normal + 3 attack\nGini = 0.375", fill="#F8E8E6")
    arrow(d, (490, 390), (632, 310)); arrow(d, (490, 510), (632, 625))
    rounded_box(d, (1150, 350, 1510, 585), "Weighted child impurity", "(4/8 × .375)\n+ (4/8 × .375)\n= .375", fill=PALETTE["sky"])
    arrow(d, (1070, 320), (1137, 410)); arrow(d, (1070, 625), (1137, 525))
    d.text((595, 800), "Gain = .500 - .375 = .125", font=font(27, True), fill=color(PALETTE["teal"]))
    save(image, "gini_split_illustration.png")


def build_evaluation_workflow() -> None:
    image, d = canvas("Model selection and final evaluation", "Validation selects settings; the official test file remains isolated until the final evaluation")
    steps = [
        (75, 245, 360, 415, "1  Split KDDTrain+", "stratified 80 / 20\nseed 42"),
        (440, 245, 725, 415, "2  Fit candidate", "preprocessor + tree\non internal train"),
        (805, 245, 1090, 415, "3  Select depth", "validation attack F1\ntie-break by recall, depth"),
        (1170, 245, 1520, 415, "4  Refit final", "fresh transform + tree\non all KDDTrain+"),
    ]
    for index, item in enumerate(steps):
        rounded_box(d, item[:4], item[4], item[5], fill=PALETTE["sky"] if index < 3 else PALETTE["mint"])
        if index:
            prev = steps[index - 1]
            arrow(d, (prev[2] + 10, 330), (item[0] - 12, 330))
    rounded_box(d, (390, 575, 790, 740), "5  Freeze model state", "persist model, preprocessor\nand experiment metadata", fill=PALETTE["lavender"])
    rounded_box(d, (885, 575, 1330, 740), "6  Evaluate once", "transform untouched KDDTest+\nscore all 22,544 records", fill="#F8E8E6")
    arrow(d, (1350, 430), (655, 560), fill=PALETTE["teal"])
    arrow(d, (800, 657), (875, 657))
    d.text((80, 795), "No official test label influences feature selection, depth selection or fitted preprocessing state.",
           font=font(18), fill=color(PALETTE["muted"]))
    save(image, "evaluation_workflow.png")


def build_numerical_plot(data: Any) -> None:
    names = ["duration", "src_bytes", "dst_bytes", "count"]
    plots = [(90, 220, 760, 490), (840, 220, 1510, 490), (90, 545, 760, 815), (840, 545, 1510, 815)]
    image, d = canvas("Selected numerical distributions", "KDDTrain+ only; exact-zero values shown separately and positive values grouped by powers of ten")
    for name, box in zip(names, plots):
        vals = [float(row[data.feature_names.index(name)]) for row in data.features if row[data.feature_names.index(name)] is not None]
        zero = sum(value == 0 for value in vals)
        positive = [value for value in vals if value > 0]
        upper_power = max((int(math.floor(math.log10(value))) for value in positive), default=0)
        labels = ["0"] + [f"10^{power}..10^{power + 1}" for power in range(0, upper_power + 1)]
        counts = [zero] + [sum(10 ** power <= value < 10 ** (power + 1) for value in positive)
                           for power in range(0, upper_power + 1)]
        x1, y1, x2, y2 = box
        d.rounded_rectangle(box, radius=16, fill=color(PALETTE["pale"]), outline=color(PALETTE["line"]), width=2)
        d.text((x1 + 22, y1 + 16), name, font=font(22, True), fill=color(PALETTE["navy"]))
        plot_left, plot_top, plot_right, plot_bottom = x1 + 90, y1 + 65, x2 - 25, y2 - 60
        max_value = max(counts or [1])
        gap = (plot_right - plot_left) / max(1, len(labels))
        for index, (label, count) in enumerate(zip(labels, counts)):
            bar_h = (plot_bottom - plot_top) * count / max_value
            bx = plot_left + index * gap + 5
            d.rectangle((bx, plot_bottom - bar_h, bx + max(5, gap - 10), plot_bottom), fill=color(PALETTE["blue"]))
            d.text((bx + gap / 2 - 2, plot_bottom + 7), label, font=font(12), fill=color(PALETTE["muted"]), anchor="mt")
        d.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=color(PALETTE["muted"]), width=2)
        d.text((x1 + 20, y2 - 26), f"{len(vals):,} observed values", font=font(14), fill=color(PALETTE["muted"]))
    save(image, "numerical_distributions.png")


def build_confusion(metrics: dict[str, Any]) -> None:
    cm = metrics["confusion_matrix"]
    image, d = canvas("Confusion matrix", "Full official KDDTest+; rows are actual classes, columns are predicted classes")
    left, top, cell = 465, 260, 390
    d.text((left + cell, 200), "Predicted class", font=font(24, True), fill=color(PALETTE["navy"]), anchor="mm")
    d.text((left + cell / 2, top - 28), "Normal", font=font(23, True), fill=color(PALETTE["muted"]), anchor="mm")
    d.text((left + cell * 1.5, top - 28), "Attack", font=font(23, True), fill=color(PALETTE["muted"]), anchor="mm")
    d.text((left - 60, top + cell), "Actual class", font=font(23, True), fill=color(PALETTE["navy"]), anchor="mm")
    values = [[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]]
    maximum = max(max(row) for row in values)
    labels = ["Normal", "Attack"]
    for row, row_label in enumerate(labels):
        y = top + row * cell
        d.text((left - 25, y + cell / 2), row_label, font=font(22, True), fill=color(PALETTE["ink"]), anchor="rm")
        for col in range(2):
            x = left + col * cell
            intensity = values[row][col] / maximum
            base = (236 - int(100 * intensity), 244 - int(80 * intensity), 250 - int(55 * intensity))
            d.rectangle((x, y, x + cell - 8, y + cell - 8), fill=base, outline=color(PALETTE["paper"]), width=7)
            d.text((x + cell / 2, y + cell / 2 - 10), f"{values[row][col]:,}", font=font(49, True), fill=color(PALETTE["navy"]), anchor="mm")
            sub = "TN" if row == 0 and col == 0 else "FP" if row == 0 else "FN" if col == 0 else "TP"
            d.text((x + cell / 2, y + cell / 2 + 55), sub, font=font(22, True), fill=color(PALETTE["blue"]), anchor="mm")
    save(image, "confusion_matrix.png")


def build_roc(metrics: dict[str, Any]) -> None:
    roc = metrics["roc"]
    image, d = canvas("Receiver operating characteristic", "Saved full-test ROC points from custom leaf attack proportions")
    plot = (210, 230, 1390, 780)
    chart_axes(d, plot, ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    left, top, right, bottom = plot
    # Plotly-independent vector-style plotting of the saved ROC coordinates.
    pts = [(left + float(x) * (right - left), bottom - float(y) * (bottom - top))
           for x, y in zip(roc["false_positive_rate"], roc["true_positive_rate"])]
    d.line((left, bottom, right, top), fill=color(PALETTE["muted"]), width=3)
    for a, b in zip(pts, pts[1:]):
        d.line((*a, *b), fill=color(PALETTE["teal"]), width=8)
    for x, y in pts:
        d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color(PALETTE["teal"]))
    d.text((800, 837), "False-positive rate", font=font(20), fill=color(PALETTE["muted"]), anchor="mm")
    d.text((95, 480), "True-positive rate", font=font(20), fill=color(PALETTE["muted"]), anchor="mm")
    d.text((1050, 200), f"AUC = {roc['auc']:.4f}", font=font(26, True), fill=color(PALETTE["navy"]))
    save(image, "roc_curve.png")


def build_depth(experiment: dict[str, Any]) -> None:
    image, d = canvas("Depth selection and generalization", "KDDTrain+ internal training and validation; attack-class F1")
    plot = (190, 240, 1420, 760)
    chart_axes(d, plot, ["0.90", "0.92", "0.94", "0.96", "0.98", "1.00"])
    left, top, right, bottom = plot
    data = experiment["candidate_depths"]
    xs = [item["max_depth"] for item in data]
    def project(depth: float, f1: float) -> tuple[float, float]:
        x = left + (depth - min(xs)) / max(1, max(xs) - min(xs)) * (right - left)
        y = bottom - (f1 - .90) / .10 * (bottom - top)
        return x, y
    for key, col, label in [("training_metrics", PALETTE["blue"], "Train"), ("validation_metrics", PALETTE["teal"], "Validation")]:
        points = [project(item["max_depth"], item[key]["f1"]) for item in data]
        d.line([tuple(map(int, point)) for point in points], fill=color(col), width=7)
        for point in points:
            x, y = map(int, point)
            d.ellipse((x - 9, y - 9, x + 9, y + 9), fill=color(col))
        d.line((1100, 205 + (0 if key == "training_metrics" else 38), 1150, 205 + (0 if key == "training_metrics" else 38)), fill=color(col), width=7)
        d.text((1165, 191 + (0 if key == "training_metrics" else 38)), label, font=font(18), fill=color(PALETTE["ink"]))
    for item in data:
        x, y = project(item["max_depth"], item["validation_metrics"]["f1"])
        d.text((x, y - 22), f"{item['validation_metrics']['f1']:.4f}", font=font(16, True), fill=color(PALETTE["teal"]), anchor="ms")
        d.text((x, bottom + 22), str(item["max_depth"]), font=font(19), fill=color(PALETTE["ink"]), anchor="mt")
    d.text((805, 835), "Candidate maximum depth", font=font(20), fill=color(PALETTE["muted"]), anchor="mm")
    save(image, "depth_comparison.png")


def build_importance(model: DecisionTreeClassifier) -> None:
    pairs = sorted(zip(model.feature_names, model.feature_importances_), key=lambda pair: pair[1], reverse=True)[:12]
    image, d = canvas("Custom-tree feature importance", "Top normalized sample-weighted Gini reductions; diagnostic ranking, not causal attribution")
    left, top, right, bottom = 440, 210, 1420, 800
    gap = (bottom - top) / len(pairs)
    maximum = max(value for _, value in pairs)
    for i, (name, value) in enumerate(pairs):
        y = top + i * gap
        d.text((left - 22, y + gap / 2), name, font=font(19), fill=color(PALETTE["ink"]), anchor="rm")
        width = (right - left - 130) * value / maximum
        d.rounded_rectangle((left, y + gap * .23, left + width, y + gap * .77), radius=7,
                            fill=color(PALETTE["blue"] if i else PALETTE["teal"]))
        d.text((left + width + 12, y + gap * .22), f"{value:.4f}", font=font(16, True), fill=color(PALETTE["ink"]))
    save(image, "feature_importance.png")


def draw_frontmatter() -> None:
    image = Image.new("RGB", (W, H), color(PALETTE["navy"]))
    d = ImageDraw.Draw(image)
    d.ellipse((1110, -220, 1760, 430), fill=color("#1D4058"))
    d.ellipse((1230, 350, 1710, 830), outline=color(PALETTE["teal"]), width=5)
    d.ellipse((1310, 430, 1630, 750), outline=color("#4E9E9A"), width=3)
    d.line((1110, 140, 1340, 480, 1580, 160), fill=color("#4E9E9A"), width=3)
    d.line((1245, 470, 1470, 640, 1600, 410), fill=color("#4E9E9A"), width=3)
    d.ellipse((1098, 128, 1122, 152), fill=color(PALETTE["gold"]))
    d.ellipse((1328, 468, 1352, 492), fill=color(PALETTE["gold"]))
    d.ellipse((1568, 148, 1592, 172), fill=color(PALETTE["gold"]))
    d.line((985, 290, 1175, 430, 1420, 235, 1605, 385), fill=color("#4E9E9A"), width=3)
    for x, y in [(985, 290), (1175, 430), (1420, 235), (1605, 385)]:
        d.ellipse((x - 12, y - 12, x + 12, y + 12), fill=color(PALETTE["teal"]))
    save(image, "cover_art.png")


def generate_figures() -> tuple[dict[str, Any], dict[str, Any], Any, DecisionTreeClassifier]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT / "artifacts/metrics/final_metrics.json").read_text(encoding="utf-8"))["metrics"]
    experiment = json.loads((ROOT / "artifacts/metrics/experiment.json").read_text(encoding="utf-8"))
    eda = json.loads((ROOT / "artifacts/metrics/training_eda.json").read_text(encoding="utf-8"))
    model_payload = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    model = DecisionTreeClassifier.from_dict(model_payload)
    train = load_nsl_kdd(ROOT / "data/raw/KDDTrain+.txt")
    if len(train) != 125_973 or metrics["support"] != 22_544:
        raise ValueError("Dataset row counts differ from the verified report inputs.")
    if sum(metrics["confusion_matrix"].values()) != metrics["support"]:
        raise ValueError("Saved confusion matrix and test support disagree.")
    draw_frontmatter()
    build_architecture()
    build_preprocessing()
    build_tree_concept()
    build_gini()
    build_evaluation_workflow()
    build_confusion(metrics)
    build_roc(metrics)
    build_depth(experiment)
    build_importance(model)
    build_numerical_plot(train)
    class_counts = eda["binary_class_distribution"]
    draw_bar_chart("class_distribution.png", "Training target distribution", "Official KDDTrain+; binary labels used by the model",
                   ["Normal", "Attack"], [class_counts["normal"], class_counts["attack"]], "Binary target class", color_value=PALETTE["teal"])
    attack_items = list(eda["attack_label_distribution"].items())[:12]
    draw_bar_chart("attack_label_distribution.png", "Most frequent training attack subtypes", "Original subtype labels; descriptive only - model predicts binary attack/normal",
                   [key for key, _ in attack_items], [value for _, value in attack_items], "Training records", horizontal=True, color_value=PALETTE["red"])
    protocols = list(eda["protocol_distribution"].items())
    draw_bar_chart("protocol_distribution.png", "Protocol types", "Official KDDTrain+; protocol field is categorical",
                   [key.upper() for key, _ in protocols], [value for _, value in protocols], "Training records", color_value=PALETTE["blue"])
    services = list(eda["service_distribution"].items())[:15]
    draw_bar_chart("service_distribution.png", "Most frequent destination services", "Top 15 categories in official KDDTrain+; remainder omitted for readability",
                   [key for key, _ in services], [value for _, value in services], "Training records", horizontal=True, color_value=PALETTE["teal"])
    return metrics, experiment, eda, model


def set_cell_shading(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill.lstrip("#"))
    tc_pr.append(shd)


def set_repeat_table_header(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_margins(cell: Any, top: int = 90, start: int = 110, bottom: int = 90, end: int = 110) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    margins = tc_pr.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        tc_pr.append(margins)
    for edge, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_page_number(paragraph: Any) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    separate = OxmlElement("w:fldChar"); separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t"); text.text = "1"
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    for node in (begin, instr, separate, text, end):
        run._r.append(node)


def set_repeat_header(section: Any) -> None:
    p = section.header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.text = "NETWORK INTRUSION DETECTION  |  ACADEMIC PROJECT REPORT"
    for run in p.runs:
        run.font.name = "Aptos"; run.font.size = Pt(8); run.font.color.rgb = RGBColor(99, 113, 132)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    table = doc.add_table(rows=1, cols=len(rows[0]))
    table.autofit = True
    table.style = "Table Grid"
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for cell, value in zip(hdr.cells, rows[0]):
        cell.text = value
        set_cell_shading(cell, PALETTE["navy"])
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell)
        for run in cell.paragraphs[0].runs:
            run.font.bold = True; run.font.color.rgb = RGBColor(255, 255, 255); run.font.size = Pt(8.5)
    for row_index, values in enumerate(rows[1:]):
        cells = table.add_row().cells
        for cell, value in zip(cells, values):
            cell.text = value
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell, top=70, bottom=70)
            if row_index % 2 == 1:
                set_cell_shading(cell, PALETTE["pale"])
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.size = Pt(8.5); run.font.color.rgb = RGBColor(*color(PALETTE["ink"]))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_markdown_image(doc: Document, line: str) -> bool:
    match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line.strip())
    if not match:
        return False
    caption, relative = match.groups()
    path = (ROOT / "reports" / relative).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Report figure is missing: {path}")
    picture = doc.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.keep_with_next = True
    picture.add_run().add_picture(str(path), width=Inches(4.6 if path.name == "cover_art.png" else 6.1))
    cap = doc.add_paragraph(caption, style="Caption")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.keep_together = True
    return True


def markdown_to_docx(markdown: str) -> Document:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.68); section.bottom_margin = Inches(.67)
    section.left_margin = Inches(.75); section.right_margin = Inches(.75)
    set_repeat_header(section)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("CUSTOM DECISION TREE  •  NSL-KDD  |  ")
    add_page_number(footer)
    for run in footer.runs:
        run.font.name = "Aptos"; run.font.size = Pt(8); run.font.color.rgb = RGBColor(99, 113, 132)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Aptos"; normal.font.size = Pt(9.4); normal.font.color.rgb = RGBColor(*color(PALETTE["ink"]))
    normal.paragraph_format.space_after = Pt(5); normal.paragraph_format.line_spacing = 1.08
    for name, size, hex_color in [("Title", 27, PALETTE["navy"]), ("Heading 1", 18, PALETTE["navy"]),
                                  ("Heading 2", 13, PALETTE["blue"]), ("Heading 3", 10.5, PALETTE["teal"])]:
        style = styles[name]
        style.font.name = "Aptos Display" if name in ("Title", "Heading 1", "Heading 2") else "Aptos"
        style.font.size = Pt(size); style.font.bold = name != "Title" or True
        style.font.color.rgb = RGBColor(*color(hex_color))
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(12 if name != "Heading 1" else 5)
        style.paragraph_format.space_after = Pt(5)
    styles["Caption"].font.name = "Aptos"; styles["Caption"].font.size = Pt(8.3)
    styles["Caption"].font.italic = True; styles["Caption"].font.color.rgb = RGBColor(*color(PALETTE["muted"]))
    styles["Caption"].paragraph_format.space_after = Pt(7)
    styles["List Bullet"].font.size = Pt(9.2); styles["List Number"].font.size = Pt(9.2)

    lines = markdown.splitlines()
    index = 0
    in_code = False
    code_lines: list[str] = []
    first_h1 = True
    page_break_pending = False
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code:
                in_code = True; code_lines = []
            else:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(.22); p.paragraph_format.right_indent = Inches(.15)
                p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(7)
                p.paragraph_format.keep_together = True
                pPr = p._p.get_or_add_pPr(); shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), "F1F5F8"); pPr.append(shd)
                run = p.add_run("\n".join(code_lines)); run.font.name = "Cascadia Mono"; run.font.size = Pt(8)
                in_code = False
            index += 1; continue
        if in_code:
            code_lines.append(line); index += 1; continue
        if stripped == "<!-- PAGEBREAK -->":
            doc.add_page_break(); page_break_pending = True; index += 1; continue
        if stripped.startswith("|"):
            table_rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                values = [item.strip() for item in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", item) for item in values):
                    table_rows.append(values)
                index += 1
            add_table(doc, table_rows); continue
        if add_markdown_image(doc, line):
            index += 1; continue
        if not stripped:
            index += 1; continue
        heading = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if heading:
            level = len(heading.group(1)); title = heading.group(2).strip()
            if level == 1:
                if first_h1:
                    p = doc.add_paragraph(style="Title"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.add_run(title); first_h1 = False
                else:
                    p = doc.add_paragraph(title, style="Heading 1")
                    p.paragraph_format.page_break_before = False
                page_break_pending = False
            else:
                doc.add_paragraph(title, style=f"Heading {level}")
            index += 1; continue
        if stripped == "$$":
            index += 1; equation_lines = []
            while index < len(lines) and lines[index].strip() != "$$":
                equation_lines.append(lines[index].strip()); index += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(8)
            run = p.add_run(" ".join(equation_lines)); run.font.name = "Cambria Math"; run.font.size = Pt(12)
            index += 1; continue
        if stripped.startswith("- "):
            p = doc.add_paragraph(stripped[2:], style="List Bullet")
            index += 1; continue
        if re.match(r"^\d+\.\s", stripped):
            p = doc.add_paragraph(re.sub(r"^\d+\.\s", "", stripped), style="List Number")
            index += 1; continue
        if stripped.startswith("> "):
            p = doc.add_paragraph(stripped[2:])
            p.paragraph_format.left_indent = Inches(.3)
            for run in p.runs:
                run.italic = True; run.font.color.rgb = RGBColor(*color(PALETTE["blue"]))
            index += 1; continue
        # Basic inline Markdown keeps headings/table content editable in Word.
        p = doc.add_paragraph()
        pieces = re.split(r"(\*\*.*?\*\*|`.*?`|\*.*?\*)", stripped)
        for piece in pieces:
            if not piece:
                continue
            bold = piece.startswith("**") and piece.endswith("**")
            italic = piece.startswith("*") and piece.endswith("*") and not bold
            code = piece.startswith("`") and piece.endswith("`")
            text = piece[2:-2] if bold else piece[1:-1] if italic or code else piece
            run = p.add_run(text)
            if bold: run.bold = True
            if italic: run.italic = True
            if code: run.font.name = "Cascadia Mono"; run.font.size = Pt(8.3)
        index += 1
    doc.core_properties.title = "Network Intrusion Detection Using a Decision Tree Implemented From Scratch"
    doc.core_properties.subject = "Custom binary network traffic classification using NSL-KDD"
    doc.core_properties.keywords = "NSL-KDD, Decision Tree, Gini impurity, network intrusion detection"
    doc.save(REPORT_DOCX)
    return doc


def pdf_inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    text = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", text)
    return text


def markdown_to_pdf(markdown: str) -> None:
    regular_font = Path("C:/Windows/Fonts/arial.ttf")
    bold_font = Path("C:/Windows/Fonts/arialbd.ttf")
    italic_font = Path("C:/Windows/Fonts/ariali.ttf")
    if regular_font.is_file() and bold_font.is_file() and italic_font.is_file():
        pdfmetrics.registerFont(TTFont("ReportArial", str(regular_font)))
        pdfmetrics.registerFont(TTFont("ReportArial-Bold", str(bold_font)))
        pdfmetrics.registerFont(TTFont("ReportArial-Italic", str(italic_font)))
        pdfmetrics.registerFontFamily("ReportArial", normal="ReportArial", bold="ReportArial-Bold",
                                      italic="ReportArial-Italic", boldItalic="ReportArial-Bold")
        body_font, bold_font_name, italic_font_name = "ReportArial", "ReportArial-Bold", "ReportArial-Italic"
    else:
        body_font, bold_font_name, italic_font_name = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
    base = getSampleStyleSheet()
    pstyles = {
        "body": ParagraphStyle("BodyCustom", parent=base["BodyText"], fontName=body_font, fontSize=9,
                                leading=12, textColor=colors.HexColor(PALETTE["ink"]), spaceAfter=6,
                                splitLongWords=1),
        "title": ParagraphStyle("TitleCustom", parent=base["Title"], fontName=bold_font_name, fontSize=23,
                                 leading=27, alignment=TA_CENTER, textColor=colors.HexColor(PALETTE["navy"]),
                                 spaceAfter=14),
        "h1": ParagraphStyle("H1Custom", parent=base["Heading1"], fontName=bold_font_name, fontSize=17,
                              leading=21, textColor=colors.HexColor(PALETTE["navy"]), spaceBefore=4,
                              spaceAfter=10, keepWithNext=True),
        "h2": ParagraphStyle("H2Custom", parent=base["Heading2"], fontName=bold_font_name, fontSize=12,
                              leading=15, textColor=colors.HexColor(PALETTE["blue"]), spaceBefore=9,
                              spaceAfter=5, keepWithNext=True),
        "h3": ParagraphStyle("H3Custom", parent=base["Heading3"], fontName=bold_font_name, fontSize=10,
                              leading=13, textColor=colors.HexColor(PALETTE["teal"]), spaceBefore=7,
                              spaceAfter=4, keepWithNext=True),
        "caption": ParagraphStyle("CaptionCustom", parent=base["BodyText"], fontName=italic_font_name,
                                   fontSize=8, leading=10, alignment=TA_CENTER,
                                   textColor=colors.HexColor(PALETTE["muted"]), spaceAfter=9),
        "equation": ParagraphStyle("EquationCustom", parent=base["BodyText"], fontName=body_font,
                                    fontSize=11, leading=15, alignment=TA_CENTER,
                                    textColor=colors.HexColor(PALETTE["navy"]), spaceBefore=4, spaceAfter=8),
        "table": ParagraphStyle("TableCustom", parent=base["BodyText"], fontName=body_font, fontSize=7.4,
                                 leading=9.1, textColor=colors.HexColor(PALETTE["ink"]), spaceAfter=0,
                                 splitLongWords=1),
        "code": ParagraphStyle("CodeCustom", parent=base["Code"], fontName="Courier", fontSize=7.6,
                                leading=9.3, leftIndent=10, rightIndent=8, borderColor=colors.HexColor("#E1E8EF"),
                                borderWidth=.4, borderPadding=6, backColor=colors.HexColor("#F4F7FA"), spaceAfter=8),
        "list": ParagraphStyle("ListCustom", parent=base["BodyText"], fontName="Helvetica", fontSize=8.8,
                                leading=11.3, leftIndent=18, firstLineIndent=-10, spaceAfter=3,
                                textColor=colors.HexColor(PALETTE["ink"])),
    }
    story: list[Any] = []
    lines = markdown.splitlines()
    i = 0
    in_code = False
    code_lines: list[str] = []
    first_h1 = True
    page_break_pending = False
    while i < len(lines):
        raw = lines[i]
        value = raw.strip()
        if value.startswith("```"):
            if not in_code:
                in_code = True; code_lines = []
            else:
                story.append(Preformatted("\n".join(code_lines), pstyles["code"]))
                in_code = False
            i += 1; continue
        if in_code:
            code_lines.append(raw); i += 1; continue
        if value == "<!-- PAGEBREAK -->":
            story.append(PageBreak()); page_break_pending = True; i += 1; continue
        if value.startswith("|"):
            raw_rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [cell.strip() for cell in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    raw_rows.append(cells)
                i += 1
            if raw_rows:
                count = len(raw_rows[0])
                data = [[Paragraph(pdf_inline(cell), pstyles["table"]) for cell in row] for row in raw_rows]
                widths = [6.95 * inch / count] * count
                table = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT", splitByRow=1)
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(PALETTE["navy"])),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(PALETTE["pale"])]),
                    ("GRID", (0, 0), (-1, -1), .35, colors.HexColor(PALETTE["line"])),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                ]))
                story.extend([table, Spacer(1, 7)])
            continue
        image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", value)
        if image_match:
            caption, relative = image_match.groups()
            path = (ROOT / "reports" / relative).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Report figure is missing: {path}")
            width = 4.5 * inch if path.name == "cover_art.png" else 6.1 * inch
            img = PdfImage(str(path), width=width, height=width * 900 / 1600, kind="proportional")
            img.hAlign = "CENTER"
            story.extend([img, Paragraph(pdf_inline(caption), pstyles["caption"])])
            i += 1; continue
        heading = re.match(r"^(#{1,3})\s+(.*)$", value)
        if heading:
            level, title = len(heading.group(1)), heading.group(2)
            if level == 1:
                if first_h1:
                    style = pstyles["title"]; first_h1 = False
                else:
                    style = pstyles["h1"]
                page_break_pending = False
            else:
                style = pstyles[f"h{level}"]
            story.append(Paragraph(pdf_inline(title), style)); i += 1; continue
        if value == "$$":
            i += 1; equations = []
            while i < len(lines) and lines[i].strip() != "$$":
                equations.append(lines[i].strip()); i += 1
            story.append(Paragraph(pdf_inline(" ".join(equations)), pstyles["equation"]))
            i += 1; continue
        if value.startswith("- "):
            story.append(Paragraph("&#8226; " + pdf_inline(value[2:]), pstyles["list"]))
            i += 1; continue
        if re.match(r"^\d+\.\s", value):
            number, text = re.match(r"^(\d+)\.\s+(.*)$", value).groups()
            story.append(Paragraph(f"{number}. " + pdf_inline(text), pstyles["list"]))
            i += 1; continue
        if value.startswith("> "):
            story.append(Paragraph("<i>" + pdf_inline(value[2:]) + "</i>", pstyles["body"]))
            i += 1; continue
        if value:
            story.append(Paragraph(pdf_inline(value), pstyles["body"]))
        else:
            story.append(Spacer(1, 3))
        i += 1

    def decorate(page: Any, doc: Any) -> None:
        page.saveState()
        page.setStrokeColor(colors.HexColor(PALETTE["teal"]))
        page.setLineWidth(2.5)
        page.line(.75 * inch, 10.45 * inch, 7.75 * inch, 10.45 * inch)
        page.setFont(body_font, 7.5)
        page.setFillColor(colors.HexColor(PALETTE["muted"]))
        page.drawRightString(7.75 * inch, 10.58 * inch, "NETWORK INTRUSION DETECTION  |  ACADEMIC REPORT")
        page.drawCentredString(4.25 * inch, .38 * inch, f"CUSTOM DECISION TREE  |  {doc.page}")
        page.restoreState()

    doc = SimpleDocTemplate(str(REPORT_PDF), pagesize=letter, rightMargin=.78 * inch,
                            leftMargin=.78 * inch, topMargin=.72 * inch, bottomMargin=.62 * inch,
                            title="Network Intrusion Detection Using a Decision Tree Implemented From Scratch",
                            author="Student placeholder")
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)


def main() -> None:
    if not REPORT_MD.is_file():
        raise FileNotFoundError(f"Create report source first: {REPORT_MD}")
    generate_figures()
    markdown = REPORT_MD.read_text(encoding="utf-8")
    markdown_to_docx(markdown)
    markdown_to_pdf(markdown)
    print(f"Generated figures in {ASSET_DIR}")
    print(f"Generated editable Word report: {REPORT_DOCX}")
    print(f"Generated PDF report: {REPORT_PDF}")


if __name__ == "__main__":
    main()
