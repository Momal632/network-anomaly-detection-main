"""Metric calculations and validation experiment helpers."""

from .experiments import (
    StratifiedIndices, evaluate_model_on_dataset, fit_final_model, majority_class,
    select_tree_depth, stratified_split_indices,
)
from .metrics import classification_metrics, confusion_matrix, evaluate_binary, roc_curve_auc

__all__ = [
    "StratifiedIndices", "classification_metrics", "confusion_matrix", "evaluate_binary",
    "evaluate_model_on_dataset", "fit_final_model", "majority_class", "roc_curve_auc",
    "select_tree_depth", "stratified_split_indices",
]
