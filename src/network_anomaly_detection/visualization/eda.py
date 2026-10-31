"""Training-split summaries used by the dataset inspection charts."""

from __future__ import annotations

from collections import Counter
from statistics import fmean, median
from typing import Any

from ..data.dataset import CATEGORICAL_FEATURES, Dataset


def summarize_dataset(dataset: Dataset, histogram_bins: int = 30) -> dict[str, Any]:
    """Calculate real class, category, protocol and numeric summaries.

    Missing feature values are excluded from numeric statistics and counted
    explicitly; no missing value is silently replaced for exploratory plots.
    """
    if histogram_bins < 1:
        raise ValueError("histogram_bins must be positive.")
    binary_counts = Counter(dataset.targets)
    attack_counts = Counter(label for label in dataset.labels if label != "normal")
    categorical_indices = {name: dataset.feature_names.index(name) for name in CATEGORICAL_FEATURES}
    protocol_index = categorical_indices["protocol_type"]
    service_index = categorical_indices["service"]
    protocols = Counter(_display_category(row[protocol_index]) for row in dataset.features)
    services = Counter(_display_category(row[service_index]) for row in dataset.features)
    protocol_attacks: dict[str, Counter[str]] = {}
    for row, label in zip(dataset.features, dataset.labels):
        protocol = _display_category(row[protocol_index])
        counts = protocol_attacks.setdefault(protocol, Counter())
        counts["total"] += 1
        counts["attack"] += label != "normal"

    numeric_summaries: dict[str, Any] = {}
    for index, (name, kind) in enumerate(zip(dataset.feature_names, dataset.feature_types)):
        if kind != "numerical":
            continue
        observed = [row[index] for row in dataset.features if row[index] is not None]
        values = [float(value) for value in observed]
        if values:
            low, high = min(values), max(values)
            counts = [0] * histogram_bins
            if low == high:
                counts[0] = len(values)
                edges = [low, high]
                labels = [f"{low:g}"]
            else:
                width = (high - low) / histogram_bins
                for value in values:
                    bucket = min(histogram_bins - 1, int((value - low) / width))
                    counts[bucket] += 1
                edges = [low + position * width for position in range(histogram_bins + 1)]
                labels = [f"{edges[pos]:.5g}–{edges[pos + 1]:.5g}" for pos in range(histogram_bins)]
            numeric_summaries[name] = {
                "count": len(values), "missing": len(dataset.features) - len(values),
                "minimum": low, "maximum": high, "mean": fmean(values), "median": median(values),
                "histogram": {"bin_labels": labels, "counts": counts, "edges": edges},
            }
        else:
            numeric_summaries[name] = {
                "count": 0, "missing": len(dataset.features), "minimum": None,
                "maximum": None, "mean": None, "median": None,
                "histogram": {"bin_labels": [], "counts": [], "edges": []},
            }

    return {
        "rows": len(dataset),
        "feature_count": len(dataset.feature_names),
        "binary_class_distribution": {"normal": binary_counts.get(0, 0), "attack": binary_counts.get(1, 0)},
        "attack_label_distribution": dict(attack_counts.most_common()),
        "protocol_distribution": dict(protocols.most_common()),
        "service_distribution": dict(services.most_common()),
        "protocol_attack_proportions": {
            protocol: {
                "attack_count": counts["attack"], "total_count": counts["total"],
                "attack_proportion": counts["attack"] / counts["total"],
            }
            for protocol, counts in sorted(protocol_attacks.items())
        },
        "numerical_features": numeric_summaries,
        "missing_feature_values": sum(value is None for row in dataset.features for value in row),
        "duplicate_feature_and_label_rows": len(dataset.features) - len(set(zip(dataset.features, dataset.targets))),
    }


def _display_category(value: Any) -> str:
    return "(missing)" if value is None else str(value)
