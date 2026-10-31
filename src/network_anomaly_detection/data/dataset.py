"""Standard-library reader for the headerless NSL-KDD benchmark files."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path


FEATURE_NAMES = (
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
)
CATEGORICAL_FEATURES = frozenset({"protocol_type", "service", "flag"})
FIELD_COUNT = len(FEATURE_NAMES) + 2
MISSING_TOKENS = frozenset({"", "?"})


@dataclass(frozen=True)
class Dataset:
    """Rows and targets from one NSL-KDD split, with labels kept separately."""

    feature_names: tuple[str, ...]
    feature_types: tuple[str, ...]
    features: tuple[tuple[float | str | None, ...], ...]
    targets: tuple[int, ...]
    labels: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.features)


def load_nsl_kdd(path: str | Path) -> Dataset:
    """Load one NSL-KDD file and validate its canonical 41+label+difficulty layout.

    Numeric missing values are represented as ``None`` for the fitted preprocessor;
    categorical values remain strings (or ``None``). The difficulty field is checked
    as part of the record width but is never returned as a model feature.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"NSL-KDD dataset file does not exist: {file_path}")

    feature_types = tuple("categorical" if name in CATEGORICAL_FEATURES else "numerical" for name in FEATURE_NAMES)
    categorical_indices = {index for index, kind in enumerate(feature_types) if kind == "categorical"}
    rows: list[tuple[float | str | None, ...]] = []
    targets: list[int] = []
    labels: list[str] = []

    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for line_number, raw_row in enumerate(reader, start=1):
            if len(raw_row) != FIELD_COUNT:
                raise ValueError(
                    f"Malformed NSL-KDD row in {file_path} at line {line_number}: "
                    f"expected {FIELD_COUNT} fields, found {len(raw_row)}."
                )
            fields = [field.strip() for field in raw_row]
            label = fields[len(FEATURE_NAMES)].rstrip(".").strip().lower()
            if not label:
                raise ValueError(f"Empty target label in {file_path} at line {line_number}.")

            parsed: list[float | str | None] = []
            for index, value in enumerate(fields[:len(FEATURE_NAMES)]):
                if value in MISSING_TOKENS:
                    parsed.append(None)
                elif index in categorical_indices:
                    parsed.append(value)
                else:
                    try:
                        number = float(value)
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid numeric value {value!r} for feature {FEATURE_NAMES[index]!r} "
                            f"in {file_path} at line {line_number}."
                        ) from error
                    if not math.isfinite(number):
                        raise ValueError(
                            f"Non-finite numeric value {value!r} for feature {FEATURE_NAMES[index]!r} "
                            f"in {file_path} at line {line_number}."
                        )
                    parsed.append(number)
            rows.append(tuple(parsed))
            labels.append(label)
            targets.append(0 if label == "normal" else 1)

    if not rows:
        raise ValueError(f"NSL-KDD dataset is empty: {file_path}")
    return Dataset(FEATURE_NAMES, feature_types, tuple(rows), tuple(targets), tuple(labels))
