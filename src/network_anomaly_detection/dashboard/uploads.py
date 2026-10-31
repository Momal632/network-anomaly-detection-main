"""Strict feature-only CSV parsing for the prediction workflow."""

from __future__ import annotations

import csv
import io
import math
from typing import Any, Sequence

from ..data.dataset import CATEGORICAL_FEATURES, FEATURE_NAMES, MISSING_TOKENS

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_UPLOAD_ROWS = 5_000


class UploadValidationError(ValueError):
    """An upload is not a valid feature-only NSL-KDD CSV."""


def parse_feature_csv(content: bytes | str, feature_names: Sequence[str] = FEATURE_NAMES) -> tuple[list[list[Any]], bool]:
    """Parse canonical 41-column rows, returning rows and whether headers were used."""
    if isinstance(content, bytes):
        if len(content) > MAX_UPLOAD_BYTES:
            raise UploadValidationError(f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise UploadValidationError("CSV must be UTF-8 encoded.") from error
    else:
        text = content
        if len(text.encode("utf-8")) > MAX_UPLOAD_BYTES:
            raise UploadValidationError(f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
    if not text.strip():
        raise UploadValidationError("CSV is empty.")

    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as error:
        raise UploadValidationError(f"Could not parse CSV: {error}") from error
    rows = [[value.strip() for value in row] for row in rows]
    if not rows or any(not row or all(value == "" for value in row) for row in rows):
        raise UploadValidationError("CSV contains an empty row.")
    canonical = tuple(feature_names)
    first = rows[0]
    header_markers = set(first) & (set(canonical) | {"label", "difficulty"})
    headered = len(first) == len(canonical) and set(first) == set(canonical)
    if header_markers and not headered:
        if len(set(first)) != len(first):
            raise UploadValidationError("Header contains duplicate column names.")
        if "label" in first or "difficulty" in first:
            raise UploadValidationError("Prediction uploads must contain features only. Remove label and difficulty.")
        missing = sorted(set(canonical) - set(first))
        unexpected = sorted(set(first) - set(canonical))
        details = []
        if missing: details.append("missing: " + ", ".join(missing[:5]))
        if unexpected: details.append("unexpected: " + ", ".join(unexpected[:5]))
        raise UploadValidationError("Header must contain every canonical feature exactly once" + (" (" + "; ".join(details) + ")." if details else "."))
    if headered:
        if len(set(first)) != len(first):
            raise UploadValidationError("Header contains duplicate feature names.")
        if set(first) != set(canonical):
            raise UploadValidationError("Header must contain each of the 41 canonical feature names exactly once.")
        positions = [first.index(name) for name in canonical]
        data_rows = rows[1:]
    else:
        if any(value in {"label", "difficulty"} for value in first):
            raise UploadValidationError("Upload only the 41 feature columns. Remove label and difficulty.")
        if len(first) != len(canonical):
            raise UploadValidationError(f"Expected exactly {len(canonical)} feature columns; found {len(first)}. Upload features only; omit label and difficulty.")
        positions = list(range(len(canonical)))
        data_rows = rows
    if not data_rows:
        raise UploadValidationError("CSV contains a header but no feature rows.")
    if len(data_rows) > MAX_UPLOAD_ROWS:
        raise UploadValidationError(f"CSV has {len(data_rows):,} rows; the limit is {MAX_UPLOAD_ROWS:,}. Split the upload into smaller files.")

    parsed: list[list[Any]] = []
    categories = CATEGORICAL_FEATURES
    for row_number, raw in enumerate(data_rows, start=2 if headered else 1):
        if len(raw) != len(canonical):
            raise UploadValidationError(f"Row {row_number} has {len(raw)} columns; expected {len(canonical)}.")
        ordered = [raw[position] for position in positions]
        result: list[Any] = []
        for name, value in zip(canonical, ordered):
            if value in MISSING_TOKENS:
                result.append(None)
            elif name in categories:
                result.append(value)
            else:
                try:
                    number = float(value)
                except (ValueError, OverflowError) as error:
                    raise UploadValidationError(f"Row {row_number}: feature {name!r} must be numeric or a recognized missing token.") from error
                if not math.isfinite(number):
                    raise UploadValidationError(f"Row {row_number}: feature {name!r} must be finite.")
                result.append(number)
        parsed.append(result)
    return parsed, headered
