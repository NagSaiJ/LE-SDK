"""Data normalization and cleansing utilities."""

from __future__ import annotations

from typing import Dict, List, Tuple

from le_sdk.utils import safe_float


def normalize_numeric(rows: List[Dict[str, object]]) -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, float]]]:
    if not rows:
        return [], {}

    columns = list(rows[0].keys())
    numeric_cols = []
    for col in columns:
        values = [safe_float(r[col]) for r in rows]
        if all(v is not None for v in values):
            numeric_cols.append(col)

    stats: Dict[str, Dict[str, float]] = {}
    normalized: List[Dict[str, object]] = []

    for col in numeric_cols:
        values = [safe_float(r[col]) for r in rows]
        min_val = min(values) if values else 0.0
        max_val = max(values) if values else 1.0
        if max_val == min_val:
            max_val = min_val + 1.0
        stats[col] = {"min": min_val, "max": max_val}

    for row in rows:
        record = dict(row)
        for col in numeric_cols:
            val = safe_float(row[col])
            if val is None:
                continue
            min_val = stats[col]["min"]
            max_val = stats[col]["max"]
            record[col] = (val - min_val) / (max_val - min_val)
        normalized.append(record)

    return normalized, stats
