"""Remote SDK components: transformation, compression, integration, action/response."""

from __future__ import annotations

from typing import Dict, List, Tuple

from le_sdk.config import RemoteConfig
from le_sdk.data.compression import (
    prune_columns,
    reduce_precision,
    serialize_and_compress,
)
from le_sdk.data.transform import normalize_numeric
from le_sdk.utils import hash_bytes


class DataTransformation:
    """Normalize and clean rows for downstream compression."""

    def __init__(self, config: RemoteConfig):
        self.config = config

    def run(self, rows: List[Dict[str, object]]) -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, float]]]:
        if self.config.normalize_data:
            return normalize_numeric(rows)
        return rows, {}


class DataCompression:
    """Column pruning, precision reduction, and serialization."""

    def __init__(self, config: RemoteConfig):
        self.config = config

    def run(self, rows: List[Dict[str, object]]) -> Tuple[bytes, Dict[str, object]]:
        pruned = prune_columns(rows, self.config)
        reduced = reduce_precision(pruned, self.config.precision)
        compressed, metadata = serialize_and_compress(reduced)
        return compressed, metadata


class IntegrationManager:
    """Remove redundant rows and package payloads for the API."""

    def __init__(self, config: RemoteConfig):
        self.config = config

    def deduplicate(self, rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
        seen = set()
        unique_rows: List[Dict[str, object]] = []
        for row in rows:
            # Stable hash of row content (sorted keys)
            row_items = tuple(sorted(row.items(), key=lambda item: item[0]))
            digest = hash(row_items)
            if digest in seen:
                continue
            seen.add(digest)
            unique_rows.append(row)
        return unique_rows

    def package(self, compressed: bytes, normalization: Dict[str, Dict[str, float]], row_count: int) -> Dict[str, object]:
        return {
            "data": compressed,
            "normalization": normalization,
            "row_count": row_count,
        }


class ActionResponse:
    """Simple response wrapper for decisions coming back from the API."""

    def wrap(self, api_result: Dict[str, object]) -> Dict[str, object]:
        return {
            "decision": api_result.get("decision"),
            "confidence": api_result.get("confidence"),
            "predictions": api_result.get("predictions"),
            "energy": api_result.get("energy"),
            "rows": api_result.get("rows"),
            "dropped_features": api_result.get("dropped_features"),
        }
