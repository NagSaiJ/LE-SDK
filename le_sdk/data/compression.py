"""Compression and lightweight serialization."""

from __future__ import annotations

import json
import zlib
from typing import Dict, List, Optional, Tuple

from le_sdk.config import RemoteConfig
from le_sdk.utils import safe_float


def prune_columns(rows: List[Dict[str, object]], config: RemoteConfig) -> List[Dict[str, object]]:
    if not rows:
        return []
    if not config.essential_columns:
        return rows
    keep = set(config.essential_columns)
    return [{k: v for k, v in row.items() if k in keep} for row in rows]


def reduce_precision(rows: List[Dict[str, object]], precision: Optional[int]) -> List[Dict[str, object]]:
    if not rows:
        return []
    if precision is None:
        return rows
    compressed: List[Dict[str, object]] = []
    for row in rows:
        record = {}
        for key, value in row.items():
            val = safe_float(value) if value is not None else None
            if val is None:
                record[key] = value
            else:
                record[key] = round(val, precision)
        compressed.append(record)
    return compressed


def _json_fallback(value: object) -> str:
    # Convert non-JSON-serializable types (e.g., datetime) to string.
    return str(value)


def serialize_and_compress(rows: List[Dict[str, object]]) -> Tuple[bytes, Dict[str, object]]:
    payload = json.dumps(
        rows, separators=(",", ":"), ensure_ascii=True, default=_json_fallback
    ).encode("utf-8")
    compressed = zlib.compress(payload, level=6)
    metadata = {
        "raw_size": len(payload),
        "compressed_size": len(compressed),
        "compression_ratio": round(len(compressed) / max(len(payload), 1), 4),
    }
    return compressed, metadata


def decompress_and_deserialize(blob: bytes) -> List[Dict[str, object]]:
    decompressed = zlib.decompress(blob)
    return json.loads(decompressed.decode("utf-8"))
