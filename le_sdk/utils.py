"""Utility helpers for the SDK."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Iterable, List, Optional


def is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except Exception:
        return False


def safe_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def mean(values: Iterable[float]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def mode(values: Iterable[str]) -> Optional[str]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def chunked(rows: List[dict], size: int) -> List[List[dict]]:
    if size <= 0:
        return [rows]
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def estimate_energy(latency_s: float, cpu_util_pct: float, cpu_tdp_watts: float) -> dict:
    """Estimate energy using P_avg = CPU_utilization * P_max, E = P_avg * t."""
    util = min(max(cpu_util_pct, 0.0), 100.0)
    p_avg = (util / 100.0) * cpu_tdp_watts
    energy = p_avg * max(latency_s, 0.0)
    return {
        "avg_power_watts": round(p_avg, 6),
        "energy_j": round(energy, 6),
        "cpu_util_pct": round(util, 2),
    }
