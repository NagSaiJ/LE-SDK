"""Model optimizer: pruning, splitting, and quality checks."""

from __future__ import annotations

from typing import Dict, List, Tuple

from le_sdk.config import CoreConfig
from le_sdk.utils import safe_float


class ModelOptimizer:
    def __init__(self, config: CoreConfig):
        self.config = config

    def optimize(self, rows: List[Dict[str, object]]) -> Dict[str, object]:
        if not rows:
            return {"features": [], "targets": [], "dropped": [], "rows": 0}

        rows = self._drop_invalid(rows)
        features, targets = self._split_features_targets(rows)
        pruned_features, dropped = self._prune_low_variance(features)

        return {
            "features": pruned_features,
            "targets": targets,
            "dropped": dropped,
            "rows": len(pruned_features),
        }

    def _drop_invalid(self, rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
        cleaned: List[Dict[str, object]] = []
        for row in rows:
            if all(value is None for value in row.values()):
                continue
            cleaned.append(row)
        return cleaned

    def _split_features_targets(self, rows: List[Dict[str, object]]) -> Tuple[List[Dict[str, float]], List[float]]:
        target_col = self.config.target_column
        allowed_features = set(self.config.feature_columns or [])
        features: List[Dict[str, float]] = []
        targets: List[float] = []

        for row in rows:
            feature_row: Dict[str, float] = {}
            for key, value in row.items():
                if target_col and key == target_col:
                    continue
                if allowed_features and key not in allowed_features:
                    continue
                val = safe_float(value)
                if val is not None:
                    feature_row[key] = val
            if feature_row:
                features.append(feature_row)
                if target_col and target_col in row:
                    target_val = safe_float(row[target_col])
                    if target_val is not None:
                        targets.append(target_val)
        return features, targets

    def _prune_low_variance(self, features: List[Dict[str, float]]) -> Tuple[List[Dict[str, float]], List[str]]:
        if not features:
            return features, []

        # Compute variance per feature
        keys = sorted({k for row in features for k in row.keys()})
        variance: Dict[str, float] = {}
        for key in keys:
            values = [row.get(key, 0.0) for row in features]
            mean_val = sum(values) / len(values)
            variance[key] = sum((v - mean_val) ** 2 for v in values) / len(values)

        dropped = [k for k, v in variance.items() if v < self.config.variance_threshold]
        if not dropped:
            return features, []

        pruned = []
        for row in features:
            record = {k: v for k, v in row.items() if k not in dropped}
            pruned.append(record)

        return pruned, dropped
