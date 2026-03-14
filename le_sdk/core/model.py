"""Lightweight model loader and predictor."""

from __future__ import annotations

import json
from typing import Dict, List


class LightweightModel:
    def __init__(self, weights: Dict[str, float], bias: float, feature_order: List[str]):
        self.weights = weights
        self.bias = bias
        self.feature_order = feature_order

    @classmethod
    def load(cls, path: str) -> "LightweightModel":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(
            weights=payload.get("weights", {}),
            bias=payload.get("bias", 0.0),
            feature_order=payload.get("feature_order", []),
        )

    def predict(self, features: List[Dict[str, float]]) -> List[float]:
        outputs: List[float] = []
        for row in features:
            score = self.bias
            if self.feature_order:
                for name in self.feature_order:
                    score += row.get(name, 0.0) * self.weights.get(name, 0.0)
            else:
                for name, weight in self.weights.items():
                    score += row.get(name, 0.0) * weight
            # If no weights matched, fallback to mean of values for stability
            if not self.weights:
                values = list(row.values())
                score = sum(values) / len(values) if values else 0.0
            outputs.append(score)
        return outputs
