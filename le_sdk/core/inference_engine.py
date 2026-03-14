"""Core inference engine for low-energy execution."""

from __future__ import annotations

from typing import Dict

from le_sdk.config import CoreConfig
from le_sdk.core.model import LightweightModel
from le_sdk.energy.monitor import EnergyMonitor


class CoreInferenceEngine:
    def __init__(self, config: CoreConfig):
        self.config = config
        self.model = LightweightModel.load(config.model_path)

    def run_inference(self, optimized_payload: Dict[str, object]) -> Dict[str, object]:
        features = optimized_payload.get("features", [])
        if not isinstance(features, list):
            raise ValueError("Optimized payload missing features")

        with EnergyMonitor(self.config) as monitor:
            predictions = self.model.predict(features)

        return {
            "predictions": predictions,
            "energy": monitor.metrics,
            "rows": optimized_payload.get("rows", 0),
            "dropped_features": optimized_payload.get("dropped", []),
        }
