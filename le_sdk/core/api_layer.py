"""API layer that receives compressed data and drives core SDK components."""

from __future__ import annotations

from typing import Dict

from le_sdk.config import CoreConfig
from le_sdk.core.inference_engine import CoreInferenceEngine
from le_sdk.core.model_optimizer import ModelOptimizer
from le_sdk.data.compression import decompress_and_deserialize


class APILayer:
    def __init__(self, config: CoreConfig):
        self.config = config
        self.optimizer = ModelOptimizer(config)
        self.inference_engine = CoreInferenceEngine(config)
        self.decision_threshold = 0.5

    def handle_request(self, payload: Dict[str, object]) -> Dict[str, object]:
        compressed = payload.get("data")
        if compressed is None:
            raise ValueError("Payload missing compressed data")

        rows = decompress_and_deserialize(compressed)  # type: ignore[arg-type]
        optimized = self.optimizer.optimize(rows)
        result = self.inference_engine.run_inference(optimized)
        return self._make_decision(result)

    def _make_decision(self, result: Dict[str, object]) -> Dict[str, object]:
        predictions = result.get("predictions", [])
        if not predictions:
            decision = "no_data"
            confidence = 0.0
        else:
            avg_pred = sum(predictions) / len(predictions)
            decision = "optimize_growth" if avg_pred >= self.decision_threshold else "maintain_conditions"
            confidence = round(min(max(avg_pred, 0.0), 1.0), 4)

        result.update(
            {
                "decision": decision,
                "confidence": confidence,
            }
        )
        return result
