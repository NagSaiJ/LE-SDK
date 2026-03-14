"""Generate a TFLite model from the saved greenhouse linear regression weights."""

from __future__ import annotations

import json
import os

import numpy as np
import tensorflow as tf

FEATURE_COLUMNS = ["Tout", "Hout", "Irr", "Wv"]
DEFAULT_MODEL_JSON = os.path.join(os.path.dirname(__file__), "models", "greenhouse_lr.json")
DEFAULT_OUT = os.path.join(os.path.dirname(__file__), "greenhouse_model.tflite")


def main() -> None:
    if not os.path.exists(DEFAULT_MODEL_JSON):
        raise FileNotFoundError(f"Model JSON not found: {DEFAULT_MODEL_JSON}")

    with open(DEFAULT_MODEL_JSON, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    weights = payload.get("weights", {})
    bias = float(payload.get("bias", 0.0))

    weight_vec = np.array([float(weights.get(col, 0.0)) for col in FEATURE_COLUMNS], dtype=np.float32)
    weight_matrix = weight_vec.reshape((4, 1))
    bias_vec = np.array([bias], dtype=np.float32)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(4,), name="features"),
        tf.keras.layers.Dense(1, use_bias=True, name="linear"),
    ])
    model.set_weights([weight_matrix, bias_vec])

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    with open(DEFAULT_OUT, "wb") as handle:
        handle.write(tflite_model)

    print(f"Saved TFLite model to {DEFAULT_OUT}")


if __name__ == "__main__":
    main()
