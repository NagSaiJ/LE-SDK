"""Benchmark TFLite vs Low-Energy SDK inference.

Runs inference on the same dataset and reports:
- Total energy (J)
- Energy per sample (J)
- Average latency (ms)
- CPU utilization (%)

Energy measurement attempts to read RAPL counters if available. If not,
falls back to a CPU-utilization based estimate (linear model).
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import signal
import subprocess
import time
from typing import Dict, List, Tuple

import numpy as np
try:
    import tflite_runtime.interpreter as tflite
except Exception:
    import tensorflow as tf
    tflite = tf.lite

from le_sdk.utils import estimate_energy


FEATURE_COLUMNS = ["Tout", "Hout", "Irr", "Wv"]
DEFAULT_MODEL_JSON = os.path.join(os.path.dirname(__file__), "models", "greenhouse_lr.json")


def measure_energy() -> float | None:
    """Read energy counter in microjoules via RAPL if available.

    Returns:
        Energy counter in joules if available, else None.
    """

    rapl_paths = [
        "/sys/class/powercap/intel-rapl:0/energy_uj",
        "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj",
    ]
    for path in rapl_paths:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    micro_j = int(handle.read().strip())
                return micro_j / 1_000_000.0
            except Exception:
                return None
    return None


def _parse_powermetrics(output: str) -> List[float]:
    samples: List[float] = []
    for line in output.splitlines():
        text = line.strip()
        if text.startswith("CPU Power:"):
            try:
                value = float(text.split(":")[1].strip().split(" ")[0])
                samples.append(value)
            except Exception:
                continue
        elif text.startswith("Processor Power:"):
            try:
                value = float(text.split(":")[1].strip().split(" ")[0])
                samples.append(value)
            except Exception:
                continue
    return samples


def _run_powermetrics_during(fn, inputs: np.ndarray) -> Tuple[np.ndarray, float | None]:
    """Run powermetrics while executing fn, return outputs and avg CPU power (W)."""

    if platform.system() != "Darwin":
        return fn(inputs), None

    cmd = ["powermetrics", "--samplers", "smc", "-i", "100"]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except Exception:
        return fn(inputs), None

    try:
        outputs = fn(inputs)
    finally:
        try:
            proc.send_signal(signal.SIGINT)
            out, _ = proc.communicate(timeout=5)
        except Exception:
            proc.kill()
            out = ""

    samples = _parse_powermetrics(out)
    if not samples:
        return outputs, None

    avg_power = sum(samples) / len(samples)
    return outputs, avg_power


def load_csv_dataset(path: str) -> np.ndarray:
    """Load CSV with header into a NumPy array of features."""

    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append([float(row.get(col, 0.0) or 0.0) for col in FEATURE_COLUMNS])
    if not rows:
        raise ValueError("Dataset is empty or missing required columns.")
    return np.array(rows, dtype=np.float32)


def run_tflite_inference(model_path: str, inputs: np.ndarray) -> np.ndarray:
    """Run TFLite inference for all inputs."""

    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    outputs = []
    for row in inputs:
        input_data = np.expand_dims(row, axis=0).astype(input_details["dtype"])
        interpreter.set_tensor(input_details["index"], input_data)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"])
        outputs.append(float(output.squeeze()))
    return np.array(outputs, dtype=np.float32)


def run_le_sdk_inference(inputs: np.ndarray, model_json_path: str = DEFAULT_MODEL_JSON) -> np.ndarray:
    """Run inference using the lightweight SDK linear regression model."""

    import json

    if not os.path.exists(model_json_path):
        raise FileNotFoundError(f"Model JSON not found: {model_json_path}")

    with open(model_json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    weights = payload.get("weights", {})
    bias = float(payload.get("bias", 0.0))

    weight_vec = np.array([float(weights.get(col, 0.0)) for col in FEATURE_COLUMNS], dtype=np.float32)
    preds = inputs.dot(weight_vec) + bias
    return preds.astype(np.float32)


def benchmark(fn, inputs: np.ndarray, cpu_tdp_watts: float) -> Dict[str, float]:
    """Benchmark a callable for energy, latency, and CPU utilization."""

    start_wall = time.perf_counter()
    start_cpu = time.process_time()

    _, avg_power = _run_powermetrics_during(fn, inputs)

    end_cpu = time.process_time()
    end_wall = time.perf_counter()

    latency = end_wall - start_wall
    cpu_time = end_cpu - start_cpu
    cpu_util = (cpu_time / latency * 100.0) if latency > 0 else 0.0

    if avg_power is not None:
        total_energy = avg_power * latency
    else:
        start_energy = measure_energy()
        end_energy = measure_energy()
        if start_energy is not None and end_energy is not None:
            total_energy = max(end_energy - start_energy, 0.0)
            avg_power = total_energy / latency if latency > 0 else 0.0
        else:
            est = estimate_energy(latency, cpu_util, cpu_tdp_watts)
            total_energy = est["energy_j"]
            avg_power = est["avg_power_watts"]

    per_sample = total_energy / len(inputs)
    avg_latency_ms = (latency / len(inputs)) * 1000.0

    return {
        "total_energy_j": round(total_energy, 6),
        "energy_per_sample_j": round(per_sample, 9),
        "avg_latency_ms": round(avg_latency_ms, 6),
        "cpu_util_pct": round(min(max(cpu_util, 0.0), 100.0), 2),
        "avg_power_watts": round(avg_power, 6),
        "samples": len(inputs),
    }


def print_table(results: Dict[str, Dict[str, float]]) -> None:
    headers = [
        "Method",
        "Total Energy (J)",
        "Energy/Sample (J)",
        "Avg Latency (ms)",
        "CPU Util (%)",
    ]

    rows = []
    for name, metrics in results.items():
        rows.append(
            [
                name,
                metrics["total_energy_j"],
                metrics["energy_per_sample_j"],
                metrics["avg_latency_ms"],
                metrics["cpu_util_pct"],
            ]
        )

    col_widths = [max(len(str(val)) for val in [hdr] + [row[i] for row in rows]) for i, hdr in enumerate(headers)]

    def fmt_row(values: List[object]) -> str:
        return " | ".join(str(val).ljust(col_widths[i]) for i, val in enumerate(values))

    print(fmt_row(headers))
    print("-+-".join("-" * w for w in col_widths))
    for row in rows:
        print(fmt_row(row))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TFLite vs Low-Energy SDK")
    parser.add_argument("--tflite-model", default="greenhouse_model.tflite", help="Path to TFLite model")
    parser.add_argument("--dataset", default="greenhouse.csv", help="Path to CSV dataset")
    parser.add_argument("--cpu-tdp-watts", type=float, default=95.0, help="CPU TDP for energy estimate")
    args = parser.parse_args()

    if not os.path.exists(args.tflite_model):
        raise FileNotFoundError(f"TFLite model not found: {args.tflite_model}")
    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")

    inputs = load_csv_dataset(args.dataset)

    results = {}
    results["TFLite"] = benchmark(lambda x: run_tflite_inference(args.tflite_model, x), inputs, args.cpu_tdp_watts)
    results["LE SDK"] = benchmark(lambda x: run_le_sdk_inference(x), inputs, args.cpu_tdp_watts)

    print("Benchmark Summary")
    print_table(results)


if __name__ == "__main__":
    main()
