"""Local UI server for the Low-Energy SDK demo (Flask-free)."""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Tuple

from le_sdk.config import RemoteConfig
from le_sdk.remote.remote_sdk import RemoteSDK

DEFAULT_DATASET = os.path.join(os.path.dirname(__file__), "greenhouse.xlsx")
DEFAULT_ENDPOINT = "https://nagasaij.pythonanywhere.com/infer"
DEFAULT_CPU_TDP_WATTS = 95.0
DEFAULT_TFLITE_MODEL = os.path.join(os.path.dirname(__file__), "greenhouse_model.tflite")
DEFAULT_TFLITE_DATASET = os.path.join(os.path.dirname(__file__), "greenhouse.csv")


def _call_remote_api(endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    encoded = base64.b64encode(payload["data"]).decode("ascii")
    request_body = {
        "data_b64": encoded,
        "normalization": payload.get("normalization", {}),
        "row_count": payload.get("row_count", 0),
    }
    data = json.dumps(request_body).encode("utf-8")
    req = urllib.request.Request(
        endpoint, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _run_tflite_compare(
    tflite_model: str, dataset_csv: str, cpu_tdp_watts: float
) -> Dict[str, Any]:
    try:
        from compare_tflite import benchmark, load_csv_dataset, run_le_sdk_inference, run_tflite_inference
    except Exception as exc:
        return {"error": f"Failed to import compare_tflite: {exc}"}

    if not os.path.exists(tflite_model):
        return {"error": f"TFLite model not found: {tflite_model}"}
    if not os.path.exists(dataset_csv):
        return {"error": f"CSV dataset not found: {dataset_csv}"}

    try:
        inputs = load_csv_dataset(dataset_csv)
        tflite_metrics = benchmark(
            lambda x: run_tflite_inference(tflite_model, x), inputs, cpu_tdp_watts
        )
        sdk_metrics = benchmark(lambda x: run_le_sdk_inference(x), inputs, cpu_tdp_watts)
        return {"tflite": tflite_metrics, "le_sdk": sdk_metrics}
    except Exception as exc:
        return {"error": f"TFLite benchmark failed: {exc}"}




class UIServer(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: str) -> None:
        with open(path, "rb") as handle:
            body = handle.read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send_file(os.path.join(os.path.dirname(__file__), "ui", "index.html"))
            return
        self.send_error(404, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/run":
            self._send_json(404, {"error": "Not found"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length)
        try:
            request_body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        dataset_path = request_body.get("dataset_path") or DEFAULT_DATASET
        endpoint = request_body.get("endpoint") or DEFAULT_ENDPOINT
        tflite_model = request_body.get("tflite_model") or DEFAULT_TFLITE_MODEL
        tflite_dataset = request_body.get("tflite_dataset") or DEFAULT_TFLITE_DATASET

        if not os.path.exists(dataset_path):
            self._send_json(400, {"error": f"Dataset not found: {dataset_path}"})
            return

        remote_config = RemoteConfig()
        remote_config.essential_columns = ["Tout", "Hout", "Irr", "Wv"]
        remote_config.precision = None
        remote_config.normalize_data = False
        remote = RemoteSDK(remote_config)

        rows, stats = remote.ingest(dataset_path)
        payload, compression = remote.transform_and_compress(rows)

        api_result = _call_remote_api(endpoint, payload)
        tflite_compare = _run_tflite_compare(tflite_model, tflite_dataset, DEFAULT_CPU_TDP_WATTS)

        response = {
            "dataset_stats": stats,
            "compression_stats": compression,
            "api_result": api_result,
            "tflite_compare": tflite_compare,
        }
        self._send_json(200, response)


def main() -> None:
    host = "127.0.0.1"
    port = 8080
    server = HTTPServer((host, port), UIServer)
    print(f"UI running at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
