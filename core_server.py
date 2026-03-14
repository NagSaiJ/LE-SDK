"""Minimal HTTP server for Core API (Flask-free)."""

from __future__ import annotations

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

from le_sdk.config import CoreConfig
from le_sdk.core.api_layer import APILayer


class CoreAPIHandler(BaseHTTPRequestHandler):
    server_version = "CoreAPI/0.1"

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/infer":
            self._send_json(404, {"error": "Not found"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON"})
            return

        data_b64 = payload.get("data_b64")
        if not data_b64:
            self._send_json(400, {"error": "Missing data_b64"})
            return

        try:
            compressed = base64.b64decode(data_b64)
        except Exception:
            self._send_json(400, {"error": "Invalid base64"})
            return

        api_payload = {
            "data": compressed,
            "normalization": payload.get("normalization", {}),
            "row_count": payload.get("row_count", 0),
        }

        result = self.server.api.handle_request(api_payload)  # type: ignore[attr-defined]
        self._send_json(200, result)


def build_api(model_path: str | None) -> APILayer:
    core_config = CoreConfig()
    core_config.feature_columns = ["Tout", "Hout", "Irr", "Wv"]
    if model_path:
        core_config.model_path = model_path
    return APILayer(core_config)


def main() -> None:
    parser = argparse.ArgumentParser(description="Core API server (Flask-free)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--model", default="models/greenhouse_lr.json")
    args = parser.parse_args()

    api = build_api(args.model)
    server = HTTPServer((args.host, args.port), CoreAPIHandler)
    server.api = api  # type: ignore[attr-defined]

    print(f"Core API running at http://{args.host}:{args.port}/infer")
    server.serve_forever()


if __name__ == "__main__":
    main()
