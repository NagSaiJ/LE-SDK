"""Demo: end-to-end pipeline for Low-Energy AI SDK."""

from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.request

from le_sdk.config import RemoteConfig
from le_sdk.remote.remote_sdk import RemoteSDK


def _call_remote_api(endpoint: str, payload: dict) -> dict:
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
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def run_demo(dataset_path: str, endpoint: str) -> None:
    remote_config = RemoteConfig()
    remote_config.essential_columns = ["Tout", "Hout", "Irr", "Wv"]
    remote_config.precision = None
    remote_config.normalize_data = False
    remote = RemoteSDK(remote_config)

    rows, stats = remote.ingest(dataset_path)
    payload, compression = remote.transform_and_compress(rows)

    print("Dataset stats:", stats)
    print("Compression stats:", compression)

    if not remote.should_send(payload):
        print("Remote SDK decided not to send data (no changes or below threshold).")
        return

    api_result = _call_remote_api(endpoint, payload)

    result = remote.handle_api_response(api_result)
    print("Inference result summary:")
    print("- Rows processed:", result.get("rows"))
    print("- Dropped features:", result.get("dropped_features"))
    print("- Sample predictions:", result.get("predictions", [])[:5])
    print("- Energy metrics:", result.get("energy"))
    print("- Decision:", result.get("decision"))
    print("- Confidence:", result.get("confidence"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Low-Energy AI SDK demo")
    parser.add_argument(
        "--dataset",
        default="greenhouse.xlsx",
        help="Path to greenhouse dataset (.csv or .xlsx)",
    )
    parser.add_argument(
        "--endpoint",
        default="https://nagasaij.pythonanywhere.com/infer",
        help="Core SDK inference endpoint",
    )
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")

    run_demo(args.dataset, args.endpoint)


if __name__ == "__main__":
    main()
