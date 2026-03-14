"""Remote SDK layer: transform, compress, and transmit when necessary."""

from __future__ import annotations

from typing import Dict, List, Tuple

from le_sdk.config import RemoteConfig
from le_sdk.data.ingestion import DatasetIngestor
from le_sdk.remote.components import (
    ActionResponse,
    DataCompression,
    DataTransformation,
    IntegrationManager,
)
from le_sdk.utils import hash_bytes


class RemoteSDK:
    def __init__(self, config: RemoteConfig):
        self.config = config
        self.ingestor = DatasetIngestor(config)
        self.transformer = DataTransformation(config)
        self.compressor = DataCompression(config)
        self.integrator = IntegrationManager(config)
        self.action_response = ActionResponse()
        self._last_payload_hash = None

    def ingest(self, dataset_path: str) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
        return self.ingestor.load(dataset_path)

    def transform_and_compress(self, rows: List[Dict[str, object]]) -> Tuple[Dict[str, object], Dict[str, object]]:
        normalized, norm_stats = self.transformer.run(rows)
        deduped = self.integrator.deduplicate(normalized)
        compressed, metadata = self.compressor.run(deduped)
        payload = self.integrator.package(compressed, norm_stats, len(deduped))
        metadata["deduped_rows"] = len(deduped)
        metadata["removed_redundant_rows"] = len(normalized) - len(deduped)
        return payload, metadata

    def should_send(self, payload: Dict[str, object]) -> bool:
        row_count = payload.get("row_count", 0)
        if row_count < self.config.min_rows_to_send:
            return False
        digest = hash_bytes(payload["data"])  # type: ignore[arg-type]
        if digest == self._last_payload_hash:
            return False
        self._last_payload_hash = digest
        return True

    def handle_api_response(self, api_result: Dict[str, object]) -> Dict[str, object]:
        return self.action_response.wrap(api_result)
