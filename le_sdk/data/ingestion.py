"""Dataset ingestion and preprocessing."""

from __future__ import annotations

import csv
from typing import Dict, List, Tuple

from le_sdk.config import RemoteConfig
from le_sdk.utils import is_number, mean, mode, safe_float


class DatasetIngestor:
    """Load and preprocess greenhouse IoT datasets."""

    def __init__(self, config: RemoteConfig):
        self.config = config

    def load(self, path: str) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
        if path.lower().endswith(".csv"):
            rows = self._load_csv(path)
        elif path.lower().endswith(".xlsx"):
            rows = self._load_xlsx(path)
        else:
            raise ValueError("Unsupported dataset format. Use .csv or .xlsx")

        cleaned = self._clean_and_impute(rows)
        stats = {"rows": len(cleaned)}
        return cleaned, stats

    def _load_csv(self, path: str) -> List[Dict[str, object]]:
        with open(path, "r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            return [dict(row) for row in reader]

    def _load_xlsx(self, path: str) -> List[Dict[str, object]]:
        try:
            import openpyxl  # type: ignore
        except Exception as exc:
            raise ImportError(
                "openpyxl is required to read .xlsx files. "
                "Install it or convert the dataset to CSV."
            ) from exc

        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        sheet = workbook.active
        rows_iter = sheet.iter_rows(values_only=True)
        header = next(rows_iter)
        if not header:
            return []
        columns = [str(col).strip() if col is not None else "" for col in header]
        rows: List[Dict[str, object]] = []
        for row in rows_iter:
            record = {columns[i]: (row[i] if i < len(row) else None) for i in range(len(columns))}
            rows.append(record)
        return rows

    def _clean_and_impute(self, rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
        if not rows:
            return []

        columns = list(rows[0].keys())
        cleaned = []
        for row in rows:
            record: Dict[str, object] = {}
            for col in columns:
                value = row.get(col)
                if isinstance(value, str):
                    value = value.strip()
                    if value in self.config.missing_values:
                        value = None
                record[col] = value
            cleaned.append(record)

        # Determine numeric columns
        numeric_cols = []
        for col in columns:
            samples = [r[col] for r in cleaned if r[col] is not None]
            if samples and all(is_number(str(v)) for v in samples[:20]):
                numeric_cols.append(col)

        # Compute imputation stats
        numeric_means = {
            col: mean(safe_float(r[col]) for r in cleaned) for col in numeric_cols
        }
        categorical_modes = {
            col: mode([str(r[col]) for r in cleaned if r[col] is not None])
            for col in columns
            if col not in numeric_cols
        }

        # Impute missing values
        imputed: List[Dict[str, object]] = []
        for row in cleaned:
            record = dict(row)
            for col in columns:
                if record[col] is None:
                    if col in numeric_cols:
                        record[col] = numeric_means[col]
                    else:
                        record[col] = categorical_modes[col]
            imputed.append(record)

        return imputed
