"""Convert greenhouse.xlsx to CSV for benchmarking."""

from __future__ import annotations

import csv
import os
import sys
from typing import Iterable


def _from_openpyxl(xlsx_path: str, csv_path: str) -> None:
    import openpyxl  # type: ignore

    workbook = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    sheet = workbook.active
    rows_iter = sheet.iter_rows(values_only=True)
    header = next(rows_iter)
    if not header:
        raise ValueError("XLSX has no header row")

    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(header))
        for row in rows_iter:
            writer.writerow(list(row))


def _from_pandas(xlsx_path: str, csv_path: str) -> None:
    import pandas as pd  # type: ignore

    df = pd.read_excel(xlsx_path)
    df.to_csv(csv_path, index=False)


def main() -> None:
    xlsx_path = sys.argv[1] if len(sys.argv) > 1 else "greenhouse.xlsx"
    csv_path = sys.argv[2] if len(sys.argv) > 2 else "greenhouse.csv"

    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(f"XLSX not found: {xlsx_path}")

    try:
        _from_openpyxl(xlsx_path, csv_path)
    except Exception:
        _from_pandas(xlsx_path, csv_path)

    if not os.path.exists(csv_path):
        raise RuntimeError("CSV conversion failed")

    print(f"Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()
