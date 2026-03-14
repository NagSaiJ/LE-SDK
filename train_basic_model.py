"""Train the same Linear Regression model as basic_app.py and export to JSON."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def main() -> None:
    file_name = "greenhouse.xlsx"
    if not os.path.exists(file_name):
        raise FileNotFoundError(f"Dataset not found: {file_name}")

    df = pd.read_excel(file_name)
    df["Inside_Temp"] = (df["Tin1"] + df["Tin2"]) / 2

    feature_cols = ["Tout", "Hout", "Irr", "Wv"]
    X = df[feature_cols]
    y = df["Inside_Temp"]

    X = X.fillna(X.mean())
    y = y.fillna(y.mean())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    payload = {
        "feature_order": feature_cols,
        "weights": {col: float(coef) for col, coef in zip(feature_cols, model.coef_)},
        "bias": float(model.intercept_),
    }

    os.makedirs("models", exist_ok=True)
    out_path = "models/greenhouse_lr.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
