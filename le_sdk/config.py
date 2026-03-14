"""Configuration for the Low-Energy AI SDK."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class RemoteConfig:
    """Configuration for the Remote SDK (no model access)."""

    # Columns to keep during compression; None means keep all columns.
    essential_columns: Optional[List[str]] = None

    # Numeric precision for compression. None disables rounding.
    precision: Optional[int] = None

    # Remote SDK behavior.
    min_rows_to_send: int = 1

    # Data transform behavior.
    normalize_data: bool = False

    # Missing value placeholders.
    missing_values: List[str] = field(default_factory=lambda: ["", "NA", "N/A", "NULL", "null", "None"])


@dataclass
class CoreConfig:
    """Configuration for the API/Core SDK (model + inference)."""

    # Variance threshold for pruning low-signal numeric features.
    variance_threshold: float = 0.0

    # Optional target column for splitting (if present).
    target_column: Optional[str] = None

    # Optional list of feature columns; if None, use all numeric columns.
    feature_columns: Optional[List[str]] = None

    # Model path for Core Inference Engine.
    model_path: str = "models/greenhouse_lr.json"

    # Energy monitoring parameters.
    cpu_tdp_watts: float = 95.0

    # API behavior.
    split_ratio: float = 0.8

    # Logging
    energy_log_path: str = "logs/energy.log"
