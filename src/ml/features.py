"""Shared pre-transaction feature engineering for batch, streaming, and API scoring."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

ALLOWED_TYPES = ("TRANSFER", "CASH_OUT")

LEAKY_OR_EXCLUDED_COLUMNS = (
    "newbalanceOrig",
    "newbalanceDest",
    "isFlaggedFraud",
    "nameOrig",
    "nameDest",
)

FEATURE_COLUMNS = [
    "is_transfer",
    "hour_of_day",
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "orig_balance_minus_amount",
    "amount_to_orig_balance_ratio",
    "orig_balance_is_zero",
    "dest_balance_is_zero",
]


def build_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly pre-transaction numeric features from raw PaySim columns."""
    out = pd.DataFrame(index=df.index)
    tx_type = df["type"].astype(str).str.upper()
    amount = df["amount"].astype("float64")
    old_orig = df["oldbalanceOrg"].astype("float64")
    old_dest = df["oldbalanceDest"].astype("float64")
    step = df["step"].astype("int64")

    out["is_transfer"] = (tx_type == "TRANSFER").astype("float32")
    out["hour_of_day"] = (step % 24).astype("float32")
    out["amount"] = amount.astype("float32")
    out["log_amount"] = np.log1p(np.clip(amount, 0.0, None)).astype("float32")
    out["oldbalanceOrg"] = old_orig.astype("float32")
    out["oldbalanceDest"] = old_dest.astype("float32")
    out["orig_balance_minus_amount"] = (old_orig - amount).astype("float32")
    out["amount_to_orig_balance_ratio"] = (amount / (old_orig + 1.0)).astype("float32")
    out["orig_balance_is_zero"] = (old_orig == 0.0).astype("float32")
    out["dest_balance_is_zero"] = (old_dest == 0.0).astype("float32")
    return out[FEATURE_COLUMNS]


def build_features_row(record: dict[str, Any]) -> dict[str, float]:
    """Build strictly pre-transaction feature dict for a single event (River or FastAPI)."""
    tx_type = str(record["type"]).upper()
    amount = float(record["amount"])
    old_orig = float(record["oldbalanceOrg"])
    old_dest = float(record["oldbalanceDest"])
    step = int(record["step"])

    return {
        "is_transfer": 1.0 if tx_type == "TRANSFER" else 0.0,
        "hour_of_day": float(step % 24),
        "amount": amount,
        "log_amount": math.log1p(max(amount, 0.0)),
        "oldbalanceOrg": old_orig,
        "oldbalanceDest": old_dest,
        "orig_balance_minus_amount": old_orig - amount,
        "amount_to_orig_balance_ratio": amount / (old_orig + 1.0),
        "orig_balance_is_zero": 1.0 if old_orig == 0.0 else 0.0,
        "dest_balance_is_zero": 1.0 if old_dest == 0.0 else 0.0,
    }
