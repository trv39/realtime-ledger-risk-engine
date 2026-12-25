"""Filter PaySim to TRANSFER/CASH_OUT, create leak-free chronological split, and cache to disk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ALLOWED_TYPES = ("TRANSFER", "CASH_OUT")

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


def prepare_chronological_split(
    csv_path: Path,
    cache_dir: Path,
    train_fraction: float = 0.70,
    sample_size: int = 200,
) -> dict:
    usecols = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "nameDest",
        "oldbalanceDest",
        "isFraud",
    ]
    df = pd.read_csv(csv_path, usecols=usecols)
    df = df[df["type"].isin(ALLOWED_TYPES)].copy()
    df = df.sort_values("step", kind="mergesort").reset_index(drop=True)

    dedup_key = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "nameDest", "oldbalanceDest"]
    rows_before_dedup = int(len(df))
    df = df.drop_duplicates(subset=dedup_key, keep="first").reset_index(drop=True)
    rows_after_dedup = int(len(df))

    step_counts = df.groupby("step").size().cumsum()
    target_train_rows = int(len(df) * train_fraction)
    cutoff_step = int(step_counts[step_counts <= target_train_rows].index.max())

    train_raw = df[df["step"] <= cutoff_step].copy()
    test_raw = df[df["step"] > cutoff_step].copy()

    train_keys = pd.util.hash_pandas_object(train_raw[dedup_key], index=False)
    test_keys = pd.util.hash_pandas_object(test_raw[dedup_key], index=False)
    overlap_mask = test_keys.isin(set(train_keys))
    overlap_count = int(overlap_mask.sum())
    if overlap_count > 0:
        test_raw = test_raw[~overlap_mask].copy()

    orig_overlap = len(set(train_raw["nameOrig"]).intersection(set(test_raw["nameOrig"])))
    dest_overlap = len(set(train_raw["nameDest"]).intersection(set(test_raw["nameDest"])))

    train_feats = build_features_df(train_raw)
    train_feats["step"] = train_raw["step"].astype("int32").values
    train_feats["isFraud"] = train_raw["isFraud"].astype("int8").values

    test_feats = build_features_df(test_raw)
    test_feats["step"] = test_raw["step"].astype("int32").values
    test_feats["isFraud"] = test_raw["isFraud"].astype("int8").values

    cache_dir.mkdir(parents=True, exist_ok=True)
    train_path = cache_dir / "train.parquet"
    test_path = cache_dir / "test.parquet"
    train_feats.to_parquet(train_path, index=False)
    test_feats.to_parquet(test_path, index=False)

    fraud_sample = test_raw[test_raw["isFraud"] == 1].head(sample_size // 2)
    legit_sample = test_raw[test_raw["isFraud"] == 0].head(sample_size - len(fraud_sample))
    sample_df = pd.concat([fraud_sample, legit_sample], ignore_index=True)
    sample_df = sample_df.sort_values("step", kind="mergesort").reset_index(drop=True)
    sample_path = cache_dir / "sample_transactions.csv"
    sample_df.to_csv(sample_path, index=False)

    summary = {
        "rows_filtered_transfer_cashout": rows_before_dedup,
        "rows_after_dedup": rows_after_dedup,
        "duplicates_removed": rows_before_dedup - rows_after_dedup,
        "cutoff_step": cutoff_step,
        "train_step_range": [int(train_raw["step"].min()), int(train_raw["step"].max())],
        "test_step_range": [int(test_raw["step"].min()), int(test_raw["step"].max())],
        "train_rows": int(len(train_feats)),
        "train_fraud_count": int(train_feats["isFraud"].sum()),
        "train_fraud_rate": round(float(train_feats["isFraud"].mean()), 6),
        "test_rows": int(len(test_feats)),
        "test_fraud_count": int(test_feats["isFraud"].sum()),
        "test_fraud_rate": round(float(test_feats["isFraud"].mean()), 6),
        "train_test_exact_key_overlap": overlap_count,
        "shared_nameOrig_across_split": int(orig_overlap),
        "shared_nameDest_across_split": int(dest_overlap),
        "feature_columns": FEATURE_COLUMNS,
        "cached_files": {
            "train": str(train_path),
            "test": str(test_path),
            "sample_csv": str(sample_path),
        },
    }
    summary_path = cache_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary
