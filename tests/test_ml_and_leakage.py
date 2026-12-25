"""Offline unit tests for feature parity, leakage prevention, and portable model loading."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.features import (
    ALLOWED_TYPES,
    FEATURE_COLUMNS,
    LEAKY_OR_EXCLUDED_COLUMNS,
    build_features_df,
    build_features_row,
)
from src.ml.scoring import HybridRiskEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "models" / "xgb_paysim.ubj"
SCHEMA_PATH = REPO_ROOT / "models" / "feature_schema.json"
SPLIT_SUMMARY_PATH = REPO_ROOT / "models" / "split_summary.json"
SAMPLE_CSV_PATH = REPO_ROOT / "data" / "sample" / "sample_transactions.csv"


def test_no_leaky_columns_in_feature_list() -> None:
    overlap = set(FEATURE_COLUMNS).intersection(set(LEAKY_OR_EXCLUDED_COLUMNS))
    assert overlap == set()


def test_batch_and_single_row_feature_parity() -> None:
    records = [
        {"step": 1, "type": "TRANSFER", "amount": 1000.0, "oldbalanceOrg": 1000.0, "oldbalanceDest": 0.0},
        {"step": 25, "type": "CASH_OUT", "amount": 250.5, "oldbalanceOrg": 5000.0, "oldbalanceDest": 1200.0},
        {"step": 400, "type": "TRANSFER", "amount": 75.0, "oldbalanceOrg": 0.0, "oldbalanceDest": 50.0},
    ]
    df_out = build_features_df(pd.DataFrame(records))
    assert list(df_out.columns) == FEATURE_COLUMNS
    for idx, rec in enumerate(records):
        row_out = build_features_row(rec)
        assert list(row_out.keys()) == FEATURE_COLUMNS
        for col in FEATURE_COLUMNS:
            assert np.isclose(float(df_out.iloc[idx][col]), float(row_out[col]), atol=1e-5)


def test_chronological_split_has_zero_leakage() -> None:
    summary = json.loads(SPLIT_SUMMARY_PATH.read_text())
    assert summary["train_step_range"][1] < summary["test_step_range"][0]
    assert summary["train_test_exact_key_overlap"] == 0
    assert summary["feature_columns"] == FEATURE_COLUMNS


def test_schema_artifact_matches_code() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())
    assert schema["feature_columns"] == FEATURE_COLUMNS
    assert tuple(schema["allowed_types"]) == ALLOWED_TYPES
    for col in LEAKY_OR_EXCLUDED_COLUMNS:
        assert col not in schema["feature_columns"]


def test_hybrid_risk_engine_portable_load_and_feedback() -> None:
    engine = HybridRiskEngine(MODEL_PATH, SCHEMA_PATH)

    fast_path = engine.score_transaction(
        {"step": 400, "type": "PAYMENT", "amount": 500.0, "oldbalanceOrg": 500.0, "oldbalanceDest": 0.0}
    )
    assert fast_path.risk_score == 0.0
    assert fast_path.flagged_for_review is False
    assert fast_path.model_used == "fast_path_zero_fraud_type"

    sample_df = pd.read_csv(SAMPLE_CSV_PATH)
    fraud_rows = sample_df[sample_df["isFraud"] == 1].head(10).to_dict(orient="records")
    assert len(fraud_rows) == 10
    flagged_count = sum(engine.score_transaction(r).flagged_for_review for r in fraud_rows)
    assert flagged_count >= 9

    updates = engine.learn_feedback(fraud_rows[0], is_fraud=1)
    assert updates == 1
