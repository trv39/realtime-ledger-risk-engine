"""Benchmark online streaming River models and run a concept-drift stress test against frozen XGBoost."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from river import drift, metrics as river_metrics, tree
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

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


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> dict:
    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    valid = np.where(fpr <= target_fpr)[0]
    idx = int(valid[-1]) if len(valid) > 0 else 0
    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "recall_at_1pct_fpr": round(float(tpr[idx]), 6),
        "actual_fpr_at_cutoff": round(float(fpr[idx]), 6),
        "threshold_at_1pct_fpr": round(float(thresholds[idx]), 6),
    }


def row_dicts_from_df(df: pd.DataFrame):
    cols = [df[c].to_numpy(dtype=np.float64).tolist() for c in FEATURE_COLUMNS]
    y_vals = df["isFraud"].to_numpy(dtype=np.int8).tolist()
    for row_vals, y in zip(zip(*cols), y_vals):
        yield dict(zip(FEATURE_COLUMNS, row_vals)), int(y)


def run_prequential_model(
    model,
    warmup_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pos_weight: float = 50.0,
    latency_sample_size: int = 500,
) -> dict:
    t0 = time.perf_counter()
    for x, y in row_dicts_from_df(warmup_df):
        model.learn_one(x, y, w=pos_weight if y == 1 else 1.0)
    warmup_sec = time.perf_counter() - t0

    n_test = len(test_df)
    y_true = test_df["isFraud"].to_numpy(dtype=np.int8)
    y_scores = np.zeros(n_test, dtype=np.float64)
    stream_roc = river_metrics.ROCAUC()
    adwin_monitor = drift.ADWIN()
    drift_points = []

    pred_lat_ms = []
    learn_lat_ms = []

    t_stream_start = time.perf_counter()
    for i, (x, y) in enumerate(row_dicts_from_df(test_df)):
        if i < latency_sample_size:
            tp0 = time.perf_counter()
            probs = model.predict_proba_one(x)
            pred_lat_ms.append((time.perf_counter() - tp0) * 1000.0)
        else:
            probs = model.predict_proba_one(x)

        score = float(probs.get(1, 0.0))
        y_scores[i] = score
        stream_roc.update(y, score)

        adwin_monitor.update(abs(y - score))
        if adwin_monitor.drift_detected:
            drift_points.append(i)

        w = pos_weight if y == 1 else 1.0
        if i < latency_sample_size:
            tl0 = time.perf_counter()
            model.learn_one(x, y, w=w)
            learn_lat_ms.append((time.perf_counter() - tl0) * 1000.0)
        else:
            model.learn_one(x, y, w=w)

    stream_total_sec = time.perf_counter() - t_stream_start
    metrics = evaluate_predictions(y_true, y_scores)
    metrics["river_streaming_roc_auc"] = round(float(stream_roc.get()), 6)
    metrics["warmup_rows"] = int(len(warmup_df))
    metrics["warmup_time_sec"] = round(warmup_sec, 4)
    metrics["stream_rows"] = int(n_test)
    metrics["stream_total_time_sec"] = round(stream_total_sec, 4)
    metrics["throughput_events_per_sec"] = round(n_test / max(stream_total_sec, 1e-6), 2)
    metrics["adwin_error_drifts_detected"] = len(drift_points)
    metrics["first_5_drift_indices"] = drift_points[:5]
    metrics["single_row_predict_ms"] = {
        "mean_ms": round(float(np.mean(pred_lat_ms)), 4),
        "p50_ms": round(float(np.percentile(pred_lat_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(pred_lat_ms, 95)), 4),
    }
    metrics["single_row_learn_ms"] = {
        "mean_ms": round(float(np.mean(learn_lat_ms)), 4),
        "p50_ms": round(float(np.percentile(learn_lat_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(learn_lat_ms, 95)), 4),
    }
    return metrics


def apply_partial_drain_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Simulate attacker adaptation: fraud drains 35% to 75% of balance instead of 100%."""
    drifted = df.copy()
    rng = np.random.default_rng(seed)
    fraud_mask = (drifted["isFraud"] == 1) & (drifted["oldbalanceOrg"] > 0.0)
    n_fraud = int(fraud_mask.sum())
    if n_fraud > 0:
        ratios = rng.uniform(0.35, 0.75, size=n_fraud)
        old_orig = drifted.loc[fraud_mask, "oldbalanceOrg"].to_numpy(dtype=np.float64)
        new_amt = old_orig * ratios
        drifted.loc[fraud_mask, "amount"] = new_amt.astype(np.float32)
        drifted.loc[fraud_mask, "log_amount"] = np.log1p(new_amt).astype(np.float32)
        drifted.loc[fraud_mask, "orig_balance_minus_amount"] = (old_orig - new_amt).astype(np.float32)
        drifted.loc[fraud_mask, "amount_to_orig_balance_ratio"] = (new_amt / (old_orig + 1.0)).astype(np.float32)
    return drifted


def run_drift_stress_test(
    warmup_df: pd.DataFrame,
    test_df: pd.DataFrame,
    xgb_model_path: Path,
    pos_weight: float = 50.0,
) -> dict:
    pre_rows = 40000
    post_early_rows = 20000
    post_late_rows = 60000
    total_slice = min(len(test_df), pre_rows + post_early_rows + post_late_rows)
    slice_df = test_df.iloc[:total_slice].reset_index(drop=True)

    pre_df = slice_df.iloc[:pre_rows].copy()
    post_df = apply_partial_drain_drift(slice_df.iloc[pre_rows:].copy(), seed=42)
    combined_df = pd.concat([pre_df, post_df], ignore_index=True)

    booster = xgb.Booster()
    booster.load_model(str(xgb_model_path))
    x_all = combined_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_all = combined_df["isFraud"].to_numpy(dtype=np.int8)
    xgb_scores = booster.inplace_predict(x_all)

    hat_model = tree.HoeffdingAdaptiveTreeClassifier(
        grace_period=500,
        max_depth=6,
        max_share_to_split=0.9999,
        leaf_prediction="nba",
        seed=42,
    )
    for x, y in row_dicts_from_df(warmup_df):
        hat_model.learn_one(x, y, w=pos_weight if y == 1 else 1.0)

    hat_scores = np.zeros(len(combined_df), dtype=np.float64)
    adwin_monitor = drift.ADWIN()
    drift_indices = []

    for i, (x, y) in enumerate(row_dicts_from_df(combined_df)):
        probs = hat_model.predict_proba_one(x)
        score = float(probs.get(1, 0.0))
        hat_scores[i] = score
        adwin_monitor.update(abs(y - score))
        if adwin_monitor.drift_detected:
            drift_indices.append(i)
        hat_model.learn_one(x, y, w=pos_weight if y == 1 else 1.0)

    segments = {
        "phase1_pre_drift": (0, pre_rows),
        "phase2_post_drift_early": (pre_rows, pre_rows + post_early_rows),
        "phase2_post_drift_late": (pre_rows + post_early_rows, len(combined_df)),
    }

    results = {
        "drift_scenario": "Abrupt attacker tactic shift at index 40000: fraud drains 35%-75% of oldbalanceOrg instead of 100%.",
        "total_events": int(len(combined_df)),
        "adwin_drifts_before_40k": sum(1 for d in drift_indices if d < pre_rows),
        "adwin_drifts_after_40k": sum(1 for d in drift_indices if d >= pre_rows),
        "first_5_post_drift_alerts": [d for d in drift_indices if d >= pre_rows][:5],
        "segments": {},
    }
    for name, (start, end) in segments.items():
        y_seg = y_all[start:end]
        results["segments"][name] = {
            "rows": int(end - start),
            "fraud_count": int(y_seg.sum()),
            "frozen_xgboost": evaluate_predictions(y_seg, xgb_scores[start:end]),
            "online_hoeffding_adaptive_tree": evaluate_predictions(y_seg, hat_scores[start:end]),
        }
    return results


def run_streaming_benchmark(cache_dir: Path, export_dir: Path, warmup_rows: int = 100000) -> dict:
    train_df = pd.read_parquet(cache_dir / "train.parquet")
    test_df = pd.read_parquet(cache_dir / "test.parquet")
    warmup_df = train_df.tail(warmup_rows).reset_index(drop=True)

    ht_model = tree.HoeffdingTreeClassifier(
        grace_period=500,
        max_depth=6,
        max_share_to_split=0.9999,
        leaf_prediction="nba",
    )
    print("Running HoeffdingTreeClassifier on full chronological test stream...")
    ht_metrics = run_prequential_model(ht_model, warmup_df, test_df, pos_weight=50.0)

    hat_model = tree.HoeffdingAdaptiveTreeClassifier(
        grace_period=500,
        max_depth=6,
        max_share_to_split=0.9999,
        leaf_prediction="nba",
        seed=42,
    )
    print("Running HoeffdingAdaptiveTreeClassifier (ADWIN) on full chronological test stream...")
    hat_metrics = run_prequential_model(hat_model, warmup_df, test_df, pos_weight=50.0)

    streaming_report = {
        "pos_weight": 50.0,
        "warmup_source": f"last {warmup_rows} chronological rows of train.parquet (steps <= 322)",
        "test_stream_source": "all 831925 chronological rows of test.parquet (steps 323 to 743)",
        "hoeffding_tree": ht_metrics,
        "hoeffding_adaptive_tree": hat_metrics,
    }
    export_dir.mkdir(parents=True, exist_ok=True)
    (export_dir / "streaming_metrics.json").write_text(json.dumps(streaming_report, indent=2))

    print("Running concept-drift stress test (Frozen XGBoost vs Online Adaptive Hoeffding Tree)...")
    drift_report = run_drift_stress_test(
        warmup_df=warmup_df,
        test_df=test_df,
        xgb_model_path=export_dir / "xgb_paysim.ubj",
        pos_weight=50.0,
    )
    (export_dir / "drift_stress_test.json").write_text(json.dumps(drift_report, indent=2))

    combined = {"streaming_benchmark": streaming_report, "drift_stress_test": drift_report}
    print(json.dumps(combined, indent=2))
    return combined
