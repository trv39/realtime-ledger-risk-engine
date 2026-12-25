"""Train and benchmark offline batch models (LogisticRegression and XGBoost) and export portable artifacts."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def benchmark_single_row_latency_ms(predict_one_fn, x_sample: np.ndarray, n_runs: int = 200) -> dict:
    latencies_ms = []
    n_rows = len(x_sample)
    for i in range(n_runs):
        row = x_sample[i % n_rows : (i % n_rows) + 1]
        t0 = time.perf_counter()
        predict_one_fn(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def run_batch_benchmark(cache_dir: Path, export_dir: Path) -> dict:
    train_df = pd.read_parquet(cache_dir / "train.parquet")
    test_df = pd.read_parquet(cache_dir / "test.parquet")

    x_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = train_df["isFraud"].to_numpy(dtype=np.int8)
    x_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_test = test_df["isFraud"].to_numpy(dtype=np.int8)

    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)
    scale_pos_weight = neg_count / max(pos_count, 1)

    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=200, random_state=42)),
    ])
    t0 = time.perf_counter()
    lr_pipeline.fit(x_train, y_train)
    lr_train_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    lr_scores = lr_pipeline.predict_proba(x_test)[:, 1]
    lr_batch_ms = (time.perf_counter() - t0) * 1000.0
    lr_metrics = evaluate_predictions(y_test, lr_scores)
    lr_metrics["train_time_sec"] = round(lr_train_sec, 4)
    lr_metrics["batch_infer_ms_per_1k"] = round(lr_batch_ms / (len(x_test) / 1000.0), 4)
    lr_metrics["single_row_latency_ms"] = benchmark_single_row_latency_ms(
        lambda r: lr_pipeline.predict_proba(r)[0, 1], x_test
    )

    val_cutoff_idx = int(len(train_df) * 0.85)
    val_cutoff_step = int(train_df["step"].iloc[val_cutoff_idx])
    fit_mask = train_df["step"].to_numpy() <= val_cutoff_step
    val_mask = ~fit_mask

    val_pos = int(y_train[fit_mask].sum())
    val_neg = int(fit_mask.sum() - val_pos)
    xgb_cal = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=val_neg / max(val_pos, 1),
        tree_method="hist",
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    xgb_cal.fit(x_train[fit_mask], y_train[fit_mask])
    val_scores = xgb_cal.predict_proba(x_train[val_mask])[:, 1]
    val_metrics = evaluate_predictions(y_train[val_mask], val_scores)
    recommended_threshold = val_metrics["threshold_at_1pct_fpr"]

    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    xgb_model.fit(x_train, y_train)
    xgb_train_sec = time.perf_counter() - t0

    booster = xgb_model.get_booster()
    t0 = time.perf_counter()
    xgb_scores = booster.inplace_predict(x_test)
    xgb_batch_ms = (time.perf_counter() - t0) * 1000.0
    xgb_metrics = evaluate_predictions(y_test, xgb_scores)
    xgb_metrics["train_time_sec"] = round(xgb_train_sec, 4)
    xgb_metrics["batch_infer_ms_per_1k"] = round(xgb_batch_ms / (len(x_test) / 1000.0), 4)
    xgb_metrics["single_row_latency_ms"] = benchmark_single_row_latency_ms(
        lambda r: float(booster.inplace_predict(r)[0]), x_test
    )

    preds_at_val_thr = (xgb_scores >= recommended_threshold).astype(np.int8)
    tp = int(((preds_at_val_thr == 1) & (y_test == 1)).sum())
    fp = int(((preds_at_val_thr == 1) & (y_test == 0)).sum())
    fn = int(((preds_at_val_thr == 0) & (y_test == 1)).sum())
    tn = int(((preds_at_val_thr == 0) & (y_test == 0)).sum())
    xgb_metrics["operating_point_from_val_1pct_fpr"] = {
        "threshold": recommended_threshold,
        "test_recall": round(tp / max(tp + fn, 1), 6),
        "test_fpr": round(fp / max(fp + tn, 1), 6),
        "test_precision": round(tp / max(tp + fp, 1), 6),
    }

    export_dir.mkdir(parents=True, exist_ok=True)
    model_path = export_dir / "xgb_paysim.ubj"
    booster.save_model(str(model_path))

    reloaded = xgb.Booster()
    reloaded.load_model(str(model_path))
    reloaded_scores = reloaded.inplace_predict(x_test[:50])
    max_abs_diff = float(np.max(np.abs(xgb_scores[:50] - reloaded_scores)))

    schema_doc = {
        "model_file": "xgb_paysim.ubj",
        "model_format": "xgboost_ubj",
        "xgboost_version": xgb.__version__,
        "feature_columns": FEATURE_COLUMNS,
        "allowed_types": ["TRANSFER", "CASH_OUT"],
        "excluded_leaky_columns": ["newbalanceOrig", "newbalanceDest", "isFlaggedFraud", "nameOrig", "nameDest"],
        "recommended_threshold": recommended_threshold,
        "threshold_calibration_note": f"Calibrated for <=1% FPR on chronological train validation tail (steps > {val_cutoff_step} and <= 322).",
        "ubj_reload_max_abs_diff": max_abs_diff,
    }
    (export_dir / "feature_schema.json").write_text(json.dumps(schema_doc, indent=2))

    report = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "logistic_regression": lr_metrics,
        "xgboost_hist": xgb_metrics,
        "export_verification": {
            "model_path": str(model_path),
            "model_size_kb": round(model_path.stat().st_size / 1024.0, 2),
            "ubj_reload_max_abs_diff": max_abs_diff,
        },
    }
    (export_dir / "batch_metrics.json").write_text(json.dumps(report, indent=2))

    for fname in ("sample_transactions.csv", "split_summary.json"):
        src = cache_dir / fname
        if src.exists():
            shutil.copy2(src, export_dir / fname)

    print(json.dumps(report, indent=2))
    return report
