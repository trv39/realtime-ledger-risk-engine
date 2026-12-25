"""Benchmark delayed-label online learning (0h, 24h, 72h) under stationary and concept-drift streams."""

from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from river import drift, tree
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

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


def find_paysim_csv(input_root: Path = Path("/kaggle/input")) -> Path:
    for dirpath, _, filenames in os.walk(input_root, followlinks=True):
        for fname in filenames:
            if fname.endswith(".csv"):
                return Path(dirpath) / fname
    raise FileNotFoundError(f"No CSV found under {input_root}. Attach ealaxi/paysim1 in Kaggle Input.")


def load_or_build_splits(cache_dir: Path, cutoff_step: int = 322) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path = cache_dir / "train.parquet"
    test_path = cache_dir / "test.parquet"
    if train_path.exists() and test_path.exists():
        print("Loaded cached Parquet splits from", cache_dir)
        return pd.read_parquet(train_path), pd.read_parquet(test_path)

    print("Cache not found; rebuilding chronological split (cutoff_step=322) from /kaggle/input...")
    csv_path = find_paysim_csv()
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
    df = df.drop_duplicates(subset=dedup_key, keep="first").reset_index(drop=True)

    train_raw = df[df["step"] <= cutoff_step].copy()
    test_raw = df[df["step"] > cutoff_step].copy()

    train_feats = build_features_df(train_raw)
    train_feats["step"] = train_raw["step"].astype("int32").values
    train_feats["isFraud"] = train_raw["isFraud"].astype("int8").values

    test_feats = build_features_df(test_raw)
    test_feats["step"] = test_raw["step"].astype("int32").values
    test_feats["isFraud"] = test_raw["isFraud"].astype("int8").values

    cache_dir.mkdir(parents=True, exist_ok=True)
    train_feats.to_parquet(train_path, index=False)
    test_feats.to_parquet(test_path, index=False)
    return train_feats, test_feats


def load_or_train_xgb_booster(train_df: pd.DataFrame, export_dir: Path) -> xgb.Booster:
    model_path = export_dir / "xgb_paysim.ubj"
    if model_path.exists():
        booster = xgb.Booster()
        booster.load_model(str(model_path))
        print("Loaded existing XGBoost booster from", model_path)
        return booster

    print("xgb_paysim.ubj not found in export_dir; retraining identical XGBoost baseline...")
    x_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = train_df["isFraud"].to_numpy(dtype=np.int8)
    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=neg_count / max(pos_count, 1),
        tree_method="hist",
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    booster = model.get_booster()
    export_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_path))
    return booster


def evaluate_predictions(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> dict:
    if len(np.unique(y_true)) < 2:
        return {
            "roc_auc": None,
            "pr_auc": None,
            "recall_at_1pct_fpr": None,
            "actual_fpr_at_cutoff": None,
            "threshold_at_1pct_fpr": None,
        }
    roc_auc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    valid = np.where(fpr <= target_fpr)[0]
    idx = int(valid[-1]) if len(valid) > 0 else 0
    thr = float(thresholds[idx])
    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "recall_at_1pct_fpr": round(float(tpr[idx]), 6),
        "actual_fpr_at_cutoff": round(float(fpr[idx]), 6),
        "threshold_at_1pct_fpr": None if not np.isfinite(thr) else round(thr, 6),
    }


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


def iter_stream_records(df: pd.DataFrame):
    cols = [df[c].to_numpy(dtype=np.float64).tolist() for c in FEATURE_COLUMNS]
    y_vals = df["isFraud"].to_numpy(dtype=np.int8).tolist()
    steps = df["step"].to_numpy(dtype=np.int32).tolist()
    for row_vals, y, s in zip(zip(*cols), y_vals, steps):
        yield dict(zip(FEATURE_COLUMNS, row_vals)), int(y), int(s)


def run_delayed_stream(
    model,
    warmup_df: pd.DataFrame,
    stream_df: pd.DataFrame,
    delay_hours: int,
    pos_weight: float = 50.0,
) -> tuple[np.ndarray, dict]:
    """Run online predict-then-delayed-learn where ground-truth labels arrive after delay_hours steps."""
    for x, y, _ in iter_stream_records(warmup_df):
        model.learn_one(x, y, w=pos_weight if y == 1 else 1.0)

    n = len(stream_df)
    scores = np.zeros(n, dtype=np.float64)
    adwin_monitor = drift.ADWIN()
    drift_indices: list[int] = []
    pending: deque[tuple[int, dict[str, float], int, float]] = deque()
    labels_learned = 0

    t0 = time.perf_counter()
    for i, (x, y, cur_step) in enumerate(iter_stream_records(stream_df)):
        if delay_hours > 0:
            while pending and pending[0][0] <= cur_step:
                _, px, py, pscore = pending.popleft()
                adwin_monitor.update(abs(py - pscore))
                if adwin_monitor.drift_detected:
                    drift_indices.append(i)
                model.learn_one(px, py, w=pos_weight if py == 1 else 1.0)
                labels_learned += 1

        probs = model.predict_proba_one(x)
        score = float(probs.get(1, 0.0))
        scores[i] = score

        if delay_hours == 0:
            adwin_monitor.update(abs(y - score))
            if adwin_monitor.drift_detected:
                drift_indices.append(i)
            model.learn_one(x, y, w=pos_weight if y == 1 else 1.0)
            labels_learned += 1
        else:
            pending.append((cur_step + delay_hours, x, y, score))

    elapsed = time.perf_counter() - t0
    meta = {
        "delay_hours": delay_hours,
        "stream_rows": n,
        "labels_learned": labels_learned,
        "labels_still_pending_at_end": len(pending),
        "elapsed_sec": round(elapsed, 4),
        "throughput_events_per_sec": round(n / max(elapsed, 1e-6), 2),
        "drift_indices": drift_indices,
    }
    return scores, meta


def compute_rolling_window_curve(
    y_true: np.ndarray,
    steps: np.ndarray,
    scores_by_model: dict[str, np.ndarray],
    window_size: int = 10000,
) -> list[dict]:
    """Compute per-window ROC-AUC, PR-AUC, and Recall@1%FPR for reproducible charts."""
    curve = []
    n = len(y_true)
    for start in range(0, n, window_size):
        end = min(start + window_size, n)
        y_w = y_true[start:end]
        point: dict = {
            "start_idx": start,
            "end_idx": end,
            "step_min": int(steps[start]),
            "step_max": int(steps[end - 1]),
            "fraud_count": int(y_w.sum()),
        }
        for name, sc in scores_by_model.items():
            m = evaluate_predictions(y_w, sc[start:end])
            point[name] = {
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "recall_at_1pct_fpr": m["recall_at_1pct_fpr"],
            }
        curve.append(point)
    return curve


def run_delayed_label_benchmark(
    cache_dir: Path,
    export_dir: Path,
    delays_hours: tuple[int, ...] = (0, 24, 72),
    warmup_rows: int = 100000,
    pos_weight: float = 50.0,
) -> dict:
    train_df, test_df = load_or_build_splits(cache_dir)
    warmup_df = train_df.tail(warmup_rows).reset_index(drop=True)
    booster = load_or_train_xgb_booster(train_df, export_dir)

    print("1/2 Running full stationary test stream (831,925 events) with HoeffdingTree at delays:", delays_hours)
    y_test_full = test_df["isFraud"].to_numpy(dtype=np.int8)
    stationary_results: dict[str, dict] = {}
    for d in delays_hours:
        ht = tree.HoeffdingTreeClassifier(
            grace_period=500,
            max_depth=6,
            max_share_to_split=0.9999,
            leaf_prediction="nba",
        )
        scores, meta = run_delayed_stream(ht, warmup_df, test_df, delay_hours=d, pos_weight=pos_weight)
        metrics = evaluate_predictions(y_test_full, scores)
        metrics.update({
            "delay_hours": d,
            "labels_learned": meta["labels_learned"],
            "labels_still_pending_at_end": meta["labels_still_pending_at_end"],
            "elapsed_sec": meta["elapsed_sec"],
            "throughput_events_per_sec": meta["throughput_events_per_sec"],
            "adwin_error_drifts_detected": len(meta["drift_indices"]),
        })
        stationary_results[f"delay_{d}h"] = metrics

    print("2/2 Running multi-day concept-drift stress test (tail 160,000 test events) at delays:", delays_hours)
    pre_rows = 40000
    post_early_rows = 40000
    post_late_rows = 80000
    total_slice = min(len(test_df), pre_rows + post_early_rows + post_late_rows)
    slice_df = test_df.tail(total_slice).reset_index(drop=True)

    pre_df = slice_df.iloc[:pre_rows].copy()
    post_df = apply_partial_drain_drift(slice_df.iloc[pre_rows:].copy(), seed=42)
    combined_df = pd.concat([pre_df, post_df], ignore_index=True)

    y_drift = combined_df["isFraud"].to_numpy(dtype=np.int8)
    steps_drift = combined_df["step"].to_numpy(dtype=np.int32)
    x_drift = combined_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    xgb_scores = booster.inplace_predict(x_drift)

    segments = {
        "phase1_pre_drift": (0, pre_rows),
        "phase2_post_drift_early": (pre_rows, pre_rows + post_early_rows),
        "phase2_post_drift_late": (pre_rows + post_early_rows, len(combined_df)),
    }

    scores_for_curve: dict[str, np.ndarray] = {"frozen_xgboost": xgb_scores}
    drift_by_delay: dict[str, dict] = {
        "frozen_xgboost": {
            "segments": {
                seg: evaluate_predictions(y_drift[s:e], xgb_scores[s:e])
                for seg, (s, e) in segments.items()
            }
        }
    }

    for d in delays_hours:
        hat = tree.HoeffdingAdaptiveTreeClassifier(
            grace_period=500,
            max_depth=6,
            max_share_to_split=0.9999,
            leaf_prediction="nba",
            seed=42,
        )
        hat_scores, meta = run_delayed_stream(hat, warmup_df, combined_df, delay_hours=d, pos_weight=pos_weight)
        scores_for_curve[f"hat_delay_{d}h"] = hat_scores
        post_alerts = [idx for idx in meta["drift_indices"] if idx >= pre_rows]
        first_post_alert = post_alerts[0] if post_alerts else None
        drift_by_delay[f"hat_delay_{d}h"] = {
            "delay_hours": d,
            "labels_learned": meta["labels_learned"],
            "labels_still_pending_at_end": meta["labels_still_pending_at_end"],
            "elapsed_sec": meta["elapsed_sec"],
            "adwin_drifts_before_40k": sum(1 for idx in meta["drift_indices"] if idx < pre_rows),
            "adwin_drifts_after_40k": len(post_alerts),
            "first_post_drift_alert_idx": first_post_alert,
            "events_until_first_post_drift_alert": (first_post_alert - pre_rows) if first_post_alert is not None else None,
            "hours_until_first_post_drift_alert": (
                int(steps_drift[first_post_alert] - steps_drift[pre_rows])
                if first_post_alert is not None
                else None
            ),
            "segments": {
                seg: evaluate_predictions(y_drift[s:e], hat_scores[s:e])
                for seg, (s, e) in segments.items()
            },
        }

    rolling_curve = compute_rolling_window_curve(y_drift, steps_drift, scores_for_curve, window_size=10000)

    report = {
        "delays_hours": list(delays_hours),
        "pos_weight": pos_weight,
        "warmup_rows": warmup_rows,
        "step_unit_note": "In PaySim, 1 step equals 1 hour. A 24h delay releases labels once current_step >= event_step + 24.",
        "stationary_hoeffding_tree_by_delay": stationary_results,
        "concept_drift_by_delay": {
            "slice_source": f"last {len(combined_df)} chronological rows of test.parquet",
            "drift_index": pre_rows,
            "drift_step": int(steps_drift[pre_rows]),
            "total_events": len(combined_df),
            "step_range": [int(steps_drift[0]), int(steps_drift[-1])],
            "total_hours_spanned": int(steps_drift[-1] - steps_drift[0]),
            "segment_counts": {
                seg: {
                    "rows": int(e - s),
                    "fraud_count": int(y_drift[s:e].sum()),
                    "step_range": [int(steps_drift[s]), int(steps_drift[e - 1])],
                }
                for seg, (s, e) in segments.items()
            },
            "models": drift_by_delay,
            "rolling_10k_windows": rolling_curve,
        },
    }

    export_dir.mkdir(parents=True, exist_ok=True)
    out_path = export_dir / "delayed_label_metrics.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "saved_to": str(out_path),
        "stationary_hoeffding_tree_by_delay": stationary_results,
        "drift_window_meta": {
            "step_range": report["concept_drift_by_delay"]["step_range"],
            "total_hours_spanned": report["concept_drift_by_delay"]["total_hours_spanned"],
            "segment_counts": report["concept_drift_by_delay"]["segment_counts"],
        },
        "concept_drift_summary": {
            k: {
                "first_post_drift_alert_idx": v.get("first_post_drift_alert_idx"),
                "hours_until_first_post_drift_alert": v.get("hours_until_first_post_drift_alert"),
                "phase1_pre_drift": v["segments"]["phase1_pre_drift"],
                "phase2_post_drift_early": v["segments"]["phase2_post_drift_early"],
                "phase2_post_drift_late": v["segments"]["phase2_post_drift_late"],
            }
            for k, v in drift_by_delay.items()
        },
    }, indent=2))
    return report
