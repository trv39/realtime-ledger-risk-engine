"""Portable XGBoost (.ubj) risk scorer paired with a live River online learner and ADWIN drift fallback."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from river import drift, tree

from src.ml.features import ALLOWED_TYPES, FEATURE_COLUMNS, build_features_row


@dataclass(frozen=True)
class RiskAssessment:
    risk_score: float
    online_score: float
    threshold: float
    flagged_for_review: bool
    model_used: str
    latency_ms: float


class HybridRiskEngine:
    """Scores transactions with portable XGBoost (.ubj), monitors live error via ADWIN, and auto-blends River on drift."""

    def __init__(
        self,
        model_path: Path,
        schema_path: Path,
        threshold_override: float | None = None,
        pos_weight: float = 50.0,
        adwin_delta: float = 0.002,
        min_updates_for_fallback: int = 20,
        online_blend_weight: float = 0.70,
        fallback_threshold: float = 0.30,
    ) -> None:
        self.model_path = Path(model_path)
        self.schema_path = Path(schema_path)
        self.pos_weight = float(pos_weight)
        self.adwin_delta = float(adwin_delta)
        self.min_updates_for_fallback = int(min_updates_for_fallback)
        self.online_blend_weight = float(online_blend_weight)
        self.fallback_threshold = float(fallback_threshold)

        schema = json.loads(self.schema_path.read_text())
        self.feature_columns: list[str] = list(schema["feature_columns"])
        if self.feature_columns != FEATURE_COLUMNS:
            raise ValueError("Feature schema mismatch between artifact and src.ml.features.")

        self.allowed_types: tuple[str, ...] = tuple(schema.get("allowed_types", ALLOWED_TYPES))
        self.threshold: float = (
            float(threshold_override)
            if threshold_override is not None
            else float(schema["recommended_threshold"])
        )

        self.booster = xgb.Booster()
        self.booster.load_model(str(self.model_path))

        self.online_model = tree.HoeffdingTreeClassifier(
            grace_period=200,
            max_depth=6,
            max_share_to_split=0.9999,
            leaf_prediction="nba",
        )
        self.adwin = drift.ADWIN(delta=self.adwin_delta)
        self.online_updates: int = 0
        self.drift_active: bool = False
        self.drift_events_detected: int = 0
        self.last_drift_update_idx: int | None = None
        self._recent_xgb_errors: deque[float] = deque(maxlen=50)

    @property
    def active_mode(self) -> str:
        if self.drift_active and self.online_updates >= self.min_updates_for_fallback:
            return "hybrid_adwin_drift_fallback"
        return "xgboost_primary"

    def _predict_xgb(self, feat_dict: dict[str, float]) -> float:
        row_vec = np.array([[feat_dict[col] for col in self.feature_columns]], dtype=np.float32)
        return float(self.booster.inplace_predict(row_vec)[0])

    def score_transaction(self, record: dict[str, Any]) -> RiskAssessment:
        t0 = time.perf_counter()
        tx_type = str(record["type"]).upper()
        if tx_type not in self.allowed_types:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return RiskAssessment(
                risk_score=0.0,
                online_score=0.0,
                threshold=self.threshold,
                flagged_for_review=False,
                model_used="fast_path_zero_fraud_type",
                latency_ms=round(latency_ms, 4),
            )

        feat_dict = build_features_row(record)
        xgb_score = self._predict_xgb(feat_dict)
        online_probs = self.online_model.predict_proba_one(feat_dict)
        online_score = float(online_probs.get(1, 0.0))

        if self.active_mode == "hybrid_adwin_drift_fallback":
            effective_score = (
                (1.0 - self.online_blend_weight) * xgb_score
                + self.online_blend_weight * online_score
            )
            active_threshold = self.fallback_threshold
            model_used = "hybrid_adwin_drift_fallback"
        else:
            effective_score = xgb_score
            active_threshold = self.threshold
            model_used = "xgboost_ubj_plus_river_shadow"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RiskAssessment(
            risk_score=round(effective_score, 6),
            online_score=round(online_score, 6),
            threshold=active_threshold,
            flagged_for_review=effective_score >= active_threshold,
            model_used=model_used,
            latency_ms=round(latency_ms, 4),
        )

    def learn_feedback(self, record: dict[str, Any], is_fraud: int) -> int:
        tx_type = str(record["type"]).upper()
        if tx_type not in self.allowed_types:
            return self.online_updates

        feat_dict = build_features_row(record)
        label = 1 if int(is_fraud) == 1 else 0
        xgb_score = self._predict_xgb(feat_dict)
        xgb_err = abs(label - xgb_score)

        self._recent_xgb_errors.append(xgb_err)
        self.adwin.update(xgb_err)

        weight = self.pos_weight if label == 1 else 1.0
        self.online_model.learn_one(feat_dict, label, w=weight)
        self.online_updates += 1

        if self.adwin.drift_detected:
            self.drift_events_detected += 1
            self.last_drift_update_idx = self.online_updates
            self.drift_active = True

        return self.online_updates

    def get_status(self) -> dict[str, Any]:
        recent_mae = (
            round(sum(self._recent_xgb_errors) / len(self._recent_xgb_errors), 6)
            if self._recent_xgb_errors
            else None
        )
        return {
            "active_mode": self.active_mode,
            "drift_active": self.drift_active,
            "drift_events_detected": self.drift_events_detected,
            "last_drift_update_idx": self.last_drift_update_idx,
            "online_updates": self.online_updates,
            "min_updates_for_fallback": self.min_updates_for_fallback,
            "online_blend_weight": self.online_blend_weight,
            "primary_threshold": self.threshold,
            "fallback_threshold": self.fallback_threshold,
            "recent_xgb_mae": recent_mae,
        }

    def reset_drift_mode(self) -> dict[str, Any]:
        """Reset ADWIN drift flag after offline model recalibration/redeployment."""
        self.drift_active = False
        self.adwin = drift.ADWIN(delta=self.adwin_delta)
        self._recent_xgb_errors.clear()
        return self.get_status()
