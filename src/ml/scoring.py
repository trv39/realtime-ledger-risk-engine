"""Portable XGBoost (.ubj) risk scorer paired with a live River online learner."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from river import tree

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
    """Scores transactions with portable XGBoost (.ubj) and updates an online River tree on feedback."""

    def __init__(
        self,
        model_path: Path,
        schema_path: Path,
        threshold_override: float | None = None,
        pos_weight: float = 50.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.schema_path = Path(schema_path)
        self.pos_weight = float(pos_weight)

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
        self.online_updates: int = 0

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
        row_vec = np.array([[feat_dict[col] for col in self.feature_columns]], dtype=np.float32)
        xgb_score = float(self.booster.inplace_predict(row_vec)[0])
        online_probs = self.online_model.predict_proba_one(feat_dict)
        online_score = float(online_probs.get(1, 0.0))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RiskAssessment(
            risk_score=round(xgb_score, 6),
            online_score=round(online_score, 6),
            threshold=self.threshold,
            flagged_for_review=xgb_score >= self.threshold,
            model_used="xgboost_ubj_plus_river_shadow",
            latency_ms=round(latency_ms, 4),
        )

    def learn_feedback(self, record: dict[str, Any], is_fraud: int) -> int:
        tx_type = str(record["type"]).upper()
        if tx_type not in self.allowed_types:
            return self.online_updates
        feat_dict = build_features_row(record)
        label = 1 if int(is_fraud) == 1 else 0
        weight = self.pos_weight if label == 1 else 1.0
        self.online_model.learn_one(feat_dict, label, w=weight)
        self.online_updates += 1
        return self.online_updates
