"""Offline unit and integration tests for v2 ADWIN drift auto-fallback and new ledger/risk API endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.ml.scoring import HybridRiskEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "models" / "xgb_paysim.ubj"
SCHEMA_PATH = REPO_ROOT / "models" / "feature_schema.json"


def test_adwin_triggers_hybrid_drift_fallback_and_resets() -> None:
    engine = HybridRiskEngine(
        model_path=MODEL_PATH,
        schema_path=SCHEMA_PATH,
        adwin_delta=0.05,
        min_updates_for_fallback=10,
        online_blend_weight=0.70,
        fallback_threshold=0.30,
    )
    assert engine.active_mode == "xgboost_primary"
    assert engine.drift_active is False

    low_err_record = {
        "step": 400,
        "type": "TRANSFER",
        "amount": 50.0,
        "oldbalanceOrg": 5000.0,
        "oldbalanceDest": 1000.0,
    }
    for i in range(40):
        rec = dict(low_err_record, step=400 + i)
        engine.learn_feedback(rec, is_fraud=0)

    partial_drain_fraud = {
        "step": 500,
        "type": "TRANSFER",
        "amount": 2500.0,
        "oldbalanceOrg": 5000.0,
        "oldbalanceDest": 0.0,
    }
    for i in range(60):
        rec = dict(partial_drain_fraud, step=500 + i)
        engine.learn_feedback(rec, is_fraud=1)

    status = engine.get_status()
    assert status["drift_active"] is True
    assert status["drift_events_detected"] >= 1
    assert status["active_mode"] == "hybrid_adwin_drift_fallback"
    assert status["online_updates"] == 100
    assert status["recent_xgb_mae"] is not None

    assessment = engine.score_transaction(partial_drain_fraud)
    assert assessment.model_used == "hybrid_adwin_drift_fallback"
    assert assessment.threshold == 0.30

    reset_status = engine.reset_drift_mode()
    assert reset_status["drift_active"] is False
    assert reset_status["active_mode"] == "xgboost_primary"


def test_v2_api_statements_history_and_risk_endpoints(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "v2_api.db",
        model_path=MODEL_PATH,
        schema_path=SCHEMA_PATH,
    )
    client = TestClient(app)

    alice = client.post("/users", json={"username": "alice", "role": "customer"}).json()
    bob = client.post("/users", json={"username": "bob", "role": "customer"}).json()
    emp = client.post("/users", json={"username": "analyst", "role": "employee"}).json()

    ha = {"X-API-Key": alice["api_key"]}
    hb = {"X-API-Key": bob["api_key"]}
    he = {"X-API-Key": emp["api_key"]}

    acc_a = client.post("/accounts", headers=ha, json={"initial_balance": 5000.0}).json()
    acc_b = client.post("/accounts", headers=hb, json={"initial_balance": 100.0}).json()

    assert client.get("/risk/status", headers=ha).status_code == 403
    assert client.post("/risk/reset-drift", headers=ha).status_code == 403

    r_status = client.get("/risk/status", headers=he)
    assert r_status.status_code == 200
    assert r_status.json()["active_mode"] == "xgboost_primary"
    assert r_status.json()["drift_active"] is False

    client.post(
        "/transactions",
        headers=ha,
        json={"sender_account_id": acc_a["account_id"], "tx_type": "CASH_IN", "amount": 200.0, "step": 400},
    )
    client.post(
        "/transactions",
        headers=ha,
        json={
            "sender_account_id": acc_a["account_id"],
            "recipient_account_id": acc_b["account_id"],
            "tx_type": "TRANSFER",
            "amount": 50.0,
            "step": 401,
        },
    )
    tx_drain = client.post(
        "/transactions",
        headers=ha,
        json={
            "sender_account_id": acc_a["account_id"],
            "recipient_account_id": acc_b["account_id"],
            "tx_type": "TRANSFER",
            "amount": 5150.0,
            "step": 402,
        },
    ).json()
    assert tx_drain["status"] == "PENDING_REVIEW"

    res = client.post(
        f"/review-queue/{tx_drain['review_id']}/resolve",
        headers=he,
        json={"decision": "REJECT", "note": "drain rejected"},
    )
    assert res.status_code == 200
    assert "active_risk_mode" in res.json()

    assert client.get(f"/accounts/{acc_b['account_id']}/statement", headers=ha).status_code == 403
    assert client.get(f"/transactions?account_id={acc_b['account_id']}", headers=ha).status_code == 403

    stmt_a = client.get(f"/accounts/{acc_a['account_id']}/statement", headers=ha)
    assert stmt_a.status_code == 200
    summary_a = stmt_a.json()["summary"]
    assert summary_a["total_transactions"] == 3
    assert summary_a["settled_count"] == 2
    assert summary_a["rejected_count"] == 1
    assert summary_a["settled_inflow_cents"] == 20000
    assert summary_a["settled_outflow_cents"] == 5000

    bob_txs = client.get("/transactions", headers=hb).json()
    assert len(bob_txs) == 2

    all_txs = client.get("/transactions", headers=he).json()
    assert len(all_txs) == 3
    rej_txs = client.get("/transactions?tx_status=REJECTED", headers=he).json()
    assert len(rej_txs) == 1

    reset_resp = client.post("/risk/reset-drift", headers=he)
    assert reset_resp.status_code == 200
    assert reset_resp.json()["active_mode"] == "xgboost_primary"
