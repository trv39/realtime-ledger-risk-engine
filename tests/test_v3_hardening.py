"""Offline unit and integration tests for v3 hardening: idempotency, double-entry journal, disputes, and startup replay."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.ml.scoring import HybridRiskEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "models" / "xgb_paysim.ubj"
SCHEMA_PATH = REPO_ROOT / "models" / "feature_schema.json"


def test_idempotency_key_prevents_double_spend_and_blocks_conflicts(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "idem.db", model_path=MODEL_PATH, schema_path=SCHEMA_PATH)
    client = TestClient(app)

    alice = client.post("/users", json={"username": "alice", "role": "customer"}).json()
    bob = client.post("/users", json={"username": "bob", "role": "customer"}).json()
    ha = {"X-API-Key": alice["api_key"]}
    hb = {"X-API-Key": bob["api_key"]}

    acc_a = client.post("/accounts", headers=ha, json={"initial_balance": 5000.0}).json()
    acc_b = client.post("/accounts", headers=hb, json={"initial_balance": 100.0}).json()

    payload = {
        "sender_account_id": acc_a["account_id"],
        "recipient_account_id": acc_b["account_id"],
        "tx_type": "TRANSFER",
        "amount": 50.0,
        "step": 400,
    }
    first = client.post("/transactions", headers={**ha, "Idempotency-Key": "tx-retry-001"}, json=payload)
    assert first.status_code == 201
    assert first.json()["idempotent_replay"] is False

    retry = client.post("/transactions", headers={**ha, "Idempotency-Key": "tx-retry-001"}, json=payload)
    assert retry.status_code == 201
    assert retry.json()["idempotent_replay"] is True
    assert retry.json()["tx_id"] == first.json()["tx_id"]

    assert client.get(f"/accounts/{acc_a['account_id']}", headers=ha).json()["balance_cents"] == 495000
    assert client.get(f"/accounts/{acc_b['account_id']}", headers=hb).json()["balance_cents"] == 15000

    mismatch = client.post(
        "/transactions",
        headers={**ha, "Idempotency-Key": "tx-retry-001"},
        json={**payload, "amount": 55.0},
    )
    assert mismatch.status_code == 409


def test_double_entry_journal_reconciliation_and_entries_rbac(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "journal.db", model_path=MODEL_PATH, schema_path=SCHEMA_PATH)
    client = TestClient(app)

    alice = client.post("/users", json={"username": "alice", "role": "customer"}).json()
    bob = client.post("/users", json={"username": "bob", "role": "customer"}).json()
    emp = client.post("/users", json={"username": "analyst", "role": "employee"}).json()
    ha, hb, he = {"X-API-Key": alice["api_key"]}, {"X-API-Key": bob["api_key"]}, {"X-API-Key": emp["api_key"]}

    acc_a = client.post("/accounts", headers=ha, json={"initial_balance": 5000.0}).json()
    acc_b = client.post("/accounts", headers=hb, json={"initial_balance": 100.0}).json()

    client.post(
        "/transactions",
        headers=ha,
        json={"sender_account_id": acc_a["account_id"], "recipient_account_id": acc_b["account_id"], "tx_type": "TRANSFER", "amount": 50.0, "step": 400},
    )
    tx_flag = client.post(
        "/transactions",
        headers=ha,
        json={"sender_account_id": acc_a["account_id"], "recipient_account_id": acc_b["account_id"], "tx_type": "TRANSFER", "amount": 4950.0, "step": 401},
    ).json()
    assert tx_flag["status"] == "PENDING_REVIEW"

    rec_mid = client.get("/ledger/reconcile", headers=he).json()
    assert rec_mid["reconciled"] is True
    assert rec_mid["unbalanced_transfer_tx_ids"] == []

    client.post(f"/review-queue/{tx_flag['review_id']}/resolve", headers=he, json={"decision": "REJECT", "note": "fraud"})
    rec_end = client.get("/ledger/reconcile", headers=he).json()
    assert rec_end["reconciled"] is True
    assert rec_end["total_system_cents"] == 510000
    assert rec_end["unbalanced_transfer_tx_ids"] == []

    assert client.get("/ledger/reconcile", headers=ha).status_code == 403
    assert client.get(f"/accounts/{acc_b['account_id']}/entries", headers=ha).status_code == 403
    entries_a = client.get(f"/accounts/{acc_a['account_id']}/entries", headers=ha)
    assert entries_a.status_code == 200
    assert len(entries_a.json()) >= 6


def test_dispute_feeds_false_negatives_to_adwin_and_persists_across_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "persist.db"
    engine1 = HybridRiskEngine(
        model_path=MODEL_PATH,
        schema_path=SCHEMA_PATH,
        adwin_delta=0.05,
        min_updates_for_fallback=10,
    )
    app1 = create_app(db_path=db_file, risk_engine=engine1)
    client1 = TestClient(app1)

    alice = client1.post("/users", json={"username": "alice", "role": "customer"}).json()
    bob = client1.post("/users", json={"username": "bob", "role": "customer"}).json()
    emp = client1.post("/users", json={"username": "analyst", "role": "employee"}).json()
    ha, hb, he = {"X-API-Key": alice["api_key"]}, {"X-API-Key": bob["api_key"]}, {"X-API-Key": emp["api_key"]}

    acc_a = client1.post("/accounts", headers=ha, json={"initial_balance": 200000.0}).json()
    acc_b = client1.post("/accounts", headers=hb, json={"initial_balance": 500.0}).json()

    tx_settled = client1.post(
        "/transactions",
        headers=ha,
        json={"sender_account_id": acc_a["account_id"], "recipient_account_id": acc_b["account_id"], "tx_type": "TRANSFER", "amount": 500.0, "step": 410},
    ).json()
    assert tx_settled["status"] == "SETTLED"

    assert client1.post(
        f"/transactions/{tx_settled['tx_id']}/dispute",
        headers=ha,
        json={"reason": "unauthorized"},
    ).status_code == 403

    disp = client1.post(
        f"/transactions/{tx_settled['tx_id']}/dispute",
        headers=he,
        json={"reason": "confirmed account takeover chargeback"},
    )
    assert disp.status_code == 201
    assert disp.json()["online_updates"] == 1

    assert client1.post(
        f"/transactions/{tx_settled['tx_id']}/dispute",
        headers=he,
        json={"reason": "duplicate"},
    ).status_code == 409

    bal_left = client1.get(f"/accounts/{acc_a['account_id']}", headers=ha).json()["balance"]
    tx_drain = client1.post(
        "/transactions",
        headers=ha,
        json={"sender_account_id": acc_a["account_id"], "recipient_account_id": acc_b["account_id"], "tx_type": "TRANSFER", "amount": bal_left, "step": 411},
    ).json()
    assert tx_drain["status"] == "PENDING_REVIEW"
    res = client1.post(
        f"/review-queue/{tx_drain['review_id']}/resolve",
        headers=he,
        json={"decision": "REJECT", "note": "drain blocked"},
    )
    assert res.status_code == 200
    assert res.json()["online_updates"] == 2

    app2 = create_app(db_path=db_file, model_path=MODEL_PATH, schema_path=SCHEMA_PATH)
    client2 = TestClient(app2)

    health2 = client2.get("/health").json()
    assert health2["replayed_feedback_on_startup"] == 2
    assert health2["online_updates"] == 2

    risk2 = client2.get("/risk/status", headers=he).json()
    assert risk2["replayed_feedback_on_startup"] == 2
    assert risk2["online_updates"] == 2
    assert len(client2.get("/disputes", headers=he).json()) == 1
