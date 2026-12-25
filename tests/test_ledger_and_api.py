"""Offline unit and integration tests for ledger invariants, concurrency, RBAC, and FastAPI endpoints."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.ledger.database import (
    BankingLedger,
    InsufficientFundsError,
    LedgerError,
    PermissionDeniedError,
    cents_to_dollars,
    dollars_to_cents,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "models" / "xgb_paysim.ubj"
SCHEMA_PATH = REPO_ROOT / "models" / "feature_schema.json"


@dataclass(frozen=True)
class StubAssessment:
    risk_score: float
    online_score: float
    threshold: float
    flagged_for_review: bool
    model_used: str
    latency_ms: float


class StubScorer:
    """Deterministic scorer flagging TRANSFER/CASH_OUT transactions at or above flag_above."""

    def __init__(self, flag_above: float = 500.0) -> None:
        self.flag_above = flag_above
        self.threshold = 0.5
        self.online_updates = 0

    def score_transaction(self, record: dict) -> StubAssessment:
        flagged = record["type"] in ("TRANSFER", "CASH_OUT") and float(record["amount"]) >= self.flag_above
        return StubAssessment(
            risk_score=0.95 if flagged else 0.01,
            online_score=0.10,
            threshold=self.threshold,
            flagged_for_review=flagged,
            model_used="stub",
            latency_ms=0.01,
        )

    def learn_feedback(self, record: dict, is_fraud: int) -> int:
        self.online_updates += 1
        return self.online_updates


def test_cent_conversion_edge_cases() -> None:
    assert dollars_to_cents(0.1) + dollars_to_cents(0.2) == 30
    assert dollars_to_cents("19.995") == 2000
    assert cents_to_dollars(12345) == 123.45


def test_ledger_escrow_conservation_and_double_spend_block(tmp_path: Path) -> None:
    ledger = BankingLedger(tmp_path / "ledger.db")
    scorer = StubScorer(flag_above=500.0)

    alice = ledger.create_user("alice", "customer")
    bob = ledger.create_user("bob", "customer")
    emp = ledger.create_user("analyst", "employee")

    acc_a = ledger.create_account(alice["user_id"], 1000.0)
    acc_b = ledger.create_account(bob["user_id"], 250.0)
    initial_total = ledger.total_system_cents()
    assert initial_total == 125000

    tx_hold = ledger.submit_transaction(alice, acc_a["account_id"], acc_b["account_id"], "TRANSFER", 700.0, 10, scorer)
    assert tx_hold["status"] == "PENDING_REVIEW"
    assert ledger.get_account(acc_a["account_id"])["balance_cents"] == 30000
    assert ledger.get_account(acc_a["account_id"])["held_cents"] == 70000
    assert ledger.total_system_cents() == initial_total

    with pytest.raises(InsufficientFundsError):
        ledger.submit_transaction(alice, acc_a["account_id"], acc_b["account_id"], "TRANSFER", 400.0, 11, scorer)

    with pytest.raises(PermissionDeniedError):
        ledger.resolve_review_item(alice, tx_hold["review_id"], "APPROVE")

    rej = ledger.resolve_review_item(emp, tx_hold["review_id"], "REJECT", "suspected takeover")
    assert rej["tx_status"] == "REJECTED"
    assert ledger.get_account(acc_a["account_id"])["balance_cents"] == 100000
    assert ledger.get_account(acc_a["account_id"])["held_cents"] == 0
    assert ledger.total_system_cents() == initial_total

    with pytest.raises(LedgerError):
        ledger.resolve_review_item(emp, tx_hold["review_id"], "APPROVE")

    tx_hold2 = ledger.submit_transaction(alice, acc_a["account_id"], acc_b["account_id"], "TRANSFER", 600.0, 12, scorer)
    app_res = ledger.resolve_review_item(emp, tx_hold2["review_id"], "APPROVE", "verified")
    assert app_res["tx_status"] == "SETTLED"
    assert ledger.get_account(acc_a["account_id"])["balance_cents"] == 40000
    assert ledger.get_account(acc_b["account_id"])["balance_cents"] == 85000
    assert ledger.total_system_cents() == initial_total


def test_concurrent_transfers_prevent_overdraft(tmp_path: Path) -> None:
    ledger = BankingLedger(tmp_path / "concurrent.db")
    scorer = StubScorer(flag_above=10000.0)

    alice = ledger.create_user("alice", "customer")
    bob = ledger.create_user("bob", "customer")
    acc_a = ledger.create_account(alice["user_id"], 350.0)
    acc_b = ledger.create_account(bob["user_id"], 0.0)

    outcomes: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            ledger.submit_transaction(alice, acc_a["account_id"], acc_b["account_id"], "TRANSFER", 300.0, 20, scorer)
            outcome = "OK"
        except InsufficientFundsError:
            outcome = "INSUFFICIENT"
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert outcomes.count("OK") == 1
    assert outcomes.count("INSUFFICIENT") == 5
    assert ledger.get_account(acc_a["account_id"])["balance_cents"] == 5000
    assert ledger.get_account(acc_b["account_id"])["balance_cents"] == 30000
    assert ledger.total_system_cents() == 35000


def test_api_rbac_and_end_to_end_review_flow(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "api.db",
        model_path=MODEL_PATH,
        schema_path=SCHEMA_PATH,
    )
    client = TestClient(app)

    assert client.get("/accounts", headers={"X-API-Key": "invalid"}).status_code == 401

    alice = client.post("/users", json={"username": "alice", "role": "customer"}).json()
    bob = client.post("/users", json={"username": "bob", "role": "customer"}).json()
    emp = client.post("/users", json={"username": "analyst", "role": "employee"}).json()

    ha = {"X-API-Key": alice["api_key"]}
    hb = {"X-API-Key": bob["api_key"]}
    he = {"X-API-Key": emp["api_key"]}

    assert client.post("/accounts", headers=ha, json={"owner_user_id": bob["user_id"], "initial_balance": 100.0}).status_code == 403

    acc_a = client.post("/accounts", headers=ha, json={"initial_balance": 5000.0}).json()
    acc_b = client.post("/accounts", headers=hb, json={"initial_balance": 100.0}).json()

    assert client.get(f"/accounts/{acc_b['account_id']}", headers=ha).status_code == 403
    assert client.get("/review-queue", headers=ha).status_code == 403
    assert len(client.get("/accounts", headers=he).json()) == 2

    tx_steal = client.post(
        "/transactions",
        headers=ha,
        json={
            "sender_account_id": acc_b["account_id"],
            "recipient_account_id": acc_a["account_id"],
            "tx_type": "TRANSFER",
            "amount": 10.0,
            "step": 400,
        },
    )
    assert tx_steal.status_code == 403

    tx_legit = client.post(
        "/transactions",
        headers=ha,
        json={
            "sender_account_id": acc_a["account_id"],
            "recipient_account_id": acc_b["account_id"],
            "tx_type": "TRANSFER",
            "amount": 50.0,
            "step": 400,
        },
    )
    assert tx_legit.status_code == 201
    assert tx_legit.json()["status"] == "SETTLED"

    tx_drain = client.post(
        "/transactions",
        headers=ha,
        json={
            "sender_account_id": acc_a["account_id"],
            "recipient_account_id": acc_b["account_id"],
            "tx_type": "TRANSFER",
            "amount": 4950.0,
            "step": 401,
        },
    )
    assert tx_drain.status_code == 201
    drain_data = tx_drain.json()
    assert drain_data["status"] == "PENDING_REVIEW"

    assert client.post(
        f"/review-queue/{drain_data['review_id']}/resolve",
        headers=ha,
        json={"decision": "APPROVE"},
    ).status_code == 403

    queue = client.get("/review-queue", headers=he).json()
    assert len(queue) == 1
    assert queue[0]["review_id"] == drain_data["review_id"]

    resolved = client.post(
        f"/review-queue/{drain_data['review_id']}/resolve",
        headers=he,
        json={"decision": "REJECT", "note": "confirmed account drain"},
    )
    assert resolved.status_code == 200
    assert resolved.json()["tx_status"] == "REJECTED"
    assert resolved.json()["online_updates"] == 1

    health = client.get("/health").json()
    assert health["total_system_cents"] == 510000
    assert health["online_updates"] == 1
