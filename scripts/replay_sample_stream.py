"""Replay the chronological PaySim sample stream through the FastAPI ledger and review queue."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from fastapi.testclient import TestClient

from src.api.app import create_app


def compute_seed_balance(old_orig: float, amount: float, tx_type: str) -> tuple[float, bool]:
    """Return initial ledger balance for replay and whether a liquidity buffer was added."""
    if tx_type == "CASH_IN" or old_orig >= amount:
        return old_orig, False
    return round(amount * 2.0 + 100.0, 2), True


def replay_stream(
    sample_csv: Path,
    model_path: Path,
    schema_path: Path,
    limit: int = 50,
) -> dict:
    df = pd.read_csv(sample_csv).head(limit)
    tmp_db = Path(tempfile.mkdtemp()) / "replay_ledger.db"

    app = create_app(
        db_path=tmp_db,
        model_path=model_path,
        schema_path=schema_path,
    )
    client = TestClient(app)

    employee = client.post("/users", json={"username": "replay_analyst", "role": "employee"}).json()
    emp_headers = {"X-API-Key": employee["api_key"]}

    settled_direct = 0
    flagged_for_review = 0
    approved_after_review = 0
    rejected_after_review = 0
    buffered_accounts = 0
    total_seeded_cents = 0
    settled_cash_out_cents = 0

    for idx, row in enumerate(df.to_dict(orient="records")):
        tx_type = str(row["type"]).upper()
        amount = round(float(row["amount"]), 2)
        if amount <= 0.0:
            continue

        old_orig = round(float(row["oldbalanceOrg"]), 2)
        old_dest = round(float(row["oldbalanceDest"]), 2)
        seed_orig, was_buffered = compute_seed_balance(old_orig, amount, tx_type)
        if was_buffered:
            buffered_accounts += 1

        sender_user = client.post(
            "/users",
            json={"username": f"cust_orig_{idx}", "role": "customer"},
        ).json()
        sender_headers = {"X-API-Key": sender_user["api_key"]}
        sender_acc = client.post(
            "/accounts",
            headers=sender_headers,
            json={"initial_balance": seed_orig},
        ).json()
        total_seeded_cents += int(sender_acc["balance_cents"])

        recipient_id = None
        if tx_type == "TRANSFER":
            dest_user = client.post(
                "/users",
                json={"username": f"cust_dest_{idx}", "role": "customer"},
            ).json()
            dest_headers = {"X-API-Key": dest_user["api_key"]}
            dest_acc = client.post(
                "/accounts",
                headers=dest_headers,
                json={"initial_balance": old_dest},
            ).json()
            recipient_id = int(dest_acc["account_id"])
            total_seeded_cents += int(dest_acc["balance_cents"])

        tx_resp = client.post(
            "/transactions",
            headers=sender_headers,
            json={
                "sender_account_id": int(sender_acc["account_id"]),
                "recipient_account_id": recipient_id,
                "tx_type": tx_type,
                "amount": amount,
                "step": int(row["step"]),
            },
        )
        tx_resp.raise_for_status()
        tx_data = tx_resp.json()

        if tx_data["status"] == "SETTLED":
            settled_direct += 1
            if tx_type == "CASH_OUT":
                settled_cash_out_cents += int(tx_data["amount_cents"])
        elif tx_data["status"] == "PENDING_REVIEW":
            flagged_for_review += 1
            decision = "REJECT" if int(row["isFraud"]) == 1 else "APPROVE"
            res = client.post(
                f"/review-queue/{tx_data['review_id']}/resolve",
                headers=emp_headers,
                json={"decision": decision, "note": "replay ground-truth resolution"},
            )
            res.raise_for_status()
            if decision == "APPROVE":
                approved_after_review += 1
                if tx_type == "CASH_OUT":
                    settled_cash_out_cents += int(tx_data["amount_cents"])
            else:
                rejected_after_review += 1

    health = client.get("/health").json()
    expected_final_cents = total_seeded_cents - settled_cash_out_cents
    summary = {
        "events_replayed": settled_direct + flagged_for_review,
        "settled_direct": settled_direct,
        "flagged_for_review": flagged_for_review,
        "approved_after_review": approved_after_review,
        "rejected_after_review": rejected_after_review,
        "buffered_accounts": buffered_accounts,
        "online_updates": health["online_updates"],
        "total_seeded_cents": total_seeded_cents,
        "settled_cash_out_cents": settled_cash_out_cents,
        "expected_final_cents": expected_final_cents,
        "final_system_cents": health["total_system_cents"],
        "balance_reconciled": health["total_system_cents"] == expected_final_cents,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay sample PaySim stream through FastAPI ledger.")
    parser.add_argument("--sample-csv", default="data/sample/sample_transactions.csv")
    parser.add_argument("--model-path", default="models/xgb_paysim.ubj")
    parser.add_argument("--schema-path", default="models/feature_schema.json")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    replay_stream(
        sample_csv=Path(args.sample_csv),
        model_path=Path(args.model_path),
        schema_path=Path(args.schema_path),
        limit=args.limit,
    )
