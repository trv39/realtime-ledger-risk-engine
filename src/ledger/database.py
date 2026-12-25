"""Atomic SQLite banking ledger with integer-cent balances, RBAC users, and manual review queue."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterator

VALID_ROLES = ("customer", "employee")
VALID_TX_TYPES = ("TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN")


def dollars_to_cents(amount: float | int | str | Decimal) -> int:
    """Convert dollar amount to exact integer cents using HALF_UP rounding."""
    dec = Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int(dec * 100)


def cents_to_dollars(cents: int) -> float:
    """Convert integer cents to a 2-decimal dollar float for display."""
    return round(cents / 100.0, 2)


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LedgerError(Exception):
    """Base error for ledger validation or state violations."""


class InsufficientFundsError(LedgerError):
    """Raised when available account balance is below the requested amount."""


class NotFoundError(LedgerError):
    """Raised when a user, account, transaction, or review item does not exist."""


class PermissionDeniedError(LedgerError):
    """Raised when a user attempts an action outside their role or ownership."""


class BankingLedger:
    """SQLite-backed atomic ledger enforcing conservation of funds and review holds."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    @contextmanager
    def _atomic(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            if conn.in_transaction:
                conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        ddl_statements = (
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL CHECK (role IN ('customer', 'employee')),
                api_key_hash TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS accounts (
                account_id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_user_id INTEGER NOT NULL REFERENCES users(user_id),
                balance_cents INTEGER NOT NULL CHECK (balance_cents >= 0),
                held_cents INTEGER NOT NULL DEFAULT 0 CHECK (held_cents >= 0),
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS transactions (
                tx_id INTEGER PRIMARY KEY AUTOINCREMENT,
                step INTEGER NOT NULL,
                tx_type TEXT NOT NULL,
                amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
                sender_account_id INTEGER NOT NULL REFERENCES accounts(account_id),
                recipient_account_id INTEGER REFERENCES accounts(account_id),
                old_orig_cents INTEGER NOT NULL,
                old_dest_cents INTEGER NOT NULL,
                risk_score REAL NOT NULL,
                online_score REAL NOT NULL,
                threshold REAL NOT NULL,
                model_used TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('SETTLED', 'PENDING_REVIEW', 'REJECTED')),
                created_at TEXT NOT NULL,
                resolved_at TEXT,
                resolved_by_user_id INTEGER REFERENCES users(user_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS review_queue (
                review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                tx_id INTEGER NOT NULL UNIQUE REFERENCES transactions(tx_id),
                status TEXT NOT NULL CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED')),
                analyst_note TEXT,
                analyst_label_is_fraud INTEGER,
                created_at TEXT NOT NULL,
                resolved_at TEXT,
                resolved_by_user_id INTEGER REFERENCES users(user_id)
            )
            """,
        )
        with self._atomic() as conn:
            for stmt in ddl_statements:
                conn.execute(stmt)

    def create_user(self, username: str, role: str, api_key: str | None = None) -> dict[str, Any]:
        if role not in VALID_ROLES:
            raise LedgerError(f"Invalid role: {role}. Must be one of {VALID_ROLES}.")
        clean_name = username.strip()
        if not clean_name:
            raise LedgerError("Username cannot be empty.")
        raw_key = api_key if api_key else secrets.token_urlsafe(24)
        key_hash = hash_api_key(raw_key)
        now = utc_now_iso()
        with self._atomic() as conn:
            try:
                cur = conn.execute(
                    "INSERT INTO users (username, role, api_key_hash, created_at) VALUES (?, ?, ?, ?)",
                    (clean_name, role, key_hash, now),
                )
            except sqlite3.IntegrityError as exc:
                raise LedgerError(f"User or API key already exists: {exc}") from exc
            user_id = int(cur.lastrowid)
        return {"user_id": user_id, "username": clean_name, "role": role, "api_key": raw_key, "created_at": now}

    def authenticate_user(self, raw_api_key: str) -> dict[str, Any] | None:
        key_hash = hash_api_key(raw_api_key)
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT user_id, username, role, created_at FROM users WHERE api_key_hash = ?",
                (key_hash,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def create_account(self, owner_user_id: int, initial_balance: float = 0.0) -> dict[str, Any]:
        balance_cents = dollars_to_cents(initial_balance)
        if balance_cents < 0:
            raise LedgerError("Initial balance cannot be negative.")
        now = utc_now_iso()
        with self._atomic() as conn:
            owner = conn.execute("SELECT user_id FROM users WHERE user_id = ?", (owner_user_id,)).fetchone()
            if not owner:
                raise NotFoundError(f"User {owner_user_id} not found.")
            cur = conn.execute(
                "INSERT INTO accounts (owner_user_id, balance_cents, held_cents, created_at) VALUES (?, ?, 0, ?)",
                (owner_user_id, balance_cents, now),
            )
            account_id = int(cur.lastrowid)
        return self.get_account(account_id)

    def get_account(self, account_id: int) -> dict[str, Any]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM accounts WHERE account_id = ?", (account_id,)).fetchone()
            if not row:
                raise NotFoundError(f"Account {account_id} not found.")
            return self._format_account(row)
        finally:
            conn.close()

    def list_accounts(self, owner_user_id: int | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if owner_user_id is None:
                rows = conn.execute("SELECT * FROM accounts ORDER BY account_id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM accounts WHERE owner_user_id = ? ORDER BY account_id ASC",
                    (owner_user_id,),
                ).fetchall()
            return [self._format_account(r) for r in rows]
        finally:
            conn.close()

    def total_system_cents(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute("SELECT COALESCE(SUM(balance_cents + held_cents), 0) AS total FROM accounts").fetchone()
            return int(row["total"])
        finally:
            conn.close()

    def submit_transaction(
        self,
        actor_user: dict[str, Any],
        sender_account_id: int,
        recipient_account_id: int | None,
        tx_type: str,
        amount: float,
        step: int,
        risk_scorer,
    ) -> dict[str, Any]:
        clean_type = tx_type.upper()
        if clean_type not in VALID_TX_TYPES:
            raise LedgerError(f"Unsupported transaction type: {clean_type}.")
        amount_cents = dollars_to_cents(amount)
        if amount_cents <= 0:
            raise LedgerError("Transaction amount must be strictly positive.")
        if clean_type == "TRANSFER":
            if recipient_account_id is None:
                raise LedgerError("TRANSFER requires recipient_account_id.")
            if recipient_account_id == sender_account_id:
                raise LedgerError("Cannot transfer funds to the same account.")

        now = utc_now_iso()
        with self._atomic() as conn:
            sender = conn.execute(
                "SELECT * FROM accounts WHERE account_id = ?", (sender_account_id,)
            ).fetchone()
            if not sender:
                raise NotFoundError(f"Sender account {sender_account_id} not found.")

            if actor_user["role"] == "customer" and sender["owner_user_id"] != actor_user["user_id"]:
                raise PermissionDeniedError("Customers can only initiate transactions from their own accounts.")

            old_dest_cents = 0
            if recipient_account_id is not None:
                recipient = conn.execute(
                    "SELECT * FROM accounts WHERE account_id = ?", (recipient_account_id,)
                ).fetchone()
                if not recipient:
                    raise NotFoundError(f"Recipient account {recipient_account_id} not found.")
                old_dest_cents = int(recipient["balance_cents"])

            old_orig_cents = int(sender["balance_cents"])
            if clean_type != "CASH_IN" and old_orig_cents < amount_cents:
                raise InsufficientFundsError(
                    f"Insufficient available balance: have {cents_to_dollars(old_orig_cents)}, need {cents_to_dollars(amount_cents)}."
                )

            feature_record = {
                "step": int(step),
                "type": clean_type,
                "amount": cents_to_dollars(amount_cents),
                "oldbalanceOrg": cents_to_dollars(old_orig_cents),
                "oldbalanceDest": cents_to_dollars(old_dest_cents),
            }
            assessment = risk_scorer.score_transaction(feature_record)

            if clean_type == "CASH_IN":
                status = "SETTLED"
                conn.execute(
                    "UPDATE accounts SET balance_cents = balance_cents + ? WHERE account_id = ?",
                    (amount_cents, sender_account_id),
                )
            elif assessment.flagged_for_review:
                status = "PENDING_REVIEW"
                conn.execute(
                    "UPDATE accounts SET balance_cents = balance_cents - ?, held_cents = held_cents + ? WHERE account_id = ?",
                    (amount_cents, amount_cents, sender_account_id),
                )
            else:
                status = "SETTLED"
                conn.execute(
                    "UPDATE accounts SET balance_cents = balance_cents - ? WHERE account_id = ?",
                    (amount_cents, sender_account_id),
                )
                if clean_type == "TRANSFER" and recipient_account_id is not None:
                    conn.execute(
                        "UPDATE accounts SET balance_cents = balance_cents + ? WHERE account_id = ?",
                        (amount_cents, recipient_account_id),
                    )

            cur = conn.execute(
                """
                INSERT INTO transactions (
                    step, tx_type, amount_cents, sender_account_id, recipient_account_id,
                    old_orig_cents, old_dest_cents, risk_score, online_score, threshold,
                    model_used, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(step),
                    clean_type,
                    amount_cents,
                    sender_account_id,
                    recipient_account_id,
                    old_orig_cents,
                    old_dest_cents,
                    float(assessment.risk_score),
                    float(assessment.online_score),
                    float(assessment.threshold),
                    str(assessment.model_used),
                    status,
                    now,
                ),
            )
            tx_id = int(cur.lastrowid)

            review_id = None
            if status == "PENDING_REVIEW":
                rcur = conn.execute(
                    "INSERT INTO review_queue (tx_id, status, created_at) VALUES (?, 'PENDING', ?)",
                    (tx_id, now),
                )
                review_id = int(rcur.lastrowid)

        tx_out = self.get_transaction(tx_id)
        tx_out["review_id"] = review_id
        tx_out["scoring_latency_ms"] = assessment.latency_ms
        return tx_out

    def get_transaction(self, tx_id: int) -> dict[str, Any]:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM transactions WHERE tx_id = ?", (tx_id,)).fetchone()
            if not row:
                raise NotFoundError(f"Transaction {tx_id} not found.")
            return self._format_transaction(row)
        finally:
            conn.close()

    def list_transactions(
        self,
        account_id: int | None = None,
        owner_user_id: int | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            clauses = []
            params: list[Any] = []
            if account_id is not None:
                clauses.append("(t.sender_account_id = ? OR t.recipient_account_id = ?)")
                params.extend([account_id, account_id])
            if owner_user_id is not None:
                clauses.append(
                    "(t.sender_account_id IN (SELECT account_id FROM accounts WHERE owner_user_id = ?) "
                    "OR t.recipient_account_id IN (SELECT account_id FROM accounts WHERE owner_user_id = ?))"
                )
                params.extend([owner_user_id, owner_user_id])
            if status is not None:
                clauses.append("t.status = ?")
                params.append(status.upper())

            query = "SELECT t.* FROM transactions t"
            if clauses:
                query += " WHERE " + " AND ".join(clauses)
            query += " ORDER BY t.tx_id DESC LIMIT ?"
            params.append(int(limit))
            rows = conn.execute(query, tuple(params)).fetchall()
            return [self._format_transaction(r) for r in rows]
        finally:
            conn.close()

    def get_account_statement(self, account_id: int, limit: int = 50) -> dict[str, Any]:
        account = self.get_account(account_id)
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM transactions
                WHERE sender_account_id = ? OR recipient_account_id = ?
                ORDER BY tx_id DESC
                """,
                (account_id, account_id),
            ).fetchall()
        finally:
            conn.close()

        settled_inflow_cents = 0
        settled_outflow_cents = 0
        counts = {"SETTLED": 0, "PENDING_REVIEW": 0, "REJECTED": 0}

        for r in rows:
            st = str(r["status"])
            if st in counts:
                counts[st] += 1
            if st == "SETTLED":
                amt = int(r["amount_cents"])
                if r["tx_type"] == "CASH_IN" and int(r["sender_account_id"]) == account_id:
                    settled_inflow_cents += amt
                elif r["recipient_account_id"] is not None and int(r["recipient_account_id"]) == account_id:
                    settled_inflow_cents += amt
                elif int(r["sender_account_id"]) == account_id:
                    settled_outflow_cents += amt

        return {
            "account": account,
            "summary": {
                "total_transactions": len(rows),
                "settled_count": counts["SETTLED"],
                "pending_review_count": counts["PENDING_REVIEW"],
                "rejected_count": counts["REJECTED"],
                "settled_inflow_cents": settled_inflow_cents,
                "settled_inflow": cents_to_dollars(settled_inflow_cents),
                "settled_outflow_cents": settled_outflow_cents,
                "settled_outflow": cents_to_dollars(settled_outflow_cents),
            },
            "recent_transactions": [self._format_transaction(r) for r in rows[:limit]],
        }

    def list_review_queue(self, status: str | None = "PENDING") -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            query = """
                SELECT rq.review_id, rq.tx_id, rq.status AS review_status, rq.analyst_note,
                       rq.analyst_label_is_fraud, rq.created_at AS queued_at, rq.resolved_at,
                       rq.resolved_by_user_id, t.step, t.tx_type, t.amount_cents,
                       t.sender_account_id, t.recipient_account_id, t.old_orig_cents,
                       t.old_dest_cents, t.risk_score, t.online_score, t.threshold,
                       t.model_used, t.status AS tx_status
                FROM review_queue rq
                JOIN transactions t ON t.tx_id = rq.tx_id
            """
            params: tuple[Any, ...] = ()
            if status:
                query += " WHERE rq.status = ?"
                params = (status.upper(),)
            query += " ORDER BY rq.review_id ASC"
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["amount"] = cents_to_dollars(int(item["amount_cents"]))
                item["oldbalanceOrg"] = cents_to_dollars(int(item["old_orig_cents"]))
                item["oldbalanceDest"] = cents_to_dollars(int(item["old_dest_cents"]))
                out.append(item)
            return out
        finally:
            conn.close()

    def resolve_review_item(
        self,
        employee_user: dict[str, Any],
        review_id: int,
        decision: str,
        note: str = "",
    ) -> dict[str, Any]:
        if employee_user["role"] != "employee":
            raise PermissionDeniedError("Only employees can resolve review queue items.")
        clean_decision = decision.upper()
        if clean_decision not in ("APPROVE", "REJECT"):
            raise LedgerError("Decision must be APPROVE or REJECT.")

        now = utc_now_iso()
        with self._atomic() as conn:
            row = conn.execute(
                """
                SELECT rq.review_id, rq.tx_id, rq.status AS review_status,
                       t.step, t.tx_type, t.amount_cents, t.sender_account_id,
                       t.recipient_account_id, t.old_orig_cents, t.old_dest_cents
                FROM review_queue rq
                JOIN transactions t ON t.tx_id = rq.tx_id
                WHERE rq.review_id = ?
                """,
                (review_id,),
            ).fetchone()
            if not row:
                raise NotFoundError(f"Review item {review_id} not found.")
            if row["review_status"] != "PENDING":
                raise LedgerError(f"Review item {review_id} is already {row['review_status']}.")

            amount_cents = int(row["amount_cents"])
            sender_id = int(row["sender_account_id"])
            recipient_id = row["recipient_account_id"]
            tx_type = str(row["tx_type"])

            if clean_decision == "APPROVE":
                new_review_status = "APPROVED"
                new_tx_status = "SETTLED"
                is_fraud_label = 0
                conn.execute(
                    "UPDATE accounts SET held_cents = held_cents - ? WHERE account_id = ?",
                    (amount_cents, sender_id),
                )
                if tx_type == "TRANSFER" and recipient_id is not None:
                    conn.execute(
                        "UPDATE accounts SET balance_cents = balance_cents + ? WHERE account_id = ?",
                        (amount_cents, int(recipient_id)),
                    )
            else:
                new_review_status = "REJECTED"
                new_tx_status = "REJECTED"
                is_fraud_label = 1
                conn.execute(
                    "UPDATE accounts SET held_cents = held_cents - ?, balance_cents = balance_cents + ? WHERE account_id = ?",
                    (amount_cents, amount_cents, sender_id),
                )

            conn.execute(
                """
                UPDATE transactions
                SET status = ?, resolved_at = ?, resolved_by_user_id = ?
                WHERE tx_id = ?
                """,
                (new_tx_status, now, employee_user["user_id"], int(row["tx_id"])),
            )
            conn.execute(
                """
                UPDATE review_queue
                SET status = ?, analyst_note = ?, analyst_label_is_fraud = ?,
                    resolved_at = ?, resolved_by_user_id = ?
                WHERE review_id = ?
                """,
                (new_review_status, note, is_fraud_label, now, employee_user["user_id"], review_id),
            )

            feedback_record = {
                "step": int(row["step"]),
                "type": tx_type,
                "amount": cents_to_dollars(amount_cents),
                "oldbalanceOrg": cents_to_dollars(int(row["old_orig_cents"])),
                "oldbalanceDest": cents_to_dollars(int(row["old_dest_cents"])),
            }

        return {
            "review_id": review_id,
            "tx_id": int(row["tx_id"]),
            "review_status": new_review_status,
            "tx_status": new_tx_status,
            "analyst_label_is_fraud": is_fraud_label,
            "resolved_at": now,
            "resolved_by_user_id": employee_user["user_id"],
            "feedback_record": feedback_record,
        }

    @staticmethod
    def _format_account(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "account_id": int(row["account_id"]),
            "owner_user_id": int(row["owner_user_id"]),
            "balance_cents": int(row["balance_cents"]),
            "held_cents": int(row["held_cents"]),
            "balance": cents_to_dollars(int(row["balance_cents"])),
            "held_balance": cents_to_dollars(int(row["held_cents"])),
            "created_at": row["created_at"],
        }

    @staticmethod
    def _format_transaction(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "tx_id": int(row["tx_id"]),
            "step": int(row["step"]),
            "tx_type": row["tx_type"],
            "amount_cents": int(row["amount_cents"]),
            "amount": cents_to_dollars(int(row["amount_cents"])),
            "sender_account_id": int(row["sender_account_id"]),
            "recipient_account_id": int(row["recipient_account_id"]) if row["recipient_account_id"] is not None else None,
            "risk_score": float(row["risk_score"]),
            "online_score": float(row["online_score"]),
            "threshold": float(row["threshold"]),
            "model_used": row["model_used"],
            "status": row["status"],
            "created_at": row["created_at"],
            "resolved_at": row["resolved_at"],
            "resolved_by_user_id": row["resolved_by_user_id"],
        }
