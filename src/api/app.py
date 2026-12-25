"""FastAPI application factory for the real-time banking ledger and streaming credit-risk engine."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.ledger.database import (
    BankingLedger,
    ConflictError,
    InsufficientFundsError,
    LedgerError,
    NotFoundError,
    PermissionDeniedError,
    cents_to_dollars,
)
from src.ml.scoring import HybridRiskEngine


class UserCreateRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    role: Literal["customer", "employee"]


class AccountCreateRequest(BaseModel):
    owner_user_id: int | None = None
    initial_balance: float = Field(default=0.0, ge=0.0)


class TransactionRequest(BaseModel):
    sender_account_id: int = Field(gt=0)
    recipient_account_id: int | None = Field(default=None, gt=0)
    tx_type: Literal["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN"]
    amount: float = Field(gt=0.0)
    step: int = Field(default=1, ge=1)


class ReviewResolveRequest(BaseModel):
    decision: Literal["APPROVE", "REJECT"]
    note: str = Field(default="", max_length=500)


class DisputeCreateRequest(BaseModel):
    reason: str = Field(default="confirmed chargeback fraud", min_length=1, max_length=500)


def create_app(
    db_path: Path | str | None = None,
    model_path: Path | str | None = None,
    schema_path: Path | str | None = None,
    threshold_override: float | None = None,
    risk_engine: Any | None = None,
    replay_feedback_on_startup: bool = True,
) -> FastAPI:
    """Create an isolated FastAPI app wired to a SQLite ledger and risk scoring engine."""
    load_dotenv()

    resolved_db = Path(db_path or os.getenv("LEDGER_DB_PATH", "artifacts/ledger.db"))
    resolved_model = Path(model_path or os.getenv("MODEL_PATH", "models/xgb_paysim.ubj"))
    resolved_schema = Path(schema_path or os.getenv("MODEL_SCHEMA_PATH", "models/feature_schema.json"))

    if threshold_override is None:
        env_thr = os.getenv("RISK_REVIEW_THRESHOLD", "").strip()
        if env_thr:
            threshold_override = float(env_thr)

    ledger = BankingLedger(resolved_db)
    engine = risk_engine if risk_engine is not None else HybridRiskEngine(
        model_path=resolved_model,
        schema_path=resolved_schema,
        threshold_override=threshold_override,
    )

    replayed_feedback_count = 0
    if replay_feedback_on_startup and hasattr(engine, "learn_feedback"):
        for event in ledger.list_labeled_feedback_events():
            engine.learn_feedback(event["record"], event["is_fraud"])
            replayed_feedback_count += 1

    app = FastAPI(
        title="Real-Time Banking Ledger & Streaming Credit-Risk Engine",
        version="0.3.0",
    )
    app.state.ledger = ledger
    app.state.risk_engine = engine
    app.state.replayed_feedback_count = replayed_feedback_count

    def get_current_user(x_api_key: str = Header(..., alias="X-API-Key")) -> dict[str, Any]:
        user = ledger.authenticate_user(x_api_key)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key.",
            )
        return user

    def require_employee(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if user["role"] != "employee":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Employee role required.",
            )
        return user

    @app.get("/health")
    def health() -> dict[str, Any]:
        total_cents = ledger.total_system_cents()
        return {
            "status": "ok",
            "risk_threshold": engine.threshold,
            "online_updates": engine.online_updates,
            "replayed_feedback_on_startup": replayed_feedback_count,
            "active_risk_mode": getattr(engine, "active_mode", "xgboost_primary"),
            "drift_active": getattr(engine, "drift_active", False),
            "total_system_cents": total_cents,
            "total_system_balance": cents_to_dollars(total_cents),
        }

    @app.get("/risk/status")
    def risk_status(_: dict[str, Any] = Depends(require_employee)) -> dict[str, Any]:
        if hasattr(engine, "get_status"):
            out = engine.get_status()
        else:
            out = {
                "active_mode": getattr(engine, "active_mode", "xgboost_primary"),
                "drift_active": getattr(engine, "drift_active", False),
                "online_updates": engine.online_updates,
                "primary_threshold": engine.threshold,
            }
        out["replayed_feedback_on_startup"] = replayed_feedback_count
        return out

    @app.post("/risk/reset-drift")
    def reset_drift(_: dict[str, Any] = Depends(require_employee)) -> dict[str, Any]:
        if hasattr(engine, "reset_drift_mode"):
            return engine.reset_drift_mode()
        return {"active_mode": "xgboost_primary", "drift_active": False}

    @app.get("/ledger/reconcile")
    def reconcile_ledger(_: dict[str, Any] = Depends(require_employee)) -> dict[str, Any]:
        return ledger.reconcile_ledger()

    @app.post("/users", status_code=status.HTTP_201_CREATED)
    def create_user(payload: UserCreateRequest) -> dict[str, Any]:
        try:
            return ledger.create_user(payload.username, payload.role)
        except LedgerError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.post("/accounts", status_code=status.HTTP_201_CREATED)
    def create_account(
        payload: AccountCreateRequest,
        user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        target_owner = payload.owner_user_id if payload.owner_user_id is not None else user["user_id"]
        if user["role"] == "customer" and target_owner != user["user_id"]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Customers can only create accounts for themselves.",
            )
        try:
            return ledger.create_account(target_owner, payload.initial_balance)
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except LedgerError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get("/accounts")
    def list_accounts(
        owner_user_id: int | None = Query(default=None),
        user: dict[str, Any] = Depends(get_current_user),
    ) -> list[dict[str, Any]]:
        if user["role"] == "customer":
            return ledger.list_accounts(owner_user_id=user["user_id"])
        return ledger.list_accounts(owner_user_id=owner_user_id)

    @app.get("/accounts/{account_id}")
    def get_account(
        account_id: int,
        user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        try:
            account = ledger.get_account(account_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if user["role"] == "customer" and account["owner_user_id"] != user["user_id"]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Customers can only inspect their own accounts.",
            )
        return account

    @app.get("/accounts/{account_id}/statement")
    def get_account_statement(
        account_id: int,
        limit: int = Query(default=50, ge=1, le=200),
        user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        try:
            account = ledger.get_account(account_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if user["role"] == "customer" and account["owner_user_id"] != user["user_id"]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Customers can only inspect statements for their own accounts.",
            )
        return ledger.get_account_statement(account_id=account_id, limit=limit)

    @app.get("/accounts/{account_id}/entries")
    def get_account_entries(
        account_id: int,
        limit: int = Query(default=100, ge=1, le=500),
        user: dict[str, Any] = Depends(get_current_user),
    ) -> list[dict[str, Any]]:
        try:
            account = ledger.get_account(account_id)
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if user["role"] == "customer" and account["owner_user_id"] != user["user_id"]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Customers can only view ledger entries for their own accounts.",
            )
        return ledger.list_ledger_entries(account_id=account_id, limit=limit)

    @app.get("/transactions")
    def list_transactions(
        account_id: int | None = Query(default=None, gt=0),
        tx_status: Literal["SETTLED", "PENDING_REVIEW", "REJECTED"] | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        user: dict[str, Any] = Depends(get_current_user),
    ) -> list[dict[str, Any]]:
        if user["role"] == "customer":
            if account_id is not None:
                try:
                    account = ledger.get_account(account_id)
                except NotFoundError as exc:
                    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
                if account["owner_user_id"] != user["user_id"]:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Customers can only view transactions for their own accounts.",
                    )
                return ledger.list_transactions(account_id=account_id, status=tx_status, limit=limit)
            return ledger.list_transactions(owner_user_id=user["user_id"], status=tx_status, limit=limit)
        return ledger.list_transactions(account_id=account_id, status=tx_status, limit=limit)

    @app.post("/transactions", status_code=status.HTTP_201_CREATED)
    def submit_transaction(
        payload: TransactionRequest,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        user: dict[str, Any] = Depends(get_current_user),
    ) -> dict[str, Any]:
        try:
            return ledger.submit_transaction(
                actor_user=user,
                sender_account_id=payload.sender_account_id,
                recipient_account_id=payload.recipient_account_id,
                tx_type=payload.tx_type,
                amount=payload.amount,
                step=payload.step,
                risk_scorer=engine,
                idempotency_key=idempotency_key,
            )
        except PermissionDeniedError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (InsufficientFundsError, ConflictError) as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except LedgerError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.post("/transactions/{tx_id}/dispute", status_code=status.HTTP_201_CREATED)
    def record_dispute(
        tx_id: int,
        payload: DisputeCreateRequest,
        employee: dict[str, Any] = Depends(require_employee),
    ) -> dict[str, Any]:
        try:
            result = ledger.record_dispute(
                employee_user=employee,
                tx_id=tx_id,
                reason=payload.reason,
            )
        except PermissionDeniedError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except ConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        except LedgerError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        updates = engine.learn_feedback(
            result["feedback_record"],
            result["is_fraud_label"],
        )
        result["online_updates"] = updates
        result["active_risk_mode"] = getattr(engine, "active_mode", "xgboost_primary")
        result["drift_active"] = getattr(engine, "drift_active", False)
        return result

    @app.get("/disputes")
    def list_disputes(
        limit: int = Query(default=100, ge=1, le=500),
        _: dict[str, Any] = Depends(require_employee),
    ) -> list[dict[str, Any]]:
        return ledger.list_disputes(limit=limit)

    @app.get("/review-queue")
    def list_review_queue(
        review_status: Literal["PENDING", "APPROVED", "REJECTED"] | None = Query(default="PENDING"),
        _: dict[str, Any] = Depends(require_employee),
    ) -> list[dict[str, Any]]:
        return ledger.list_review_queue(status=review_status)

    @app.post("/review-queue/{review_id}/resolve")
    def resolve_review_item(
        review_id: int,
        payload: ReviewResolveRequest,
        employee: dict[str, Any] = Depends(require_employee),
    ) -> dict[str, Any]:
        try:
            result = ledger.resolve_review_item(
                employee_user=employee,
                review_id=review_id,
                decision=payload.decision,
                note=payload.note,
            )
        except PermissionDeniedError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except NotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except LedgerError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

        updates = engine.learn_feedback(
            result["feedback_record"],
            result["analyst_label_is_fraud"],
        )
        result["online_updates"] = updates
        result["active_risk_mode"] = getattr(engine, "active_mode", "xgboost_primary")
        result["drift_active"] = getattr(engine, "drift_active", False)
        return result

    return app
