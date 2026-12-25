# Real-Time Banking Ledger and Streaming Credit-Risk Engine

Hybrid Data, ML, and Backend system combining an atomic, double-entry FastAPI + SQLite banking ledger with a streaming transaction-risk engine featuring live ADWIN drift auto-fallback, post-settlement dispute feedback, and deterministic restart recovery—benchmarked on 6.36M PaySim transactions.

## Benchmark Highlights

### 1. Offline Batch vs. Online Streaming (831,925 Chronological Test Events)
![Offline Batch vs Online Streaming Benchmark](docs/charts/01_batch_vs_streaming.png)

### 2. Concept-Drift Fragility & Multi-Day Recovery by Label Delay
![Concept Drift Recall Recovery and Multi-Day Rolling ROC-AUC](docs/charts/02_concept_drift_recovery.png)

### 3. Stationary Stream Sensitivity to Chargeback / Label Delay
![Label Delay Sensitivity](docs/charts/03_label_delay_sensitivity.png)

## Architecture

* **`src/ml/features.py`:** Strictly pre-transaction feature engineering (10 numeric features) with verified batch vs. single-row parity. Excludes post-execution leaky columns (`newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`).
* **`src/ml/scoring.py`:** `HybridRiskEngine` scores transactions with a portable XGBoost UBJ model (`models/xgb_paysim.ubj`, 586.61 KB, zero pickle files), updates an online River `HoeffdingTreeClassifier` from both analyst review decisions and post-settlement fraud disputes, monitors live XGBoost error via `river.drift.ADWIN`, and automatically switches to a blended fallback mode (`0.30 * xgb + 0.70 * river`) when drift triggers.
* **`src/ledger/database.py`:** Atomic SQLite banking ledger storing exact integer cents with `BEGIN IMMEDIATE` write locks to prevent concurrent overdrafts, an append-only `ledger_entries` double-entry journal (`AVAILABLE` + `HELD` buckets) with zero-sum transfer reconciliation, SHA-256 `Idempotency-Key` request deduplication, escrow holds, post-settlement dispute recording, and `customer` vs. `employee` RBAC.
* **`src/api/app.py` & `src/api/main.py`:** FastAPI backend that deterministically replays all verified review and dispute labels from SQLite into `HybridRiskEngine` on startup (zero pickle files) and exposes:
  * Accounts & Journal: `POST /users`, `POST /accounts`, `GET /accounts`, `GET /accounts/{account_id}`, `GET /accounts/{account_id}/statement`, `GET /accounts/{account_id}/entries`, `GET /ledger/reconcile`
  * Transactions & Disputes: `POST /transactions` (supports `Idempotency-Key` header), `GET /transactions`, `POST /transactions/{tx_id}/dispute`, `GET /disputes`
  * Review Queue & Risk Telemetry: `GET /review-queue`, `POST /review-queue/{review_id}/resolve`, `GET /health`, `GET /risk/status`, `POST /risk/reset-drift`
* **`kaggle/`:** Reproducible pipeline scripts for schema/leakage audit, chronological 70/30 splitting, offline batch benchmarking, online streaming + drift stress testing, and 0h/24h/72h delayed-label benchmarking.

## Quickstart (macOS arm64 / Linux)

1. Install dependencies: `pip install -r requirements.txt`
2. Run the fast offline test suite (`$0` cost, 14 tests): `pytest -v`
3. Replay the chronological PaySim sample stream through the FastAPI ledger, review queue, and River feedback loop: `python scripts/replay_sample_stream.py --limit 50`
4. Regenerate benchmark charts from verified JSON artifacts: `python scripts/generate_charts.py`
5. Start the interactive API locally (Swagger UI at `http://127.0.0.1:8000/docs`): `uvicorn src.api.main:app --reload`

## Reproducing the Full PaySim Pipeline (Kaggle)

Raw PaySim data (~494 MB) is kept off local disk and processed on Kaggle (`ealaxi/paysim1`):
1. `kaggle/01_inspect_paysim.py` — Schema, null/duplicate, and balance-drain leakage audit across 6.36M rows.
2. `kaggle/02_prepare_split.py` — Filters `TRANSFER`/`CASH_OUT` (2,770,409 rows) into a leak-free chronological split (train steps 1–322, test steps 323–743, 0 overlap).
3. `kaggle/03_train_batch_benchmark.py` — Trains Logistic Regression & XGBoost, calibrates the 1% FPR threshold on the training validation tail, and exports `models/xgb_paysim.ubj` + `models/feature_schema.json`.
4. `kaggle/04_stream_and_drift_benchmark.py` — Benchmarks River `HoeffdingTree` and `HoeffdingAdaptiveTree` across 831,925 chronological test events + 120k partial-drain drift test.
5. `kaggle/05_delayed_label_benchmark.py` — Benchmarks 0h, 24h, and 72h chargeback label delays across stationary (831,925 events) and multi-day concept-drift (160,000 events, 337h) streams.

## Verified Results & Honest Limitations

See [METRICS.md](METRICS.md) for complete tables, latency percentiles, calibration analysis, and honest limitations (including PaySim's synthetic exact-drain bias, sparse repeating `nameOrig` accounts, probability saturation under high `pos_weight`, and single-node SQLite scope).
