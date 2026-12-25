# Real-Time Banking Ledger and Streaming Credit-Risk Engine

Hybrid Data, ML, and Backend system combining an atomic SQLite + FastAPI banking ledger with a streaming transaction-risk engine benchmarked on 6.36M PaySim transactions.

## Architecture

* src/ml/features.py: Shared strictly pre-transaction feature engineering (10 numeric features) with verified batch vs single-row parity. Excludes post-execution leaky columns (newbalanceOrig, newbalanceDest, isFlaggedFraud).
* src/ml/scoring.py: HybridRiskEngine scoring live transactions with a portable XGBoost UBJ model (models/xgb_paysim.ubj, 586.61 KB, zero pickle files) paired with an online River HoeffdingTreeClassifier updated from analyst review decisions.
* src/ledger/database.py: SQLite banking ledger storing exact integer cents, using WAL mode and BEGIN IMMEDIATE locks to block concurrent overdrafts, holding flagged funds in escrow, and enforcing customer vs employee RBAC.
* src/api/app.py and src/api/main.py: FastAPI service exposing user/account creation, fund transfers, and an employee-only manual review queue wired to live online learning feedback.
* kaggle/: Reproducible scripts for schema/leakage auditing, chronological 70/30 splitting, offline batch benchmarking, online River streaming benchmarks, and concept-drift stress testing.

## Quickstart (macOS arm64 / Linux)

1. Install dependencies:
   pip install -r requirements.txt
2. Run the fast offline test suite ($0 API cost):
   pytest -v
3. Replay the chronological PaySim sample stream through the FastAPI ledger and review queue:
   python scripts/replay_sample_stream.py --limit 50
4. Run the interactive API locally (Swagger UI at http://127.0.0.1:8000/docs):
   uvicorn src.api.main:app --reload

## Reproducing the Full PaySim Training Pipeline (Kaggle)

Raw PaySim data (~494 MB) is kept off local disk and processed on Kaggle (ealaxi/paysim1):
1. Run kaggle/01_inspect_paysim.py to audit schema, nulls, duplicates, and balance leakage.
2. Run kaggle/02_prepare_split.py to filter TRANSFER/CASH_OUT (2,770,409 rows) and cache a leak-free chronological split (train steps 1 to 322, test steps 323 to 743).
3. Run kaggle/03_train_batch_benchmark.py to train Logistic Regression and XGBoost and export portable models/xgb_paysim.ubj and models/feature_schema.json.
4. Run kaggle/04_stream_and_drift_benchmark.py to evaluate River HoeffdingTree and HoeffdingAdaptiveTree (ADWIN) across 831,925 chronological test events and run the 120,000-event partial-drain concept-drift stress test.

## Key Results

See METRICS.md for full experimental tables and latency percentiles.

* Stationary chronological test set (831,925 events): XGBoost achieved 0.999946 ROC-AUC and 0.990959 PR-AUC; River HoeffdingTree streamed at 72,074.57 events/sec with 0.986713 ROC-AUC, 0.740539 PR-AUC, and 0.943231 recall at 1% FPR.
* Abrupt concept-drift stress test (attacker switches from 100% drain to 35% to 75% drain): Frozen XGBoost recall at 1% FPR dropped from 1.0 to 0.083333 (early) and 0.184211 (late), while Online HoeffdingAdaptiveTree adapted to 0.541667 (early) and 0.631579 (late) after ADWIN alerted within 1,247 events.

## Honest Limitations

* PaySim is a synthetic mobile-money simulator whose fraud rules favor exact balance drains; stationary accuracy is higher than real-world banking data, motivating our concept-drift stress test.
* Online benchmarking assumes immediate label availability rather than delayed chargeback labels.
* SQLite single-writer locking and hashed static API keys are designed for a self-contained single-node backend rather than distributed banking infrastructure.
