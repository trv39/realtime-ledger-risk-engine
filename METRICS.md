# Verified Metrics and Experimental Results

All numbers below were measured directly during Kaggle CPU training/streaming runs and local Apple Silicon (macOS arm64) verification.

## 1. Dataset Audit and Chronological Split (PaySim)

* Raw dataset: 6,362,620 rows, 11 columns, 0 nulls, 0 empty strings, 0 exact duplicate rows, steps 1 to 743 (strictly monotonic).
* Overall fraud rate: 8,213 / 6,362,620 (0.1291%).
* Fraud concentration by type: TRANSFER (4,097 / 532,909, 0.7688%) and CASH_OUT (4,116 / 2,237,500, 0.1840%). CASH_IN, DEBIT, and PAYMENT contain 0 frauds.
* Leakage audit: exact_drain_to_zero_rate is 97.7% for fraud vs 0.0% for non-fraud; newbalanceOrig_is_zero_rate is 98.05% for fraud vs 56.68% for non-fraud. Post-execution columns (newbalanceOrig, newbalanceDest, isFlaggedFraud) and account IDs (nameOrig, nameDest) were excluded.
* Filtered dataset (TRANSFER + CASH_OUT): 2,770,409 rows, 0 duplicates removed.
* Chronological train split (steps 1 to 322): 1,938,484 rows, 3,633 frauds (0.1874% fraud rate).
* Chronological test split (steps 323 to 743): 831,925 rows, 4,580 frauds (0.5505% fraud rate).
* Exact train/test key overlap: 0.

## 2. Offline Batch vs Online Streaming Benchmark (831,925 Test Rows, Kaggle CPU)

* Logistic Regression (offline batch, class_weight="balanced"): ROC-AUC 0.968157, PR-AUC 0.410484, Recall at 1% FPR 0.526856 (actual FPR 0.00999), train time 7.7243s, single-row latency mean 0.4419 ms (p50 0.4377 ms, p95 0.4717 ms).
* XGBoost Hist (offline batch, scale_pos_weight 532.5767): ROC-AUC 0.999946, PR-AUC 0.990959, Recall at 1% FPR 0.999782 (actual FPR 0.00999), train time 18.6219s, single-row latency mean 0.3204 ms (p50 0.2872 ms, p95 0.3332 ms).
* XGBoost validation-calibrated operating point (threshold 0.001235 calibrated on chronological training tail, zero test leakage): Test Recall 0.999782, Test FPR 0.009164, Test Precision 0.376532.
* Portable artifact verification: models/xgb_paysim.ubj size 586.61 KB, reload max_abs_diff 0.0.
* River HoeffdingTreeClassifier (prequential stream, 100k warmup, pos_weight 50.0): ROC-AUC 0.986713 (River streaming ROC-AUC 0.969472), PR-AUC 0.740539, Recall at 1% FPR 0.943231 (actual FPR 0.009301), warmup 0.3478s, full stream 11.5426s (72,074.57 events/sec), single-row predict p50 0.0016 ms (p95 0.0021 ms), single-row learn p50 0.0022 ms (p95 0.0024 ms), ADWIN error drifts 27.
* River HoeffdingAdaptiveTreeClassifier (ADWIN, 100k warmup, pos_weight 50.0): ROC-AUC 0.967191 (River streaming ROC-AUC 0.953277), PR-AUC 0.316052, Recall at 1% FPR 0.882969 (actual FPR 0.009978), warmup 9.9753s, full stream 120.9191s (6,880.01 events/sec), single-row predict p50 0.019 ms (p95 0.0282 ms), single-row learn p50 0.0668 ms (p95 0.0854 ms), ADWIN error drifts 124.

## 3. Concept-Drift Stress Test (120,000 Events, Abrupt Shift at Event 40,000)

Scenario: Attackers shift abruptly at event 40,000 from draining 100% of oldbalanceOrg to draining 35% to 75%.

* Phase 1 Pre-Drift (40,000 rows, 30 frauds): Frozen XGBoost ROC-AUC 0.999878, PR-AUC 0.904473, Recall at 1% FPR 1.0. Online HoeffdingAdaptiveTree ROC-AUC 0.784422, PR-AUC 0.008328, Recall at 1% FPR 0.0.
* Phase 2 Post-Drift Early (20,000 rows, 24 frauds): Frozen XGBoost ROC-AUC 0.753732, PR-AUC 0.045257, Recall at 1% FPR 0.083333. Online HoeffdingAdaptiveTree ROC-AUC 0.910156, PR-AUC 0.0676, Recall at 1% FPR 0.541667. First post-drift ADWIN alert at index 41,247.
* Phase 2 Post-Drift Late (60,000 rows, 38 frauds): Frozen XGBoost ROC-AUC 0.737418, PR-AUC 0.041428, Recall at 1% FPR 0.184211. Online HoeffdingAdaptiveTree ROC-AUC 0.94391, PR-AUC 0.1204, Recall at 1% FPR 0.631579.

## 4. Local macOS arm64 Verification

* Cross-platform portable load check (200 sample test rows: 100 fraud, 100 legit): 101 flagged, 100/100 frauds caught, 200 live River feedback updates, mean scoring latency 0.0329 ms.
* Automated offline pytest suite (ledger invariants, 6-thread concurrent overdraft test, RBAC, API review flow, feature parity, leakage checks): 9 passed in 0.82s.

## 5. Honest Limitations

* Simulator artifacts: Even after removing post-execution balance columns, PaySim fraud still predominantly drains 100% of oldbalanceOrg, which inflates stationary XGBoost ROC-AUC (0.999946) relative to real-world banking fraud. The concept-drift stress test exposes this fragility directly.
* Prequential immediate-label assumption: Streaming benchmarks assume ground-truth labels arrive immediately after each prediction; production fraud labels arrive with chargeback or investigation delay.
* Single-node persistence: SQLite with WAL and BEGIN IMMEDIATE guarantees atomicity on a single host, not distributed multi-region bank deployments.
* Lightweight auth: Static SHA-256 hashed API keys model customer and employee RBAC for local testing and are not a substitute for OAuth2/JWT + mTLS in production.
