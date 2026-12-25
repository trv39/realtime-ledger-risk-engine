# Verified Metrics and Experimental Results

All numbers below were measured directly during Kaggle CPU runs and local Apple Silicon (macOS arm64) verification.

## 1. Dataset Audit and Chronological Split (PaySim)

* Raw dataset: 6,362,620 rows, 11 columns, 0 nulls, 0 empty strings, 0 exact duplicate rows, steps 1 to 743 (strictly monotonic; 1 step = 1 hour).
* Overall fraud rate: 8,213 / 6,362,620 (0.1291%).
* Fraud concentration by type: TRANSFER (4,097 / 532,909, 0.7688%) and CASH_OUT (4,116 / 2,237,500, 0.1840%). CASH_IN, DEBIT, and PAYMENT contain 0 frauds.
* Leakage audit: `exact_drain_to_zero_rate` is 97.7% for fraud vs 0.0% for non-fraud; `newbalanceOrig_is_zero_rate` is 98.05% for fraud vs 56.68% for non-fraud. Post-execution columns (`newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`) and account IDs (`nameOrig`, `nameDest`) were excluded.
* Filtered dataset (`TRANSFER` + `CASH_OUT`): 2,770,409 rows, 0 duplicates removed.
* Chronological train split (steps 1 to 322): 1,938,484 rows, 3,633 frauds (0.1874% fraud rate).
* Chronological test split (steps 323 to 743): 831,925 rows, 4,580 frauds (0.5505% fraud rate).
* Exact train/test key overlap: 0.

## 2. Offline Batch vs Online Streaming Benchmark (831,925 Test Rows, Kaggle CPU)

| Model | Mode | ROC-AUC | PR-AUC | Recall @ 1% FPR | Latency / Throughput |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Logistic Regression (`class_weight="balanced"`) | Offline Batch | 0.968157 | 0.410484 | 0.526856 | 7.72s train; 0.4377 ms p50 |
| XGBoost Hist (`scale_pos_weight=532.58`) | Offline Batch | 0.999946 | 0.990959 | 0.999782 | 18.62s train; 0.2872 ms p50 |
| River HoeffdingTree (100k warmup, `w=50`) | Online Stream | 0.986713 | 0.740539 | 0.943231 | 72,074.57 ev/s; 0.0016 ms predict p50 |
| River HoeffdingAdaptiveTree + ADWIN (`w=50`) | Online Stream | 0.967191 | 0.316052 | 0.882969 | 6,880.01 ev/s; 0.0190 ms predict p50 |

* XGBoost validation-calibrated operating point (`threshold=0.001235` calibrated on chronological training tail, zero test leakage): Test Recall `0.999782`, Test FPR `0.009164`, Test Precision `0.376532`.
* Portable artifact verification: `models/xgb_paysim.ubj` size `586.61 KB`, reload `max_abs_diff = 0.0`.

## 3. Concept-Drift Stress Test (120,000 Events, Abrupt Shift at Event 40,000)

Scenario: Attackers shift abruptly at event 40,000 from draining 100% of `oldbalanceOrg` to draining 35% to 75%.

* Phase 1 Pre-Drift (40,000 rows, 30 frauds): Frozen XGBoost ROC-AUC `0.999878`, PR-AUC `0.904473`, Recall@1%FPR `1.0`. Online HAT ROC-AUC `0.784422`, PR-AUC `0.008328`, Recall@1%FPR `0.0`.
* Phase 2 Post-Drift Early (20,000 rows, 24 frauds): Frozen XGBoost ROC-AUC `0.753732`, PR-AUC `0.045257`, Recall@1%FPR `0.083333`. Online HAT ROC-AUC `0.910156`, PR-AUC `0.067600`, Recall@1%FPR `0.541667`. First post-drift ADWIN alert at index `41,247` (1,247 events after shift).
* Phase 2 Post-Drift Late (60,000 rows, 38 frauds): Frozen XGBoost ROC-AUC `0.737418`, PR-AUC `0.041428`, Recall@1%FPR `0.184211`. Online HAT ROC-AUC `0.943910`, PR-AUC `0.120400`, Recall@1%FPR `0.631579`.

## 4. Delayed-Label Benchmarks (0h, 24h, and 72h Chargeback Delay)

In PaySim, `1 step = 1 hour`. Labels are held in a FIFO queue until `current_step >= event_step + delay_hours`.

### Stationary Stream (831,925 Test Events, River HoeffdingTree)

| Label Delay | ROC-AUC | PR-AUC | Recall @ 1% FPR | Labels Learned | Throughput |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 0h (Immediate) | 0.986713 | 0.740539 | 0.943231 | 831,925 | 159,127.31 ev/s |
| 24h Delay | 0.983651 | 0.608966 | 0.936681 | 831,643 | 119,485.40 ev/s |
| 72h Delay | 0.974737 | 0.355927 | 0.920742 | 803,221 | 122,464.96 ev/s |

### Multi-Day Concept Drift Under Label Delay (Tail 160,000 Events, Steps 406–743, 337 Hours)

Shift injected at index 40,000 (`step=517`). Pre-drift: 40k rows (1,172 frauds); Post-drift early: 40k rows (486 frauds); Post-drift late: 80k rows (1,984 frauds).

| Model | Phase 1 Pre-Drift ROC-AUC | Phase 2 Early ROC-AUC | Phase 2 Late ROC-AUC | First Post-Drift Alert |
| :--- | :---: | :---: | :---: | :--- |
| Frozen XGBoost | 0.999936 | 0.831406 | 0.821197 | None (static) |
| Online HAT (0h delay) | 0.940405 | 0.917969 | 0.925146 | Event 40,351 (351 ev / 0h) |
| Online HAT (24h delay) | 0.866495 | 0.575824 | 0.830099 | Event 56,593 (16,593 ev / 10h) |
| Online HAT (72h delay) | 0.823773 | 0.774206 | 0.787477 | Event 42,006 (2,006 ev / 3h) |

* At `24h` delay, ingesting stale pre-drift labels initially pulls early ROC-AUC down to `0.575824` before recovering to `0.830099` late. At `72h` delay, recovery concentrates in the final 30,000 events (rolling 10k-window ROC-AUC climbs to `0.897`–`0.933` and PR-AUC to `0.364`–`0.581`).
* **Calibration note:** Over the high-fraud tail (~2.5% fraud rate), `pos_weight=50.0` causes Naive Bayes Adaptive leaves to saturate predicted probability at `1.0` for >1% of legitimate transactions, pushing aggregate `recall_at_1pct_fpr` to `0.0` even when rolling 10k windows reach `39%`–`56%`. Dynamic probability calibration or lower positive weighting is needed when targeting a strict 1% FPR under severe base-rate shift.

## 5. Local macOS arm64 Verification (v3 Hardened)

* Portable `.ubj` load check (200 sample test rows: 100 fraud, 100 legit): 101 flagged, 100/100 frauds caught, 200 live River updates, mean scoring latency `0.0329 ms`.
* End-to-end 50-event API replay (`scripts/replay_sample_stream.py --limit 50`): 39 settled directly, 11 flagged (10/10 frauds rejected, 1 legit approved), 11 live River updates, exact penny reconciliation (`5,264,418,927` cents, `balance_reconciled: true`).
* Automated offline `pytest` suite (ledger invariants, 6-thread concurrent overdraft test, idempotency replay/conflict checks, double-entry journal reconciliation, post-settlement dispute false-negative feedback, deterministic SQLite startup replay, RBAC, ADWIN auto-fallback & reset, feature parity, leakage checks): `14 passed in 1.30s`.

## 6. Honest Limitations

* **Simulator artifacts:** Even after removing post-execution balance columns, PaySim fraud still predominantly drains 100% of `oldbalanceOrg`, inflating stationary XGBoost ROC-AUC (`0.999946`) relative to real-world banking data. The partial-drain concept-drift stress test exposes this fragility directly.
* **Sparse sender history:** Across the 2.77M-row chronological split, only 744 `nameOrig` accounts repeat, making per-sender velocity features largely uninformative on PaySim compared to real payment networks.
* **Single-node persistence & static auth:** SQLite WAL + `BEGIN IMMEDIATE` guarantees single-host atomicity and SHA-256 API keys enforce RBAC locally, rather than distributed multi-region banking infrastructure with OAuth2/mTLS.
