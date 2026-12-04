# Tata Play Subscriber Retention & Support Copilot

## Overview
End-to-end subscriber analytics, churn prediction, K-Means segmentation, and LLM retention/support copilot built around synthetic data through the 2026-03-31 observation window and April 2026 churn target. generate_data.py and mock_llm.py remain unmodified at the repository root.

## Reproduce
1. Create and activate a virtual environment:
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
2. Install dependencies:
   pip install -r requirements.txt
3. Generate raw data and policy files:
   python generate_data.py
4. Run Part A (cleaning and SQLite load):
   python src\part_a_clean.py
5. Run Part B (churn modeling and threshold tuning):
   python src\part_b_churn.py
6. Run Part C (K-Means segmentation and retention priority):
   python src\part_c_segments.py
7. Run Part D (ticket classification, JSON extraction, RAG eval, and retention briefs):
   python src\part_d_copilot.py

## Part A
- Deduplicated subscribers.csv (2415 -> 2400 rows) and recharges.csv (13055 -> 12995 rows), normalized city names and auto_renew values, converted amount_inr to numeric, and flagged 10 orphan recharge rows and 104 missing/invalid ages.
- Saved cleaned CSVs to data/clean/, loaded tables into data/tataplay.db, and ran validation checks in sql/queries.sql (21.42% churn rate across 2400 subscribers).

## Part B
- Engineered subscriber and recharge features while excluding leakage columns (closure_request_logged and next_cycle_recharge_inr).
- Compared Logistic Regression (ROC-AUC=0.8624, F1@0.5=0.5746), Decision Tree (ROC-AUC=0.7973, F1@0.5=0.5078), and Random Forest (ROC-AUC=0.8664, F1@0.5=0.4503).
- Selected Random Forest (ROC-AUC=0.8664), tuned threshold to 0.30 (F1=0.6341), and saved outputs/churn_model.joblib and outputs/test_scores.csv.

## Part C
- Clustered subscribers into 4 K-Means segments (outputs/segments.csv), with Segment 1 having the highest revenue at risk (106,224.70 INR across 536 subscribers).
- Ranked subscribers by revenue_at_risk_inr and churn_prob to produce the top 15 retention priority list in outputs/retention_priority.csv.

## Part D
- Integrated mock_llm.py (reset(), post(), est_tokens()) with Authorization checks, 429 retry handling, and status handling (400, 401, 404).
- Produced outputs/ticket_classification.csv (96.67% accuracy, 145/150), outputs/ticket_extractions.jsonl (146/150 valid JSON), outputs/rag_eval.csv (9/16 expected-fact matches), and outputs/retention_briefs.jsonl (15 briefs).

## Limitations and Next Steps
- Uses synthetic data and deterministic mock_llm.py responses; swap in a live LLM endpoint/key if deploying beyond local simulation.
- Expand retrieval scoring in src/part_d_copilot.py and add automated tests for each pipeline stage.
