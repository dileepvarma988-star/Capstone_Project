import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mock_llm

RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
POL_DIR = ROOT / "data" / "policies"
OUT_DIR = ROOT / "outputs"

HEADERS = {
    "Authorization": "Bearer tataplay-local-token",
    "Content-Type": "application/json",
}
MODEL = "openai/gpt-4o-mini"
VALID_CATS = {"billing", "signal", "plan_change", "cancellation"}


def call_llm(messages: list[dict], max_tokens: int = 300, temperature: float = 0.0) -> str:
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    resp = mock_llm.post(mock_llm.URL, headers=HEADERS, json=payload, timeout=30)
    if resp.status_code == 429:
        resp = mock_llm.post(mock_llm.URL, headers=HEADERS, json=payload, timeout=30)
    if resp.status_code in (400, 401, 404):
        raise RuntimeError(f"LLM request failed with status {resp.status_code}: {resp.text}")
    if resp.status_code != 200:
        raise RuntimeError(f"Unexpected LLM status {resp.status_code}: {resp.text}")
    body = resp.json()
    return body["choices"][0]["message"]["content"].strip()


def run_ticket_classification(tickets_df: pd.DataFrame, few_shot_df: pd.DataFrame) -> pd.DataFrame:
    mock_llm.reset()
    shots = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}"
        for _, row in few_shot_df.iterrows()
    )
    system_msg = (
        "TICKET CLASSIFIER. Classify each customer support ticket into one of: "
        "billing, signal, plan_change, cancellation. Reply with only the label.\n\n"
        f"{shots}"
    )
    rows = []
    for _, row in tickets_df.iterrows():
        text = "" if pd.isna(row["text"]) else str(row["text"])
        pred = call_llm(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": text},
            ],
            max_tokens=20,
        )
        rows.append({
            "ticket_id": row["ticket_id"],
            "subscriber_id": row["subscriber_id"],
            "true_category": row["true_category"],
            "pred_category": pred,
            "is_match": int(pred.strip() == str(row["true_category"]).strip()),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "ticket_classification.csv", index=False)
    return out


def validate_extraction(raw_text: str) -> tuple[dict | None, str | None]:
    try:
        data = json.loads(raw_text)
    except Exception as exc:
        return None, f"Invalid JSON ({exc}). Return valid JSON only."
    if not isinstance(data, dict):
        return None, "Output must be a JSON object."
    cat = data.get("category")
    if cat not in VALID_CATS:
        return None, f"category '{cat}' must be one of {sorted(VALID_CATS)}."
    urg = data.get("urgency")
    if not isinstance(urg, int) or isinstance(urg, bool) or not (1 <= urg <= 5):
        return None, f"urgency '{urg}' must be an integer between 1 and 5."
    if not isinstance(data.get("wants_refund"), bool):
        return None, "wants_refund must be a boolean."
    return data, None


def run_ticket_extraction(tickets_df: pd.DataFrame) -> list[dict]:
    mock_llm.reset()
    system_msg = (
        "TICKET EXTRACTOR. Extract JSON with keys: "
        "subscriber_id (string or null), category (billing|signal|plan_change|cancellation), "
        "urgency (integer 1-5), wants_refund (boolean)."
    )
    records = []
    for _, row in tickets_df.iterrows():
        text = "" if pd.isna(row["text"]) else str(row["text"])
        if text.strip() in ("", "..."):
            records.append({
                "ticket_id": row["ticket_id"],
                "subscriber_id": row["subscriber_id"],
                "extracted": None,
                "status": "unreadable_ticket",
            })
            continue
        msgs = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": text},
        ]
        content = call_llm(msgs, max_tokens=150)
        parsed, err = validate_extraction(content)
        if err is not None:
            msgs.append({"role": "assistant", "content": content})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {err}"})
            content = call_llm(msgs, max_tokens=150)
            parsed, err = validate_extraction(content)
        records.append({
            "ticket_id": row["ticket_id"],
            "source_subscriber_id": row["subscriber_id"],
            "extracted": parsed,
            "raw_response": content,
            "validation_error": err,
        })
    out_path = OUT_DIR / "ticket_extractions.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return records


def load_policies() -> dict[str, str]:
    docs = {}
    for p in sorted(POL_DIR.glob("*.txt")):
        docs[p.name] = p.read_text(encoding="utf-8").strip()
    return docs


def retrieve_policy_context(question: str, policies: dict[str, str]) -> str:
    q_words = {w.strip(".,?!").lower() for w in question.split() if len(w.strip(".,?!")) > 2}
    scored = []
    for fname, text in policies.items():
        sents = [s.strip() for s in text.split(". ") if s.strip()]
        for s in sents:
            s_words = {w.strip(".,?!").lower() for w in s.split()}
            overlap = len(q_words & s_words)
            if overlap > 0:
                scored.append((overlap, fname, s if s.endswith(".") else s + "."))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return "\n".join(f"[{fn}] {txt}" for fn, txt in policies.items())
    return "\n".join(f"[{fn}] {sent}" for _, fn, sent in scored[:4])


def run_rag_eval(eval_df: pd.DataFrame, policies: dict[str, str]) -> pd.DataFrame:
    mock_llm.reset()
    system_msg = (
        "POLICY ASSISTANT. Answer using only the supplied context. "
        "If the context does not contain the answer, say you do not have enough information."
    )
    rows = []
    for _, row in eval_df.iterrows():
        q = str(row["question"])
        ctx = retrieve_policy_context(q, policies)
        prompt = f"CONTEXT:\n{ctx}\n\nQUESTION: {q}"
        ans = call_llm(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ],
            max_tokens=200,
        )
        expected_fact = "" if pd.isna(row["expected_fact"]) else str(row["expected_fact"]).strip()
        fact_hit = 1 if (expected_fact and expected_fact.lower() in ans.lower()) else 0
        rows.append({
            "question": q,
            "expected_file": "" if pd.isna(row["expected_file"]) else row["expected_file"],
            "expected_fact": expected_fact,
            "answer": ans,
            "fact_matched": fact_hit,
            "est_prompt_tokens": mock_llm.est_tokens(system_msg + " " + prompt),
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "rag_eval.csv", index=False)
    return out


def run_retention_briefs(priority_df: pd.DataFrame, subs_df: pd.DataFrame, rech_df: pd.DataFrame, policies: dict[str, str]) -> list[dict]:
    mock_llm.reset()
    system_msg = (
        "RETENTION BRIEF. Use only the provided subscriber facts and POLICY CONTEXT to return a JSON object "
        "with subscriber_id, risk_band, recommended_action, and policy_source."
    )
    r6 = rech_df[rech_df["recharge_date"] >= "2025-10-01"].copy()
    fail_6m = (
        r6[r6["status"] == "failed"]
        .groupby("subscriber_id", as_index=False)["recharge_id"]
        .count()
        .rename(columns={"recharge_id": "failed_recharges_6m"})
    )
    merged = (
        priority_df.merge(subs_df[["subscriber_id", "tenure_months", "monthly_recharge_inr", "auto_renew", "payment_mode"]], on="subscriber_id", how="left", suffixes=("", "_sub"))
        .merge(fail_6m, on="subscriber_id", how="left")
    )
    merged["failed_recharges_6m"] = merged["failed_recharges_6m"].fillna(0).astype(int)
    policy_ctx = "\n".join(f"[{fn}] {txt}" for fn, txt in policies.items())

    briefs = []
    for _, row in merged.head(15).iterrows():
        user_msg = (
            f"subscriber_id: {row['subscriber_id']}\n"
            f"risk_band: {row['risk_band']}\n"
            f"tenure_months: {int(row['tenure_months'])}\n"
            f"monthly_recharge_inr: {row['monthly_recharge_inr']}\n"
            f"failed_recharges_6m: {int(row['failed_recharges_6m'])}\n"
            f"POLICY CONTEXT:\n{policy_ctx}"
        )
        ans = call_llm(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=250,
        )
        try:
            parsed = json.loads(ans)
        except Exception:
            parsed = {"raw": ans}
        briefs.append({
            "subscriber_id": row["subscriber_id"],
            "segment_id": int(row["segment_id"]),
            "revenue_at_risk_inr": float(row["revenue_at_risk_inr"]),
            "brief": parsed,
        })

    out_path = OUT_DIR / "retention_briefs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for b in briefs:
            f.write(json.dumps(b) + "\n")
    return briefs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tickets = pd.read_csv(CLEAN_DIR / "tickets.csv")
    few_shot = pd.read_csv(RAW_DIR / "few_shot_examples.csv")
    policy_eval = pd.read_csv(RAW_DIR / "policy_eval.csv")
    priority = pd.read_csv(OUT_DIR / "retention_priority.csv")
    subs = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    rech = pd.read_csv(CLEAN_DIR / "recharges.csv")
    policies = load_policies()

    cls_df = run_ticket_classification(tickets, few_shot)
    ext_recs = run_ticket_extraction(tickets)
    rag_df = run_rag_eval(policy_eval, policies)
    brief_recs = run_retention_briefs(priority, subs, rech, policies)

    valid_ext = sum(1 for r in ext_recs if r.get("extracted") is not None)
    print(f"Ticket classification accuracy: {cls_df['is_match'].mean():.2%} ({cls_df['is_match'].sum()}/{len(cls_df)})")
    print(f"Ticket extractions valid JSON: {valid_ext}/{len(ext_recs)} -> {OUT_DIR / 'ticket_extractions.jsonl'}")
    print(f"RAG expected-fact matches: {rag_df['fact_matched'].sum()}/{len(rag_df)} -> {OUT_DIR / 'rag_eval.csv'}")
    print(f"Retention briefs generated: {len(brief_recs)} -> {OUT_DIR / 'retention_briefs.jsonl'}")


if __name__ == "__main__":
    main()
