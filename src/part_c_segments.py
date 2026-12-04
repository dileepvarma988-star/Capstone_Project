from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
OUT_DIR = ROOT / "outputs"

LEAKAGE_COLS = {"subscriber_id", "churned", "closure_request_logged", "next_cycle_recharge_inr"}


def build_subscriber_features(subs: pd.DataFrame, rech: pd.DataFrame) -> pd.DataFrame:
    r = rech.copy()
    r["is_failed"] = (r["status"] == "failed").astype(int)
    r["is_success"] = (r["status"] == "success").astype(int)
    r["success_amt"] = np.where(r["status"] == "success", r["amount_inr"], 0.0)

    agg = (
        r.groupby("subscriber_id", as_index=False)
        .agg(
            rech_txns=("recharge_id", "count"),
            rech_failed_cnt=("is_failed", "sum"),
            rech_success_cnt=("is_success", "sum"),
            rech_total_paid_inr=("success_amt", "sum"),
            last_recharge_date=("recharge_date", "max"),
        )
    )
    snap_dt = pd.Timestamp("2026-03-31")
    agg["days_since_last_recharge"] = (
        snap_dt - pd.to_datetime(agg["last_recharge_date"], errors="coerce")
    ).dt.days.fillna(999)
    agg["rech_fail_rate"] = np.where(
        agg["rech_txns"] > 0, agg["rech_failed_cnt"] / agg["rech_txns"], 0.0
    )
    agg = agg.drop(columns=["last_recharge_date"])

    df = subs.merge(agg, on="subscriber_id", how="left")
    for col in ["rech_txns", "rech_failed_cnt", "rech_success_cnt", "rech_total_paid_inr", "rech_fail_rate"]:
        df[col] = df[col].fillna(0.0)
    df["days_since_last_recharge"] = df["days_since_last_recharge"].fillna(999)
    df["age_model"] = df["age_clean"].fillna(df["age_clean"].median())
    df = df.drop(columns=["age", "age_clean"], errors="ignore")
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subs = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    rech = pd.read_csv(CLEAN_DIR / "recharges.csv")
    plans = pd.read_csv(CLEAN_DIR / "plans.csv")

    bundle = joblib.load(OUT_DIR / "churn_model.joblib")
    model = bundle["model"]
    feature_cols = bundle["features"]
    threshold = float(bundle.get("threshold", 0.30))

    df = build_subscriber_features(subs, rech).merge(
        plans[["plan_id", "plan_name", "hd_included", "channel_count"]],
        on="plan_id",
        how="left",
    )

    df["churn_prob"] = model.predict_proba(df[feature_cols])[:, 1]
    df["risk_band"] = np.where(
        df["churn_prob"] >= max(0.50, threshold),
        "High",
        np.where(df["churn_prob"] >= threshold, "Medium", "Low"),
    )
    df["revenue_at_risk_inr"] = np.round(df["monthly_recharge_inr"] * df["churn_prob"], 2)

    cluster_cols = [
        "tenure_months",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "support_calls_90d",
        "rech_failed_cnt",
        "days_since_last_recharge",
    ]
    scaler = StandardScaler()
    X_cluster = scaler.fit_transform(df[cluster_cols].fillna(0.0))

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["segment_id"] = kmeans.fit_predict(X_cluster)

    seg_summary = (
        df.groupby("segment_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_tenure_months=("tenure_months", "mean"),
            avg_monthly_inr=("monthly_recharge_inr", "mean"),
            avg_weekly_hours=("hours_watched_per_week", "mean"),
            avg_support_calls=("support_calls_90d", "mean"),
            avg_failed_recharges=("rech_failed_cnt", "mean"),
            avg_churn_prob=("churn_prob", "mean"),
            total_revenue_at_risk_inr=("revenue_at_risk_inr", "sum"),
        )
        .sort_values("total_revenue_at_risk_inr", ascending=False)
    )
    for col in seg_summary.select_dtypes(include=[np.floating]).columns:
        seg_summary[col] = np.round(seg_summary[col], 2)

    seg_summary.to_csv(OUT_DIR / "segments.csv", index=False)

    priority_cols = [
        "subscriber_id",
        "city",
        "plan_id",
        "plan_name",
        "tenure_months",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "support_calls_90d",
        "rech_failed_cnt",
        "segment_id",
        "churn_prob",
        "risk_band",
        "revenue_at_risk_inr",
    ]
    top15 = (
        df.sort_values(["revenue_at_risk_inr", "churn_prob"], ascending=[False, False])
        .head(15)[priority_cols]
        .copy()
    )
    top15["churn_prob"] = np.round(top15["churn_prob"], 4)
    top15.to_csv(OUT_DIR / "retention_priority.csv", index=False)

    print("Segment summary (sorted by revenue at risk):")
    print(seg_summary.to_string(index=False))
    print("\nTop 15 retention priority subscribers:")
    print(top15[["subscriber_id", "segment_id", "monthly_recharge_inr", "churn_prob", "risk_band", "revenue_at_risk_inr"]].to_string(index=False))
    print(f"\nSaved {OUT_DIR / 'segments.csv'} and {OUT_DIR / 'retention_priority.csv'}")


if __name__ == "__main__":
    main()
