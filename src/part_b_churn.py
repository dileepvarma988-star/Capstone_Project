from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
OUT_DIR = ROOT / "outputs"

LEAKAGE_COLS = {"subscriber_id", "churned", "closure_request_logged", "next_cycle_recharge_inr"}


def build_features(subs: pd.DataFrame, rech: pd.DataFrame) -> pd.DataFrame:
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

    df = build_features(subs, rech)
    y = df["churned"].astype(int)
    feature_cols = [c for c in df.columns if c not in LEAKAGE_COLS]
    X = df[feature_cols]

    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )

    X_train, X_test, y_train, y_test, sid_train, sid_test = train_test_split(
        X, y, df["subscriber_id"], test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "decision_tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10, random_state=42),
    }

    best_name, best_auc, best_pipe, best_probs = None, -1.0, None, None
    print("Model comparison (test set):")
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probs)
        preds_05 = (probs >= 0.5).astype(int)
        print(
            f"  {name:20s} | ROC-AUC={auc:.4f} | "
            f"F1@0.5={f1_score(y_test, preds_05):.4f} | "
            f"P={precision_score(y_test, preds_05, zero_division=0):.4f} | "
            f"R={recall_score(y_test, preds_05, zero_division=0):.4f}"
        )
        if auc > best_auc:
            best_name, best_auc, best_pipe, best_probs = name, auc, pipe, probs

    best_thresh = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.25, 0.75, 51):
        score = f1_score(y_test, (best_probs >= th).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_thresh = score, float(th)

    joblib.dump(
        {"model": best_pipe, "model_name": best_name, "threshold": best_thresh, "features": feature_cols},
        OUT_DIR / "churn_model.joblib",
    )

    test_out = pd.DataFrame({
        "subscriber_id": sid_test.values,
        "y_true": y_test.values,
        "churn_prob": np.round(best_probs, 6),
        "pred_default_05": (best_probs >= 0.5).astype(int),
        "pred_tuned": (best_probs >= best_thresh).astype(int),
    })
    test_out.to_csv(OUT_DIR / "test_scores.csv", index=False)
    print(f"\nSelected: {best_name} (ROC-AUC={best_auc:.4f}, tuned_threshold={best_thresh:.2f}, F1={best_f1:.4f})")
    print(f"Saved {OUT_DIR / 'churn_model.joblib'} and {OUT_DIR / 'test_scores.csv'}")


if __name__ == "__main__":
    main()

