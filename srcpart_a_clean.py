from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"

CITY_MAP = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

AUTO_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def clean_subscribers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    df["city"] = (
        df["city"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(CITY_MAP)
        .fillna(df["city"].astype(str).str.strip().str.title())
    )
    df["auto_renew"] = (
        df["auto_renew"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(AUTO_MAP)
        .fillna("No")
    )
    df["payment_mode"] = (
        df["payment_mode"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace({"": "Unknown"})
    )
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["age_clean"] = df["age"].where((df["age"] >= 18) & (df["age"] <= 100))
    return df


def clean_recharges(df: pd.DataFrame, valid_subscriber_ids: set[str]) -> pd.DataFrame:
    df = df.drop_duplicates().copy()
    df["amount_inr"] = (
        df["amount_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.strip()
    )
    df["amount_inr"] = pd.to_numeric(df["amount_inr"], errors="coerce")
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df["recharge_date"] = pd.to_datetime(df["recharge_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["is_known_subscriber"] = df["subscriber_id"].isin(valid_subscriber_ids)
    return df


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    plans = pd.read_csv(RAW_DIR / "plans.csv")
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    subs_raw = pd.read_csv(RAW_DIR / "subscribers.csv")
    rech_raw = pd.read_csv(RAW_DIR / "recharges.csv")

    subs_clean = clean_subscribers(subs_raw)
    valid_sids = set(subs_clean["subscriber_id"])
    rech_clean = clean_recharges(rech_raw, valid_sids)

    plans.to_csv(CLEAN_DIR / "plans.csv", index=False)
    subs_clean.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    rech_clean.to_csv(CLEAN_DIR / "recharges.csv", index=False)
    tickets.to_csv(CLEAN_DIR / "tickets.csv", index=False)

    with sqlite3.connect(DB_PATH) as conn:
        plans.to_sql("plans", conn, if_exists="replace", index=False)
        subs_clean.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech_clean.to_sql("recharges", conn, if_exists="replace", index=False)
        tickets.to_sql("tickets", conn, if_exists="replace", index=False)

    print(
        f"Cleaned -> subscribers={len(subs_clean)} (from {len(subs_raw)}), "
        f"recharges={len(rech_clean)} (from {len(rech_raw)}), "
        f"orphan_recharges={(~rech_clean['is_known_subscriber']).sum()}, "
        f"invalid_or_missing_ages={subs_clean['age_clean'].isna().sum()}"
    )
    print(f"Saved clean CSVs to {CLEAN_DIR} and SQLite DB to {DB_PATH}")


if __name__ == "__main__":
    main()