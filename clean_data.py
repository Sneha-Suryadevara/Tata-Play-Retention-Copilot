
import sqlite3
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
DB_PATH = BASE_DIR / "data" / "tataplay.db"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPER: RAW DATA AUDIT
# ============================================================

def audit_dataframe(df, filename):
    """Print shape, data types, missing counts and percentages."""

    print("\n" + "=" * 75)
    print(f"RAW DATA AUDIT: {filename}")
    print("=" * 75)

    print("\nShape:", df.shape)

    print("\nData types:")
    print(df.dtypes.to_string())

    audit = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": (
            df.isna().sum() / len(df) * 100
        ).round(2)
    })

    print("\nMissing values:")
    print(audit.to_string())


# ============================================================
# PART A1: LOAD RAW DATA
# ============================================================

print("\nLoading raw datasets...")

subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")
plans = pd.read_csv(RAW_DIR / "plans.csv")


# ============================================================
# PART A2: AUDIT RAW DATA
# ============================================================

audit_dataframe(subscribers, "subscribers.csv")
audit_dataframe(recharges, "recharges.csv")
audit_dataframe(plans, "plans.csv")


# ============================================================
# PART A3: SUBSCRIBER DATA AUDIT
# ============================================================

print("\n" + "=" * 75)
print("SUBSCRIBER AUDIT DETAILS")
print("=" * 75)

print("Original subscriber rows:", len(subscribers))

subscriber_duplicates = subscribers.duplicated().sum()

print("Exact duplicate rows:", subscriber_duplicates)

print(
    "Distinct subscriber IDs:",
    subscribers["subscriber_id"].nunique()
)

print("\nRaw city spellings:")
print(subscribers["city"].value_counts(dropna=False).to_string())

print("\nRaw auto_renew spellings:")
print(
    subscribers["auto_renew"]
    .value_counts(dropna=False)
    .to_string()
)

age_numeric = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

invalid_age_count = (
    age_numeric.notna()
    & ~age_numeric.between(10, 100)
).sum()

print("\nAge outside 10-100:", invalid_age_count)


# ============================================================
# PART A4: CLEAN SUBSCRIBERS
# ============================================================

print("\nCleaning subscribers...")

# Remove exact duplicate rows
subscribers_clean = subscribers.drop_duplicates().copy()

# Normalize city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune"
}

city_normalized = (
    subscribers_clean["city"]
    .astype("string")
    .str.strip()
    .str.lower()
)

subscribers_clean["city"] = city_normalized.map(city_mapping)

# Normalize auto_renew to Yes / No
auto_renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",
    "1": "Yes",
    "no": "No",
    "n": "No",
    "false": "No",
    "0": "No"
}

auto_normalized = (
    subscribers_clean["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
)

subscribers_clean["auto_renew"] = auto_normalized.map(
    auto_renew_mapping
)

# Convert age to numeric
subscribers_clean["age"] = pd.to_numeric(
    subscribers_clean["age"],
    errors="coerce"
)

# Invalid ages become missing
invalid_age_mask = ~subscribers_clean["age"].between(
    10, 100
)

subscribers_clean.loc[
    invalid_age_mask, "age"
] = np.nan

# Keep missing values; do not impute in Part A
subscribers_clean["next_cycle_recharge_inr"] = pd.to_numeric(
    subscribers_clean["next_cycle_recharge_inr"],
    errors="coerce"
)

# Save cleaned subscribers
subscribers_clean.to_csv(
    CLEAN_DIR / "subscribers.csv",
    index=False
)

print("\nSubscriber cleaning results:")
print("Rows after cleaning:", len(subscribers_clean))
print("Distinct subscriber IDs:",
      subscribers_clean["subscriber_id"].nunique())

print("\nClean city counts:")
print(subscribers_clean["city"].value_counts().to_string())

print("\nClean auto_renew counts:")
print(
    subscribers_clean["auto_renew"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nMissing age:", subscribers_clean["age"].isna().sum())
print(
    "Missing payment_mode:",
    subscribers_clean["payment_mode"].isna().sum()
)

print(
    "Missing next_cycle_recharge_inr:",
    subscribers_clean["next_cycle_recharge_inr"].isna().sum()
)

print(
    "Churn distribution:\n",
    subscribers_clean["churned"].value_counts().to_string()
)

print(
    "Churn percentage:",
    round(subscribers_clean["churned"].mean() * 100, 2),
    "%"
)


# ============================================================
# PART A5: RECHARGE DATA AUDIT
# ============================================================

print("\n" + "=" * 75)
print("RECHARGE AUDIT DETAILS")
print("=" * 75)

print("Original recharge rows:", len(recharges))

recharge_duplicates = recharges.duplicated().sum()

print("Exact duplicate rows:", recharge_duplicates)

print(
    "Distinct recharge IDs:",
    recharges["recharge_id"].nunique()
)

print("\nRaw recharge status spellings:")
print(recharges["status"].value_counts(dropna=False).to_string())

raw_amount_numeric = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

print(
    "\nAmount values that cannot be parsed as numbers:",
    raw_amount_numeric.isna().sum()
)


# ============================================================
# PART A6: REMOVE RECHARGE DUPLICATES
# ============================================================

print("\nCleaning recharges...")

recharges_clean = recharges.drop_duplicates().copy()

print("Rows after removing duplicates:", len(recharges_clean))


# ============================================================
# PART A7: REMOVE UNMATCHED SUBSCRIBERS
# ============================================================

valid_subscriber_ids = set(
    subscribers_clean["subscriber_id"].dropna()
)

unmatched_mask = ~recharges_clean["subscriber_id"].isin(
    valid_subscriber_ids
)

unmatched_recharges = recharges_clean.loc[
    unmatched_mask
].copy()

print("Unmatched recharge rows:", len(unmatched_recharges))

recharges_clean = recharges_clean.loc[
    ~unmatched_mask
].copy()


# ============================================================
# PART A8: CLEAN RECHARGE AMOUNTS
# ============================================================

# Convert amounts to numeric.
# Values that cannot be parsed become NaN.
recharges_clean["amount_inr"] = pd.to_numeric(
    recharges_clean["amount_inr"],
    errors="coerce"
)

# Build subscriber-to-monthly-recharge lookup.
monthly_recharge_lookup = subscribers_clean.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

# Identify invalid recharge amounts.
invalid_amount_mask = recharges_clean["amount_inr"].isna()

invalid_amount_count = invalid_amount_mask.sum()

# Replace unparseable amounts with the subscriber's
# monthly_recharge_inr.
recharges_clean.loc[
    invalid_amount_mask, "amount_inr"
] = recharges_clean.loc[
    invalid_amount_mask, "subscriber_id"
].map(monthly_recharge_lookup)

print(
    "Unparseable recharge amounts replaced:",
    invalid_amount_count
)


# ============================================================
# PART A9: NORMALIZE RECHARGE STATUS
# ============================================================

recharges_clean["status"] = (
    recharges_clean["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)


# ============================================================
# PART A10: PARSE RECHARGE DATE
# ============================================================

recharges_clean["recharge_date"] = pd.to_datetime(
    recharges_clean["recharge_date"],
    errors="coerce"
)

invalid_dates = recharges_clean["recharge_date"].isna().sum()

print("Invalid recharge dates:", invalid_dates)


# ============================================================
# PART A11: SAVE CLEAN RECHARGES
# ============================================================

recharges_clean.to_csv(
    CLEAN_DIR / "recharges.csv",
    index=False,
    date_format="%Y-%m-%d"
)

print("\nRecharge cleaning results:")
print("Final recharge rows:", len(recharges_clean))
print(
    "Distinct recharge IDs:",
    recharges_clean["recharge_id"].nunique()
)

print("\nClean recharge status counts:")
print(recharges_clean["status"].value_counts().to_string())

successful_recharges = recharges_clean[
    recharges_clean["status"] == "success"
]

print(
    "\nSuccessful recharge revenue (INR):",
    round(successful_recharges["amount_inr"].sum(), 2)
)

print(
    "Successful recharge count:",
    len(successful_recharges)
)


# ============================================================
# PART A12: COPY PLANS WITHOUT MODIFICATION
# ============================================================

shutil.copy2(
    RAW_DIR / "plans.csv",
    CLEAN_DIR / "plans.csv"
)

print("\nPlans file copied unchanged.")


# ============================================================
# PART A13: CREATE SQLITE DATABASE
# ============================================================

print("\nCreating SQLite database...")

if DB_PATH.exists():
    DB_PATH.unlink()

# Load the saved clean CSV files for database insertion.
db_subscribers = pd.read_csv(
    CLEAN_DIR / "subscribers.csv"
)

db_recharges = pd.read_csv(
    CLEAN_DIR / "recharges.csv",
    parse_dates=["recharge_date"]
)

db_plans = pd.read_csv(
    CLEAN_DIR / "plans.csv"
)

with sqlite3.connect(DB_PATH) as connection:

    db_subscribers.to_sql(
        "subscribers",
        connection,
        if_exists="replace",
        index=False
    )

    db_recharges.to_sql(
        "recharges",
        connection,
        if_exists="replace",
        index=False
    )

    db_plans.to_sql(
        "plans",
        connection,
        if_exists="replace",
        index=False
    )

    # Verify tables and row counts
    tables = pd.read_sql_query(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name
        """,
        connection
    )

    print("\nSQLite tables:")
    print(tables.to_string(index=False))

    for table_name in ["subscribers", "recharges", "plans"]:
        count = pd.read_sql_query(
            f"SELECT COUNT(*) AS row_count FROM {table_name}",
            connection
        ).iloc[0]["row_count"]

        print(f"{table_name}: {count} rows")


# ============================================================
# PART A14: FINAL VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("PART A CLEANING COMPLETED")
print("=" * 75)

print("\nGenerated files:")

for path in [
    CLEAN_DIR / "subscribers.csv",
    CLEAN_DIR / "recharges.csv",
    CLEAN_DIR / "plans.csv",
    DB_PATH
]:
    print(f"{path.relative_to(BASE_DIR)} : {path.stat().st_size:,} bytes")

print("\nFinal validation:")

assert len(subscribers_clean) == 2400, (
    f"Expected 2400 subscribers, got {len(subscribers_clean)}"
)

assert len(recharges_clean) == 12985, (
    f"Expected 12985 recharges, got {len(recharges_clean)}"
)

assert subscribers_clean["subscriber_id"].nunique() == 2400

assert recharges_clean["recharge_id"].nunique() == 12985

assert set(recharges_clean["subscriber_id"]).issubset(
    valid_subscriber_ids
)

assert set(recharges_clean["status"].dropna().unique()).issubset(
    {"success", "failed", "pending"}
)

print("Subscriber row count: PASS")
print("Recharge row count: PASS")
print("Unique IDs: PASS")
print("Recharge subscriber references: PASS")
print("Recharge status normalization: PASS")

print("\nPart A script finished successfully.")
