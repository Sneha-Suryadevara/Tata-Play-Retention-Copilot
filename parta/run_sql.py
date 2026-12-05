
import sqlite3
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"


def load_queries(path):
    """Read SQL file and split its four queries by semicolon."""
    content = path.read_text(encoding="utf-8")
    return [
        query.strip()
        for query in content.split(";")
        if query.strip()
    ]


def execute_queries():
    """Execute all Part A SQL queries and display their results."""

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    if not SQL_PATH.exists():
        raise FileNotFoundError(f"SQL file not found: {SQL_PATH}")

    queries = load_queries(SQL_PATH)

    if len(queries) != 4:
        raise ValueError(
            f"Expected 4 SQL queries, found {len(queries)}"
        )

    with sqlite3.connect(DB_PATH) as connection:

        for index, query in enumerate(queries, start=1):

            print("\n" + "=" * 80)
            print(f"QUERY {index}")
            print("=" * 80)

            result = pd.read_sql_query(query, connection)

            print("Rows returned:", len(result))
            print(result.to_string(index=False))

            if index == 1:
                print("\nQ1 validation:")
                print(
                    "Total successful recharge revenue:",
                    round(result["total_revenue_inr"].sum(), 2)
                )

                print(
                    "Plan count:",
                    len(result)
                )

            elif index == 2:
                print("\nQ2 validation:")
                print("Subscribers without successful recharges:", len(result))

                print(
                    "Tenure 0 count:",
                    (result["tenure_months"] == 0).sum()
                )

            elif index == 3:
                print("\nQ3 validation:")

                first_rank_counts = (
                    result[result["spending_rank"] == 1]
                    .groupby("city")
                    .size()
                )

                first_row_counts = (
                    result[result["spending_row_number"] == 1]
                    .groupby("city")
                    .size()
                )

                print("Subscribers tied at rank 1 by city:")
                print(first_rank_counts.to_string())

                print("\nExactly one row number 1 per city:")
                print(first_row_counts.to_string())

                kolkata = result[
                    result["city"] == "Kolkata"
                ].head(4)

                print("\nKolkata top four:")
                print(kolkata.to_string(index=False))

            elif index == 4:
                print("\nQ4 validation:")
                if not result.empty:
                    print(
                        "Final running total:",
                        result["running_total_inr"].iloc[-1]
                    )


def validate_groupby():
    """Independently validate Q1 using pandas groupby."""

    print("\n" + "=" * 80)
    print("INDEPENDENT Q1 VALIDATION USING PANDAS GROUPBY")
    print("=" * 80)

    with sqlite3.connect(DB_PATH) as connection:

        subscribers = pd.read_sql_query(
            "SELECT subscriber_id, plan_id FROM subscribers",
            connection
        )

        recharges = pd.read_sql_query(
            """
            SELECT subscriber_id, amount_inr, status
            FROM recharges
            WHERE LOWER(status) = 'success'
            """,
            connection
        )

        plans = pd.read_sql_query(
            "SELECT plan_id, plan_name FROM plans",
            connection
        )

    merged = (
        recharges
        .merge(subscribers, on="subscriber_id", how="inner")
        .merge(plans, on="plan_id", how="inner")
    )

    grouped = (
        merged.groupby(["plan_id", "plan_name"])
        .agg(
            total_revenue_inr=("amount_inr", "sum"),
            average_recharge_inr=("amount_inr", "mean"),
            successful_recharge_count=("amount_inr", "count")
        )
        .reset_index()
    )

    grouped["average_recharge_inr"] = (
        grouped["average_recharge_inr"].round(2)
    )

    grouped = grouped.sort_values(
        "total_revenue_inr",
        ascending=False
    )

    print(grouped.to_string(index=False))


if __name__ == "__main__":
    execute_queries()
    validate_groupby()

    print("\nPart A SQL execution completed.")
