
import pandas as pd


def build_features(subscribers, recharges):
    """
    Build historical recharge features for each subscriber.

    Observation window: 2025-10-01 to 2026-03-31.

    Features:
    - n_success_6m
    - n_failed_6m
    - recency_days
    """

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    recharges = recharges[
        recharges["recharge_date"].between(
            "2025-10-01", "2026-03-31"
        )
    ].copy()

    recharges["status"] = (
        recharges["status"].astype(str).str.strip().str.lower()
    )

    successful = recharges[
        recharges["status"] == "success"
    ]

    success_features = (
        successful.groupby("subscriber_id")
        .agg(
            n_success_6m=("recharge_id", "count"),
            last_success_date=("recharge_date", "max")
        )
        .reset_index()
    )

    failed = recharges[
        recharges["status"] == "failed"
    ]

    failed_features = (
        failed.groupby("subscriber_id")
        .agg(n_failed_6m=("recharge_id", "count"))
        .reset_index()
    )

    result = subscribers.merge(
        success_features,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    result = result.merge(
        failed_features,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    result["n_success_6m"] = (
        result["n_success_6m"].fillna(0).astype(int)
    )

    result["n_failed_6m"] = (
        result["n_failed_6m"].fillna(0).astype(int)
    )

    result["recency_days"] = (
        pd.Timestamp("2026-03-31")
        - result["last_success_date"]
    ).dt.days

    result = result.drop(columns=["last_success_date"])

    return result
