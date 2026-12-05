import json
import sqlite3
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import joblib

from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from llm_client import call_llm
from features import build_features
from rag_policy_assistant import load_policies, PolicyRetriever, make_context


DB_PATH = "data/tataplay.db"
PRIORITY_PATH = "outputs/retention_priority.csv"
SEGMENTS_PATH = "outputs/segments.csv"
MODEL_PATH = "outputs/churn_model.joblib"
OUTPUT_PATH = "outputs/retention_briefs.jsonl"

POLICY_SOURCE = "retention_offers_policy.txt"


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def expected_action(risk_band, tenure_months, failed_recharges):
    if risk_band == "High" and failed_recharges >= 3:
        return (
            "Offer an auto-renew setup call and a 7 day grace extension."
        )
    elif risk_band == "High" and tenure_months >= 12:
        return (
            "Offer a loyalty discount of 15 percent on the next three recharges."
        )
    elif risk_band == "High":
        return "Offer a free add-on pack for 2 months."
    else:
        return "No retention offer applies; keep monitoring the account."


def load_project_data():
    connection = sqlite3.connect(DB_PATH)

    try:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers", connection
        )
        recharges = pd.read_sql_query(
            "SELECT * FROM recharges", connection
        )
    finally:
        connection.close()

    # Convert SQL NULL values to pandas NaN.
    subscribers = subscribers.replace({None: np.nan})
    recharges = recharges.replace({None: np.nan})

    # Use the same feature-building function as Part B.
    features = build_features(subscribers, recharges)

    priority = pd.read_csv(PRIORITY_PATH)
    segments = pd.read_csv(SEGMENTS_PATH)

    priority["subscriber_id"] = priority["subscriber_id"].astype(str)
    segments["subscriber_id"] = segments["subscriber_id"].astype(str)
    features["subscriber_id"] = features["subscriber_id"].astype(str)

    data = priority.merge(
        features,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    data = data.drop(columns=["segment_name"], errors="ignore")

    data = data.merge(
        segments[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    if len(data) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, found {len(data)}."
        )

    if data["segment_name"].isna().any():
        raise ValueError("A priority subscriber has no segment.")

    return data


def calculate_risk(probability):
    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    return "Low"


def make_brief_messages(
    subscriber_id,
    risk_band,
    tenure_months,
    failed_recharges,
    segment,
    context,
    parser
):
    system_message = (
        "RETENTION BRIEF\n"
        "Create a retention brief using only the supplied policy context.\n"
        "Follow the applicable retention policy rule exactly.\n"
        "Return valid JSON only.\n"
        + parser.get_format_instructions()
    )

    user_message = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {int(tenure_months)}\n"
        f"failed_recharges_6m: {int(failed_recharges)}\n"
        f"segment: {segment}\n\n"
        f"POLICY CONTEXT:\n{context}"
    )

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]


def build_brief(
    row,
    model,
    required_features,
    retriever,
    parser
):
    subscriber_id = str(row["subscriber_id"])

    tenure_months = int(row["tenure_months"])
    failed_recharges = int(row["n_failed_6m"])

    # Re-score this subscriber with the saved Part B model.
    feature_row = pd.DataFrame([row[required_features].to_dict()])
    probability = float(model.predict_proba(feature_row)[0, 1])

    original_probability = float(row["churn_probability"])

    # Assignment requires a four-decimal probability match.
    if round(probability, 4) != round(original_probability, 4):
        raise AssertionError(
            f"{subscriber_id}: probability mismatch. "
            f"Saved CSV={original_probability:.4f}, "
            f"rescored={probability:.4f}"
        )

    risk_band = calculate_risk(probability)
    segment = str(row["segment_name"])

    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    retrieved = retriever.retrieve(query, k=3)
    context = make_context(retrieved)

    messages = make_brief_messages(
        subscriber_id,
        risk_band,
        tenure_months,
        failed_recharges,
        segment,
        context,
        parser
    )

    # Initial attempt and up to two validation retries.
    brief = None
    last_reply = ""

    for attempt in range(3):
        if attempt == 0:
            current_messages = messages
        else:
            current_messages = messages + [
                {"role": "assistant", "content": last_reply},
                {
                    "role": "user",
                    "content": (
                        "VALIDATION ERROR: "
                        + validation_error
                        + "\nReturn corrected JSON only."
                    )
                }
            ]

        last_reply = call_llm(
            current_messages,
            temperature=0.0,
            max_tokens=300
        )

        try:
            brief = parser.parse(last_reply)
            break
        except Exception as error:
            validation_error = str(error)

    if brief is None:
        raise ValueError(
            f"{subscriber_id}: could not validate model response after retries. "
            f"Last response: {last_reply}"
        )

    # Consistency checks.
    if brief.subscriber_id != subscriber_id:
        raise AssertionError(
            f"{subscriber_id}: returned subscriber ID does not match."
        )

    if brief.risk_band != risk_band:
        raise AssertionError(
            f"{subscriber_id}: returned risk band does not match."
        )

    if brief.policy_source != POLICY_SOURCE:
        raise AssertionError(
            f"{subscriber_id}: expected policy source "
            f"{POLICY_SOURCE}, got {brief.policy_source}."
        )

    expected = expected_action(
        risk_band,
        tenure_months,
        failed_recharges
    )

    if brief.recommended_action != expected:
        raise AssertionError(
            f"{subscriber_id}: action mismatch.\n"
            f"Expected: {expected}\n"
            f"Received: {brief.recommended_action}\n"
            f"Retrieved sources: {[item['source'] for item in retrieved]}"
        )

    return {
        "subscriber_id": subscriber_id,
        "churn_probability": round(probability, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": failed_recharges,
        "segment": segment,
        "retrieved_policy_sources": [
            item["source"] for item in retrieved
        ],
        "brief": json.loads(brief.model_dump_json())
    }


def main():
    print("========== RETENTION COPILOT ==========")

    data = load_project_data()
    print("Priority subscribers:", len(data))

    model = joblib.load(MODEL_PATH)
    required_features = list(model.feature_names_in_)

    missing_features = [
        feature for feature in required_features
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    policies = load_policies()

    if POLICY_SOURCE not in policies:
        raise FileNotFoundError(
            f"Required policy file not found: {POLICY_SOURCE}"
        )

    retriever = PolicyRetriever(policies, size=400, overlap=60)
    parser = PydanticOutputParser(
        pydantic_object=RetentionBrief
    )

    mock_llm.reset()

    results = []

    for index, row in data.iterrows():
        result = build_brief(
            row,
            model,
            required_features,
            retriever,
            parser
        )

        results.append(result)

        print(
            f"Processed {len(results)}/{len(data)}: "
            f"{result['subscriber_id']} | "
            f"{result['risk_band']} | "
            f"{result['brief']['recommended_action']}"
        )

    Path("outputs").mkdir(exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as output_file:
        for result in results:
            output_file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    result_df = pd.DataFrame([
        {
            "subscriber_id": item["subscriber_id"],
            "risk_band": item["risk_band"],
            "recommended_action": item["brief"]["recommended_action"]
        }
        for item in results
    ])

    print("\n========== RETENTION COPILOT RESULTS ==========")
    print("Total briefs:", len(results))
    print("Validated briefs:", len(results))
    print("\nRisk band counts:")
    print(result_df["risk_band"].value_counts().to_string())

    print("\nRecommended action counts:")
    print(
        result_df["recommended_action"].value_counts().to_string()
    )

    print("\nRecovered rate-limited responses:",
          mock_llm._state["calls"] // 9)

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
