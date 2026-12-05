import os
import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import mock_llm
from llm_client import call_llm


VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]


def call_prompt(prompt_value):
    """Convert LangChain messages to the format expected by call_llm."""
    messages = []

    for message in prompt_value.to_messages():
        role_map = {
            "system": "system",
            "human": "user",
            "ai": "assistant"
        }

        messages.append({
            "role": role_map[message.type],
            "content": message.content
        })

    return call_llm(messages, temperature=0.0, max_tokens=300)


def run_classifier(system_prompt, tickets):
    """Run one classifier prompt over all supplied tickets."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    chain = prompt | call_prompt | StrOutputParser()

    mock_llm.reset()
    results = []

    for ticket in tickets:
        result = chain.invoke({"ticket": ticket})
        results.append(result.strip())

    total_calls = mock_llm._state["calls"]
    recovered_429 = total_calls - len(tickets)

    return results, recovered_429


def main():
    """Run the three required classification experiments and save results."""
    tickets_df = pd.read_csv("data/raw/tickets.csv")
    examples_df = pd.read_csv("data/raw/few_shot_examples.csv")

    readable = tickets_df[
        tickets_df["text"].astype(str).str.strip() != "..."
    ].copy()

    print("Readable tickets:", len(readable))
    print("Few-shot examples:", len(examples_df))

    ticket_texts = readable["text"].astype(str).tolist()
    true_labels = readable["true_category"].astype(str).tolist()

    weak_prompt = "TICKET CLASSIFIER. Classify the ticket."

    strong_prompt = """
TICKET CLASSIFIER

You are an expert customer support ticket classifier.
Classify the customer's ticket into exactly one of these four allowed labels:
billing, signal, plan_change, cancellation.

Respond with only the label.
Do not create new labels.
""".strip()

    few_shot_examples = "\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples_df.itertuples(index=False)
    )

    few_shot_prompt = (
        strong_prompt
        + "\n\nHere are examples in the required format:\n"
        + few_shot_examples
    )

    experiments = [
        ("Weak", weak_prompt),
        ("Zero-shot", strong_prompt),
        ("Few-shot", few_shot_prompt)
    ]

    all_results = {}

    for name, system_prompt in experiments:
        print(f"\nRunning {name} classification...")
        predictions, recovered_429 = run_classifier(
            system_prompt, ticket_texts
        )

        valid_count = sum(
            prediction in VALID_LABELS
            for prediction in predictions
        )

        correct_count = sum(
            prediction == actual
            for prediction, actual in zip(predictions, true_labels)
        )

        accuracy = correct_count / len(readable) * 100

        all_results[name] = predictions

        print(f"{name} valid labels: {valid_count} / {len(readable)}")
        print(f"{name} correct predictions: {correct_count} / {len(readable)}")
        print(f"{name} accuracy: {accuracy:.2f}%")
        print(f"{name} recovered rate limits: {recovered_429}")

    output_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": all_results["Zero-shot"],
        "few_shot": all_results["Few-shot"]
    })

    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/ticket_classification.csv"
    output_df.to_csv(output_path, index=False)

    print(f"\nSaved: {output_path}")

    wrong = output_df[
        output_df["few_shot"] != output_df["true_category"]
    ]

    print("\nTickets incorrectly classified by few-shot:")
    if wrong.empty:
        print("None")
    else:
        print(wrong.to_string(index=False))

    print(f"\nFew-shot incorrect count: {len(wrong)}")


if __name__ == "__main__":
    main()
