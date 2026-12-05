import os
import json
import pandas as pd

from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

import mock_llm
from llm_client import call_llm


class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: str | None = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


LAST_REPLY = None


def call_prompt(prompt_value):
    """Convert LangChain messages and call the configured language model."""
    global LAST_REPLY

    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_map[message.type],
            "content": message.content
        }
        for message in prompt_value.to_messages()
    ]

    LAST_REPLY = call_llm(
        messages,
        temperature=0.0,
        max_tokens=300
    )

    return LAST_REPLY


def run_validation_demonstrations():
    """Demonstrate Pydantic type conversion and validation failures."""

    print("\n--- PYDANTIC VALIDATION DEMONSTRATIONS ---")

    converted = TicketRecord(
        subscriber_id="TP00001",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print("String urgency '3' converted to:", converted.urgency)
    print("Converted type:", type(converted.urgency).__name__)

    invalid_cases = [
        {
            "name": "Urgency outside allowed range",
            "data": {
                "subscriber_id": "TP00001",
                "category": "billing",
                "urgency": 9,
                "wants_refund": False
            }
        },
        {
            "name": "Category outside allowed list",
            "data": {
                "subscriber_id": "TP00001",
                "category": "refund",
                "urgency": 3,
                "wants_refund": True
            }
        }
    ]

    for case in invalid_cases:
        try:
            TicketRecord(**case["data"])
        except ValidationError as error:
            detail = error.errors()[0]
            print(
                case["name"],
                "| Field:", detail["loc"][0],
                "| Error type:", detail["type"]
            )


def classify_first_failure(reply):
    """Identify whether a first-attempt reply is invalid JSON or invalid schema."""
    try:
        json.loads(reply)
        return "valid_json_schema_error"
    except (json.JSONDecodeError, TypeError):
        return "invalid_json"


def main():
    """Extract and validate structured records from all 150 support tickets."""

    run_validation_demonstrations()

    tickets_df = pd.read_csv("data/raw/tickets.csv")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR\n"
            "Extract the requested fields from the ticket.\n"
            "{format_instructions}"
        ),
        ("human", "{ticket}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    chain = prompt | call_prompt | parser

    mock_llm.reset()

    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/ticket_extractions.jsonl"

    outcome_counts = {
        "first_attempt_valid": 0,
        "valid_after_one_retry": 0,
        "manual_review": 0
    }

    first_failure_counts = {
        "invalid_json": 0,
        "valid_json_schema_error": 0
    }

    successful_model_responses = 0

    with open(output_path, "w", encoding="utf-8") as output_file:

        for row in tickets_df.itertuples(index=False):

            ticket_id = row.ticket_id
            ticket_text = str(row.text)

            attempts = 0
            record = None
            status = "manual_review"

            # Initial attempt and up to two retries.
            for attempt in range(3):
                attempts += 1
                successful_model_responses += 1

                try:
                    if attempt == 0:
                        record = chain.invoke({"ticket": ticket_text})
                        reply = LAST_REPLY
                    else:
                        reply = call_llm(messages, temperature=0.0, max_tokens=300)
                        record = parser.parse(reply)

                    status = "valid"
                    break

                except Exception as error:

                    if attempt == 0:
                        first_failure_counts[
                            classify_first_failure(LAST_REPLY)
                        ] += 1

                    if attempt == 2:
                        break

                    # Retry with the original ticket and the model's bad reply.
                    if attempt == 0:
                        messages = [
                            {
                                "role": "system",
                                "content": prompt.format_messages(
                                    ticket=ticket_text
                                )[0].content
                            },
                            {
                                "role": "user",
                                "content": ticket_text
                            }
                        ]

                    messages.append({
                        "role": "assistant",
                        "content": LAST_REPLY if attempt == 0 else reply
                    })

                    messages.append({
                        "role": "user",
                        "content": "VALIDATION ERROR: " + str(error)
                    })

            if status == "valid":
                if attempts == 1:
                    outcome_counts["first_attempt_valid"] += 1
                else:
                    outcome_counts["valid_after_one_retry"] += 1

                record_json = json.loads(record.model_dump_json())

            else:
                outcome_counts["manual_review"] += 1
                record_json = None

            result = {
                "ticket_id": ticket_id,
                "status": status,
                "attempts": attempts,
                "record": record_json
            }

            output_file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

            if (int(ticket_id[1:]) % 25) == 0:
                print("Processed:", ticket_id)

    total_calls = mock_llm._state["calls"]
    recovered_429 = total_calls - successful_model_responses

    print("\n--- EXTRACTION RESULTS ---")
    print("Total tickets:", len(tickets_df))
    print("Valid on first attempt:", outcome_counts["first_attempt_valid"])
    print("Valid after one retry:", outcome_counts["valid_after_one_retry"])
    print("Manual review:", outcome_counts["manual_review"])

    print("\n--- FIRST ATTEMPT FAILURE TYPES ---")
    print("Invalid JSON:", first_failure_counts["invalid_json"])
    print(
        "Valid JSON but schema error:",
        first_failure_counts["valid_json_schema_error"]
    )
    print("Total first-attempt failures:", sum(first_failure_counts.values()))

    print("\nRecovered rate-limited responses:", recovered_429)
    print("Total mock API calls:", total_calls)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()

