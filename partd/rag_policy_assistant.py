import csv
import re
from pathlib import Path

import mock_llm
from llm_client import call_llm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


POLICY_DIR = Path("data/policies")
EVAL_FILE = Path("data/raw/policy_eval.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_FILE = OUTPUT_DIR / "rag_eval.csv"

FALLBACK = "I don't have enough information to answer that."


def load_policies():
    policies = {}

    for path in sorted(POLICY_DIR.glob("*.txt")):
        policies[path.name] = path.read_text(encoding="utf-8")

    if not policies:
        raise FileNotFoundError("No policy files found in data/policies.")

    return policies


def chunk_text(text, size=400, overlap=60):
    chunks = []
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap

    return chunks


class PolicyRetriever:
    def __init__(self, policies, size=400, overlap=60):
        self.documents = []

        for filename, text in policies.items():
            for chunk in chunk_text(text, size, overlap):
                self.documents.append({
                    "source": filename,
                    "text": chunk
                })

        if not self.documents:
            raise ValueError("No policy chunks were created.")

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2)
        )

        self.matrix = self.vectorizer.fit_transform(
            [item["text"] for item in self.documents]
        )

    def retrieve(self, query, k=3):
        query_vector = self.vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector,
            self.matrix
        )[0]

        ranked = sorted(
            enumerate(scores),
            key=lambda item: (-item[1], item[0])
        )

        results = []

        for index, score in ranked[:k]:
            document = self.documents[index]

            results.append({
                "source": document["source"],
                "similarity": float(score),
                "text": document["text"]
            })

        return results


def make_context(results):
    return "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in results
    )


def make_grounded_messages(question, results):
    context = make_context(results)

    return [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT. Answer using only the provided context. "
                "If the context does not contain enough information, "
                f"reply exactly: {FALLBACK}"
            )
        },
        {
            "role": "user",
            "content": (
                "CONTEXT:\n"
                f"{context}\n\n"
                "QUESTION:\n"
                f"{question}"
            )
        }
    ]


def make_ungrounded_messages(question):
    return [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {
            "role": "user",
            "content": question
        }
    ]


def keyword_baseline(question, policies):
    words = set(re.findall(r"[a-z]+", question.lower()))
    words -= mock_llm.STOP

    scores = {}

    for filename, text in policies.items():
        policy_words = set(re.findall(r"[a-z]+", text.lower()))
        scores[filename] = len(words & policy_words)

    return sorted(
        scores,
        key=lambda filename: (-scores[filename], filename)
    )[0]


def read_evaluation():
    with EVAL_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def contains_expected_fact(answer, expected_fact):
    if not expected_fact:
        return False

    return expected_fact.lower() in answer.lower()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    policies = load_policies()
    evaluation = read_evaluation()

    print("========== POLICY RAG ASSISTANT ==========")
    print("Policy files:", len(policies))

    retriever = PolicyRetriever(policies, size=400, overlap=60)

    print("Chunk counts:")

    for filename in policies:
        count = sum(
            1 for item in retriever.documents
            if item["source"] == filename
        )
        print(f"  {filename}: {count}")

    print("Total chunks:", len(retriever.documents))

    # Retrieve top results for every evaluation question.
    retrieval_results = []

    for row in evaluation:
        results = retriever.retrieve(row["question"], k=3)

        retrieval_results.append({
            "row": row,
            "results": results
        })

    # Calculate threshold using answerable and unanswerable questions.
    answerable_scores = [
        item["results"][0]["similarity"]
        for item in retrieval_results
        if item["row"].get("expected_file", "").strip()
    ]

    unanswerable_scores = [
        item["results"][0]["similarity"]
        for item in retrieval_results
        if not item["row"].get("expected_file", "").strip()
    ]

    if not answerable_scores or not unanswerable_scores:
        raise ValueError(
            "Evaluation file must contain both answerable and "
            "unanswerable questions."
        )

    threshold = (
        min(answerable_scores) + max(unanswerable_scores)
    ) / 2

    print("\n========== THRESHOLD ==========")
    print(f"Lowest answerable similarity: {min(answerable_scores):.4f}")
    print(f"Highest unanswerable similarity: {max(unanswerable_scores):.4f}")
    print(f"Calculated threshold: {threshold:.4f}")

    overlap = max(unanswerable_scores) >= min(answerable_scores)

    print("Similarity distributions overlap:", overlap)

    if overlap:
        print(
            "WARNING: A single similarity threshold cannot reliably "
            "separate answerable and unanswerable questions with this "
            "TF-IDF retrieval fallback."
        )
    else:
        print(
            "Answerable and unanswerable scores are separated in this "
            "evaluation sample."
        )

    output_rows = []

    top1_correct = 0
    top3_correct = 0
    keyword_correct = 0
    grounded_fact_correct = 0
    ungrounded_fallback_count = 0
    unanswerable_count = 0
    grounded_unanswerable_correct = 0

    print("\n========== EVALUATION ==========")

    for item in retrieval_results:
        row = item["row"]
        results = item["results"]

        question = row["question"]
        expected_file = row.get("expected_file", "").strip()
        expected_fact = row.get("expected_fact", "").strip()

        top1 = results[0]
        top3_sources = [result["source"] for result in results]

        is_answerable = bool(expected_file)

        if is_answerable:
            if top1["source"] == expected_file:
                top1_correct += 1

            if expected_file in top3_sources:
                top3_correct += 1

            if keyword_baseline(question, policies) == expected_file:
                keyword_correct += 1
        else:
            unanswerable_count += 1

        # Grounded answer: apply similarity threshold before calling LLM.
        if top1["similarity"] < threshold:
            grounded_answer = FALLBACK
        else:
            grounded_answer = call_llm(
                make_grounded_messages(question, results),
                temperature=0.0,
                max_tokens=300
            )

        # Ungrounded answer: deliberately no retrieval threshold.
        ungrounded_answer = call_llm(
            make_ungrounded_messages(question),
            temperature=0.0,
            max_tokens=300
        )

        if is_answerable:
            if contains_expected_fact(grounded_answer, expected_fact):
                grounded_fact_correct += 1
        else:
            if grounded_answer == FALLBACK:
                grounded_unanswerable_correct += 1

            if ungrounded_answer == FALLBACK:
                ungrounded_fallback_count += 1

        output_rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1["source"],
            "top1_similarity": f"{top1['similarity']:.4f}",
            "hit_at_3": int(
                expected_file in top3_sources if is_answerable else False
            ),
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

        print(
            f"\nQuestion: {question}\n"
            f"Top 1: {top1['source']} "
            f"({top1['similarity']:.4f})\n"
            f"Grounded: {grounded_answer}\n"
            f"Ungrounded: {ungrounded_answer}"
        )

    # Save required evaluation CSV.
    with OUTPUT_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question",
                "expected_file",
                "top1_source",
                "top1_similarity",
                "hit_at_3",
                "grounded_answer",
                "ungrounded_answer"
            ]
        )
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n========== RETRIEVAL METRICS ==========")
    print(f"Answerable questions: {len(answerable_scores)}")
    print(
        f"Top 1 accuracy: {top1_correct}/{len(answerable_scores)} "
        f"({top1_correct / len(answerable_scores) * 100:.2f}%)"
    )
    print(
        f"Top 3 accuracy: {top3_correct}/{len(answerable_scores)} "
        f"({top3_correct / len(answerable_scores) * 100:.2f}%)"
    )
    print(
        f"Keyword baseline: {keyword_correct}/{len(answerable_scores)} "
        f"({keyword_correct / len(answerable_scores) * 100:.2f}%)"
    )

    print("\n========== ANSWER METRICS ==========")
    print(
        f"Grounded expected facts: "
        f"{grounded_fact_correct}/{len(answerable_scores)}"
    )
    print(
        f"Grounded unanswerable fallbacks: "
        f"{grounded_unanswerable_correct}/{unanswerable_count}"
    )
    print(
        f"Ungrounded unanswerable fallbacks: "
        f"{ungrounded_fallback_count}/{unanswerable_count}"
    )

    # Compare smaller chunks: 200 characters, 30 overlap.
    small_retriever = PolicyRetriever(
        policies,
        size=200,
        overlap=30
    )

    small_top3 = 0
    small_grounded_facts = 0

    for row in evaluation:
        expected_file = row.get("expected_file", "").strip()

        if not expected_file:
            continue

        results = small_retriever.retrieve(row["question"], k=3)

        if expected_file in [result["source"] for result in results]:
            small_top3 += 1

        small_answer = call_llm(
            make_grounded_messages(row["question"], results),
            temperature=0.0,
            max_tokens=300
        )

        if contains_expected_fact(
            small_answer,
            row.get("expected_fact", "").strip()
        ):
            small_grounded_facts += 1

    print("\n========== CHUNK SIZE COMPARISON ==========")
    print("400/60 total chunks:", len(retriever.documents))
    print("200/30 total chunks:", len(small_retriever.documents))
    print(
        f"200/30 top 3 accuracy: "
        f"{small_top3}/{len(answerable_scores)}"
    )
    print(
        f"200/30 grounded expected facts: "
        f"{small_grounded_facts}/{len(answerable_scores)}"
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

