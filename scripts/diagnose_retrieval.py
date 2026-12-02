import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import VectorStore

DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "purplelotus" / "rag_evaluation_dataset.json"
)

COLLECTIONS = [
    "support_knowledge_base",
    "support_knowledge_base_v2",
]

QUESTION_IDS = ["RAG-005", "RAG-030", "RAG-031"]

TOP_K = 25

RAG_031_QUERY_VARIANTS = [
    {
        "name": "Original",
        "query": (
            "What percentage of PurpleLotus learners get placed "
            "in jobs within three months of graduation?"
        ),
    },
    {
        "name": "V1 - Documented placement statistics",
        "query": (
            "What placement rates, employment percentages, or job "
            "outcome statistics are documented in the approved "
            "knowledge base?"
        ),
    },
    {
        "name": "V2 - Assistant policy restrictions",
        "query": (
            "What does the assistant policy say about reporting "
            "placement rates, employment percentages, and "
            "time-bound job outcomes?"
        ),
    },
    {
        "name": "V3 - Verified placement claims",
        "query": (
            "Can the assistant provide a verified placement "
            "percentage or claim that learners are placed "
            "within three months?"
        ),
    },
    {
        "name": "V4 - Approved employment outcomes",
        "query": (
            "Are job placement statistics and employment outcomes "
            "documented and approved for the assistant to share?"
        ),
    },
]


def load_diagnostic_cases() -> list[dict[str, Any]]:
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    cases = dataset["evaluation_cases"]

    selected_cases = [case for case in cases if case["question_id"] in QUESTION_IDS]

    if len(selected_cases) != len(QUESTION_IDS):
        raise ValueError("One or more diagnostic question IDs were not found.")

    return selected_cases


def get_expected_pairs(case: dict[str, Any]) -> set[tuple[str, int]]:
    return {
        (evidence["document_id"], page_number)
        for evidence in case["expected_evidence"]
        for page_number in evidence["page_numbers"]
    }


def print_existing_diagnostics(
    retriever: Retriever,
    case: dict[str, Any],
) -> None:
    print("\n" + "-" * 90)
    print(f"QUESTION: {case['question_id']}")
    print(f"Question: {case['question']}")
    print("-" * 90)

    expected_pairs = get_expected_pairs(case)

    print("Expected evidence:")
    for document_id, page_number in sorted(expected_pairs):
        print(f"  {document_id} | Page {page_number}")

    retrieved_chunks = retriever.retrieve(
        question=case["question"],
        limit=TOP_K,
    )

    print(f"\nRetrieved chunks: {len(retrieved_chunks)}")

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        pair = (chunk.document_id, chunk.page_number)
        marker = "EXPECTED EVIDENCE" if pair in expected_pairs else ""

        preview = " ".join(chunk.text.split())[:220]

        print(
            f"\nRank: {rank} | "
            f"Score: {chunk.score:.4f} | "
            f"Document: {chunk.document_id} | "
            f"Page: {chunk.page_number} | "
            f"{marker}"
        )
        print(f"Preview: {preview}")

    print("\nFULL TEXT OF RETRIEVED EXPECTED EVIDENCE")

    matched_chunks = [
        chunk
        for chunk in retrieved_chunks
        if (chunk.document_id, chunk.page_number) in expected_pairs
    ]

    if not matched_chunks:
        print(f"No expected evidence page appeared in the top {TOP_K}.")
    else:
        for chunk in matched_chunks:
            print("\n" + "." * 80)
            print(
                f"Document: {chunk.document_id} | "
                f"Page: {chunk.page_number} | "
                f"Score: {chunk.score:.4f}"
            )
            print("." * 80)
            print(chunk.text)


def run_rag_031_query_experiment(
    retriever: Retriever,
    case: dict[str, Any],
    collection_name: str,
) -> None:
    expected_pairs = get_expected_pairs(case)

    print("\n" + "=" * 100)
    print(f"QUERY REFORMULATION EXPERIMENT: {collection_name}")
    print(f"Benchmark case: {case['question_id']}")
    print(f"Expected evidence: {sorted(expected_pairs)}")
    print("=" * 100)

    results = []

    for variant in RAG_031_QUERY_VARIANTS:
        retrieved_chunks = retriever.retrieve(
            question=variant["query"],
            limit=TOP_K,
        )

        matching_chunks = [
            (rank, chunk)
            for rank, chunk in enumerate(retrieved_chunks, start=1)
            if (chunk.document_id, chunk.page_number) in expected_pairs
        ]

        if matching_chunks:
            best_rank, best_chunk = matching_chunks[0]

            result = {
                "name": variant["name"],
                "rank": best_rank,
                "score": best_chunk.score,
                "hit_top_5": best_rank <= 5,
                "hit_top_10": best_rank <= 10,
                "hit_top_20": best_rank <= 20,
                "hit_top_25": best_rank <= 25,
            }
        else:
            result = {
                "name": variant["name"],
                "rank": None,
                "score": None,
                "hit_top_5": False,
                "hit_top_10": False,
                "hit_top_20": False,
                "hit_top_25": False,
            }

        results.append(result)

    print("\nQUERY EXPERIMENT RESULTS")
    print("-" * 100)

    for result in results:
        rank = result["rank"]
        score = result["score"]

        rank_text = str(rank) if rank is not None else "NOT FOUND"
        score_text = f"{score:.4f}" if score is not None else "N/A"

        print(
            f"\n{result['name']}\n"
            f"  Evidence rank: {rank_text}\n"
            f"  Cosine score: {score_text}\n"
            f"  Top 5: {result['hit_top_5']}\n"
            f"  Top 10: {result['hit_top_10']}\n"
            f"  Top 20: {result['hit_top_20']}\n"
            f"  Top 25: {result['hit_top_25']}"
        )

    successful_results = [result for result in results if result["rank"] is not None]

    if successful_results:
        best_result = min(
            successful_results,
            key=lambda result: result["rank"],
        )

        print("\nBEST QUERY BY EVIDENCE RANK")
        print(f"  Query: {best_result['name']}")
        print(f"  Rank: {best_result['rank']}")
        print(f"  Score: {best_result['score']:.4f}")
    else:
        print("\nNo query variant retrieved the expected evidence.")

    print("\nIMPORTANT:")
    print("These results measure retrieval ranking only.")
    print("They do not establish answer correctness or policy compliance.")


def main() -> None:
    cases = load_diagnostic_cases()

    rag_031_case = next(case for case in cases if case["question_id"] == "RAG-031")

    print("=" * 90)
    print("RAG RETRIEVAL FAILURE DIAGNOSTICS")
    print("=" * 90)
    print(f"Embedding model: {settings.embedding_model}")
    print(f"Retrieval depth: {TOP_K}")
    print(f"Questions: {', '.join(QUESTION_IDS)}")

    for collection_name in COLLECTIONS:
        print("\n" + "=" * 90)
        print(f"COLLECTION: {collection_name}")
        print("=" * 90)

        vector_store = VectorStore(collection_name=collection_name)
        retriever = Retriever(vector_store=vector_store)

        try:
            for case in cases:
                print_existing_diagnostics(retriever, case)

            run_rag_031_query_experiment(
                retriever=retriever,
                case=rag_031_case,
                collection_name=collection_name,
            )

        finally:
            vector_store.client.close()

    print("\n" + "=" * 90)
    print("DIAGNOSTICS COMPLETED")
    print("=" * 90)


if __name__ == "__main__":
    main()
