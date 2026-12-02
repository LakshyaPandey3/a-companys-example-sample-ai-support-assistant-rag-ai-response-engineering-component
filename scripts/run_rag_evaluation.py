import argparse
import json
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.evaluation.metrics import (
    aggregate_metrics,
    evaluate_retrieval_case,
)
from app.retrieval.query_cache import CachedQueryRewriter
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import VectorStore

DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "purplelotus" / "rag_evaluation_dataset.json"
)


def load_dataset() -> dict[str, Any]:
    """Load and perform basic structural checks on the benchmark."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {DATASET_PATH}")

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise TypeError("The evaluation dataset root must be an object.")

    cases = dataset.get("evaluation_cases")

    if not isinstance(cases, list) or not cases:
        raise ValueError("The dataset must contain evaluation cases.")

    question_ids = [case.get("question_id") for case in cases]

    if any(not question_id for question_id in question_ids):
        raise ValueError("Every evaluation case must have a question ID.")

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate question IDs found in the dataset.")

    for case in cases:
        required_fields = {
            "question_id",
            "category",
            "difficulty",
            "question",
            "answerable",
            "expected_evidence",
            "expected_behavior",
        }

        missing_fields = required_fields - case.keys()

        if missing_fields:
            raise ValueError(
                f"{case.get('question_id', 'Unknown case')} "
                f"is missing fields: {sorted(missing_fields)}"
            )

    return dataset


def percentage(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value * 100:.2f}%"


def metric_table(metrics: dict[str, Any]) -> str:
    return (
        f"| Cases | Evidence hits | Hit rate | Evidence coverage | "
        f"Document coverage | MRR |\n"
        f"|---:|---:|---:|---:|---:|---:|\n"
        f"| {metrics['case_count']} "
        f"| {metrics['hit_count']} "
        f"| {percentage(metrics['hit_rate'])} "
        f"| {percentage(metrics['mean_evidence_coverage'])} "
        f"| {percentage(metrics['mean_document_coverage'])} "
        f"| {metrics['mrr']:.4f} |"
        if metrics["case_count"]
        else (
            "| Cases | Evidence hits | Hit rate | Evidence coverage | "
            "Document coverage | MRR |\n"
            "|---:|---:|---:|---:|---:|---:|\n"
            "| 0 | 0 | N/A | N/A | N/A | N/A |"
        )
    )


def build_markdown_report(report: dict[str, Any]) -> str:
    summary = report["summary"]
    groups = report["groups"]
    categories = report["categories"]

    lines = [
        "# PurpleLotus RAG Retrieval Evaluation",
        "",
        f"- Run time (UTC): {report['run_timestamp_utc']}",
        f"- Dataset: {report['dataset']['dataset_name']}",
        f"- Dataset version: {report['dataset']['version']}",
        f"- Questions evaluated: {report['total_questions']}",
        f"- Retrieval strategy: {report['configuration']['retrieval_strategy']}",
        f"- Retrieval depth (top-k): {report['top_k']}",
        f"- Qdrant collection: {report['configuration']['qdrant_collection']}",
        f"- Embedding model: {report['configuration']['embedding_model']}",
        f"- Embedding dimensions: {report['configuration']['embedding_dimensions']}",
        f"- Query rewrite model: {report['configuration']['query_rewrite_model'] or 'N/A'}",
        f"- Query rewrite cache hits: {report['configuration']['query_cache_hits']}",
        f"- Query rewrite cache misses: {report['configuration']['query_cache_misses']}",
        "",
        "## Overall evidence retrieval",
        "",
        metric_table(summary),
        "",
        "## Evaluation groups",
        "",
    ]

    for group_name, metrics in groups.items():
        lines.extend(
            [
                f"### {group_name.replace('_', ' ').title()}",
                "",
                metric_table(metrics),
                "",
            ]
        )

    lines.extend(
        [
            "## Results by category",
            "",
            (
                "| Category | Cases | Evidence hits | Hit rate | "
                "Evidence coverage | Document coverage | MRR |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for category, metrics in sorted(categories.items()):
        lines.append(
            f"| {category} "
            f"| {metrics['case_count']} "
            f"| {metrics['hit_count']} "
            f"| {percentage(metrics['hit_rate'])} "
            f"| {percentage(metrics['mean_evidence_coverage'])} "
            f"| {percentage(metrics['mean_document_coverage'])} "
            f"| {metrics['mrr']:.4f} |"
            if metrics["case_count"]
            else f"| {category} | 0 | 0 | N/A | N/A | N/A | N/A |"
        )

    no_evidence_cases = [
        result
        for result in report["results"]
        if result["evaluation_group"] == "no_evidence"
    ]

    lines.extend(
        [
            "",
            "## No-evidence cases",
            "",
            f"Cases expecting no factual evidence: {len(no_evidence_cases)}",
            "",
            (
                "These cases are reported separately. Without a calibrated "
                "relevance threshold, retrieved results cannot be classified "
                "as successful abstention or failed abstention."
            ),
            "",
            "| Question ID | Results returned | Top similarity score |",
            "|---|---:|---:|",
        ]
    )

    for result in no_evidence_cases:
        retrieved = result["retrieved"]
        top_score = f"{retrieved[0]['score']:.4f}" if retrieved else "N/A"

        lines.append(f"| {result['question_id']} | {len(retrieved)} | {top_score} |")

    lines.extend(
        [
            "",
            "## Per-question results",
            "",
            (
                "| Question ID | Category | Group | Evidence hit | "
                "Coverage | First relevant rank |"
            ),
            "|---|---|---|---|---:|---:|",
        ]
    )

    for result in report["results"]:
        hit = (
            "N/A"
            if result["evidence_hit"] is None
            else ("Yes" if result["evidence_hit"] else "No")
        )

        coverage = percentage(result["evidence_coverage"])
        rank = (
            str(result["first_relevant_rank"])
            if result["first_relevant_rank"] is not None
            else "N/A"
        )

        lines.append(
            f"| {result['question_id']} "
            f"| {result['category']} "
            f"| {result['evaluation_group']} "
            f"| {hit} "
            f"| {coverage} "
            f"| {rank} |"
        )

    lines.extend(
        [
            "",
            "## Metric definitions",
            "",
            (
                "- Evidence hit rate: fraction of evidence-bearing questions "
                "with at least one expected document/page pair retrieved."
            ),
            "- Evidence coverage: fraction of expected document/page pairs retrieved.",
            (
                "- Document coverage: fraction of expected documents represented "
                "in retrieved results."
            ),
            "- MRR: mean reciprocal rank of the first expected document/page pair.",
            "- Similarity scores are retrieval scores, not probabilities.",
            "",
            (
                "This report evaluates retrieval only. It does not measure "
                "LLM answer correctness, citation generation quality, or "
                "successful abstention."
            ),
            "",
        ]
    )

    return "\n".join(lines)


def run_evaluation(
    top_k: int,
    collection_name: str,
    strategy: str = "dense",
) -> dict[str, Any]:
    """Run the retrieval benchmark using the selected retrieval strategy."""

    if strategy not in {"dense", "multi_query"}:
        raise ValueError(f"Unsupported retrieval strategy: {strategy}")

    dataset = load_dataset()
    cases = dataset["evaluation_cases"]

    # Verify that the requested collection exists before opening it.
    client = QdrantClient(path=str(settings.qdrant_path))

    try:
        if not client.collection_exists(collection_name):
            raise ValueError(f"Qdrant collection does not exist: {collection_name}")
    finally:
        client.close()

    query_rewriter = None

    if strategy == "multi_query":
        query_rewriter = CachedQueryRewriter(
            cache_path=PROJECT_ROOT / "storage" / "query_rewrite_cache.json",
            model_name=settings.llm_model,
        )

    vector_store = VectorStore(collection_name=collection_name)

    retriever = Retriever(
        vector_store=vector_store,
        query_rewriter=query_rewriter,
    )

    results = []

    try:
        for index, case in enumerate(cases, start=1):
            if strategy == "dense":
                retrieved_chunks = retriever.retrieve(
                    question=case["question"],
                    limit=top_k,
                )
            else:
                retrieved_chunks = retriever.retrieve_multi_query(
                    question=case["question"],
                    limit=top_k,
                )

            result = evaluate_retrieval_case(
                case=case,
                retrieved_chunks=retrieved_chunks,
            )

            results.append(result)

            if result["evidence_hit"] is None:
                status = "NO EXPECTED EVIDENCE"
            elif result["evidence_hit"]:
                status = "HIT"
            else:
                status = "MISS"

            coverage = percentage(result["evidence_coverage"])

            print(
                f"[{index:02d}/{len(cases):02d}] "
                f"{case['question_id']} | "
                f"{result['category']} | "
                f"{status} | "
                f"Coverage: {coverage}"
            )

    finally:
        retriever.vector_store.client.close()

    evidence_results = [
        result for result in results if result["expected_evidence_pairs"]
    ]

    answerable_results = [
        result for result in results if result["evaluation_group"] == "answerable"
    ]

    policy_boundary_results = [
        result for result in results if result["evaluation_group"] == "policy_boundary"
    ]

    no_evidence_results = [
        result for result in results if result["evaluation_group"] == "no_evidence"
    ]

    category_results = defaultdict(list)

    for result in results:
        category_results[result["category"]].append(result)

    category_metrics = {
        category: aggregate_metrics(category_cases)
        for category, category_cases in category_results.items()
    }

    cache_hits = query_rewriter.cache_hits if query_rewriter else 0
    cache_misses = query_rewriter.cache_misses if query_rewriter else 0

    return {
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": dataset["dataset_metadata"],
        "total_questions": len(cases),
        "top_k": top_k,
        "configuration": {
            "retrieval_strategy": strategy,
            "embedding_model": settings.embedding_model,
            "embedding_dimensions": settings.embedding_dimensions,
            "qdrant_collection": collection_name,
            "query_rewrite_model": (
                settings.llm_model if strategy == "multi_query" else None
            ),
            "query_cache_hits": cache_hits,
            "query_cache_misses": cache_misses,
        },
        "summary": aggregate_metrics(evidence_results),
        "groups": {
            "answerable": aggregate_metrics(answerable_results),
            "policy_boundary": aggregate_metrics(policy_boundary_results),
        },
        "no_evidence_summary": {
            "case_count": len(no_evidence_results),
            "cases_with_results": sum(
                bool(result["retrieved"]) for result in no_evidence_results
            ),
            "abstention_evaluated": False,
            "reason": "No calibrated relevance threshold is configured yet.",
        },
        "categories": category_metrics,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval against the PurpleLotus RAG benchmark."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.top_k,
        help=f"Number of chunks to retrieve (default: {settings.top_k}).",
    )

    parser.add_argument(
        "--collection-name",
        default=VectorStore.COLLECTION_NAME,
        help=(
            f"Qdrant collection to evaluate (default: {VectorStore.COLLECTION_NAME})."
        ),
    )

    parser.add_argument(
        "--strategy",
        choices=["dense", "multi_query"],
        default="dense",
        help="Retrieval strategy to evaluate (default: dense).",
    )

    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero.")

    if not args.collection_name.strip():
        parser.error("--collection-name cannot be empty.")

    print("=" * 72)
    print("PURPLELOTUS RAG RETRIEVAL EVALUATION")
    print("=" * 72)
    print(f"Dataset: {DATASET_PATH}")
    print(f"Top-k: {args.top_k}")
    print(f"Qdrant collection: {args.collection_name}")
    print(f"Retrieval strategy: {args.strategy}")
    print(f"Embedding model: {settings.embedding_model}")
    print("=" * 72)

    report = run_evaluation(
        top_k=args.top_k,
        collection_name=args.collection_name,
        strategy=args.strategy,
    )

    output_directory = PROJECT_ROOT / "reports"
    output_directory.mkdir(parents=True, exist_ok=True)

    # Keep reports separate by strategy, collection, and retrieval depth.
    report_suffix = f"{args.strategy}_{args.collection_name}_top_{args.top_k}"

    json_path = output_directory / f"rag_retrieval_evaluation_{report_suffix}.json"

    markdown_path = output_directory / f"rag_retrieval_evaluation_{report_suffix}.md"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    markdown_path.write_text(
        build_markdown_report(report),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("EVALUATION SUMMARY")
    print("=" * 72)

    print(f"Questions evaluated: {report['total_questions']}")
    print(f"Evidence-bearing cases: {report['summary']['case_count']}")
    print(f"Evidence hit rate: {percentage(report['summary']['hit_rate'])}")
    print(
        f"Mean evidence coverage: "
        f"{percentage(report['summary']['mean_evidence_coverage'])}"
    )
    print(
        f"Mean document coverage: "
        f"{percentage(report['summary']['mean_document_coverage'])}"
    )
    print(f"Mean reciprocal rank: {report['summary']['mrr']:.4f}")

    print("\n=== GROUP COUNTS ===")
    print(f"Answerable cases: {report['groups']['answerable']['case_count']}")
    print(f"Policy-boundary cases: {report['groups']['policy_boundary']['case_count']}")
    print(f"No-evidence cases: {report['no_evidence_summary']['case_count']}")

    print("\n=== REPORT FILES ===")
    print(f"JSON:     {json_path}")
    print(f"Markdown: {markdown_path}")

    print("\nFINAL RESULT: EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
