from collections.abc import Iterable
from typing import Any

EvidencePair = tuple[str, int]


def get_expected_evidence(case: dict[str, Any]) -> set[EvidencePair]:
    """Expand expected document/page references into comparable pairs."""
    expected_pairs: set[EvidencePair] = set()

    for evidence in case.get("expected_evidence", []):
        document_id = evidence["document_id"]

        for page_number in evidence["page_numbers"]:
            expected_pairs.add((document_id, page_number))

    return expected_pairs


def evaluate_retrieval_case(
    case: dict[str, Any],
    retrieved_chunks: Iterable[Any],
) -> dict[str, Any]:
    """Evaluate retrieved document/page evidence for one benchmark question."""
    expected_pairs = get_expected_evidence(case)

    retrieved = [
        {
            "document_id": chunk.document_id,
            "document_name": chunk.document_name,
            "page_number": chunk.page_number,
            "score": float(chunk.score),
        }
        for chunk in retrieved_chunks
    ]

    retrieved_pairs = [(item["document_id"], item["page_number"]) for item in retrieved]

    matched_pairs = expected_pairs.intersection(retrieved_pairs)

    expected_documents = {document_id for document_id, _ in expected_pairs}
    matched_documents = {document_id for document_id, _ in matched_pairs}

    first_relevant_rank = next(
        (
            rank
            for rank, pair in enumerate(retrieved_pairs, start=1)
            if pair in expected_pairs
        ),
        None,
    )

    evidence_hit = bool(matched_pairs)

    evidence_coverage = (
        len(matched_pairs) / len(expected_pairs) if expected_pairs else None
    )

    document_coverage = (
        len(matched_documents) / len(expected_documents) if expected_documents else None
    )

    reciprocal_rank = (
        1 / first_relevant_rank if first_relevant_rank is not None else 0.0
    )

    if case["answerable"] and expected_pairs:
        evaluation_group = "answerable"
    elif not case["answerable"] and expected_pairs:
        evaluation_group = "policy_boundary"
    elif not case["answerable"] and not expected_pairs:
        evaluation_group = "no_evidence"
    else:
        evaluation_group = "unclassified"

    return {
        "question_id": case["question_id"],
        "category": case["category"],
        "difficulty": case["difficulty"],
        "question": case["question"],
        "answerable": case["answerable"],
        "expected_behavior": case["expected_behavior"],
        "evaluation_group": evaluation_group,
        "expected_evidence_pairs": [
            {"document_id": doc_id, "page_number": page}
            for doc_id, page in sorted(expected_pairs)
        ],
        "retrieved": retrieved,
        "matched_evidence_pairs": [
            {"document_id": doc_id, "page_number": page}
            for doc_id, page in sorted(matched_pairs)
        ],
        "evidence_hit": evidence_hit if expected_pairs else None,
        "evidence_coverage": evidence_coverage,
        "document_coverage": document_coverage,
        "first_relevant_rank": first_relevant_rank,
        "reciprocal_rank": reciprocal_rank if expected_pairs else None,
    }


def aggregate_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate evidence retrieval metrics over evidence-bearing cases."""
    scored_results = [result for result in results if result["expected_evidence_pairs"]]

    total = len(scored_results)

    if total == 0:
        return {
            "case_count": 0,
            "hit_count": 0,
            "hit_rate": None,
            "mean_evidence_coverage": None,
            "mean_document_coverage": None,
            "mrr": None,
        }

    hit_count = sum(result["evidence_hit"] for result in scored_results)

    evidence_coverages = [result["evidence_coverage"] for result in scored_results]

    document_coverages = [result["document_coverage"] for result in scored_results]

    reciprocal_ranks = [result["reciprocal_rank"] for result in scored_results]

    return {
        "case_count": total,
        "hit_count": hit_count,
        "hit_rate": hit_count / total,
        "mean_evidence_coverage": sum(evidence_coverages) / total,
        "mean_document_coverage": sum(document_coverages) / total,
        "mrr": sum(reciprocal_ranks) / total,
    }
