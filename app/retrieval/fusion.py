from app.retrieval.schemas import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_results: list[list[RetrievedChunk]],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Combine ranked retrieval results using Reciprocal Rank Fusion."""

    if rrf_k < 0:
        raise ValueError("RRF constant must be zero or greater.")

    fused: dict[str, dict] = {}
    first_seen = 0

    for results in ranked_results:
        for rank, chunk in enumerate(results, start=1):
            chunk_id = chunk.chunk_id
            contribution = 1.0 / (rrf_k + rank)

            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk": chunk,
                    "fusion_score": 0.0,
                    "best_cosine_score": chunk.score,
                    "first_seen": first_seen,
                }
                first_seen += 1

            entry = fused[chunk_id]
            entry["fusion_score"] += contribution
            entry["best_cosine_score"] = max(
                entry["best_cosine_score"],
                chunk.score,
            )

    ordered_results = sorted(
        fused.values(),
        key=lambda entry: (
            -entry["fusion_score"],
            entry["first_seen"],
            entry["chunk"].chunk_id,
        ),
    )

    fused_chunks = []

    for entry in ordered_results:
        chunk_data = entry["chunk"].model_dump()
        chunk_data["score"] = entry["best_cosine_score"]
        chunk_data["fusion_score"] = entry["fusion_score"]

        fused_chunks.append(RetrievedChunk.model_validate(chunk_data))

    return fused_chunks
