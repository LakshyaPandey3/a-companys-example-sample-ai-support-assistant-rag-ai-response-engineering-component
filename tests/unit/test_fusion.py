import pytest

from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.schemas import RetrievedChunk


@pytest.fixture
def chunk_a():
    return RetrievedChunk(
        chunk_id="chunk-a",
        document_id="doc-1",
        document_name="admission.pdf",
        page_number=1,
        text="Admission requirements and eligibility.",
        score=0.80,
    )


@pytest.fixture
def chunk_b():
    return RetrievedChunk(
        chunk_id="chunk-b",
        document_id="doc-2",
        document_name="application.pdf",
        page_number=1,
        text="Application submission process.",
        score=0.75,
    )


def test_fusion_combines_rankings(chunk_a, chunk_b):
    results = reciprocal_rank_fusion(
        ranked_results=[
            [chunk_a, chunk_b],
            [chunk_a, chunk_b],
        ]
    )

    assert [chunk.chunk_id for chunk in results] == [
        "chunk-a",
        "chunk-b",
    ]


def test_fusion_deduplicates_chunks(chunk_a):
    results = reciprocal_rank_fusion(
        ranked_results=[
            [chunk_a],
            [chunk_a],
            [chunk_a],
        ]
    )

    assert len(results) == 1
    assert results[0].chunk_id == "chunk-a"


def test_fusion_accumulates_rank_contributions(chunk_a):
    results = reciprocal_rank_fusion(
        ranked_results=[
            [chunk_a],
            [chunk_a],
        ],
        rrf_k=60,
    )

    expected_score = (1 / 61) + (1 / 61)

    assert results[0].fusion_score == pytest.approx(expected_score)


def test_fusion_preserves_best_cosine_score(chunk_a):
    higher_score_chunk = chunk_a.model_copy(update={"score": 0.95})

    results = reciprocal_rank_fusion(
        ranked_results=[
            [chunk_a],
            [higher_score_chunk],
        ]
    )

    assert results[0].score == 0.95


def test_fusion_uses_fusion_score_for_ranking(chunk_a, chunk_b):
    results = reciprocal_rank_fusion(
        ranked_results=[
            [chunk_a, chunk_b],
            [chunk_b, chunk_a],
        ]
    )

    assert results[0].fusion_score == pytest.approx(results[1].fusion_score)


def test_fusion_rejects_negative_rrf_constant(chunk_a):
    with pytest.raises(ValueError, match="RRF constant"):
        reciprocal_rank_fusion(
            ranked_results=[[chunk_a]],
            rrf_k=-1,
        )


def test_fusion_handles_empty_results():
    results = reciprocal_rank_fusion(ranked_results=[[], []])

    assert results == []
