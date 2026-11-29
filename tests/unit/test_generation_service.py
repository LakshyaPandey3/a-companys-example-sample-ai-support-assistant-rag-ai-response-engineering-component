from unittest.mock import Mock

import pytest

from app.generation.schemas import GeneratedAnswer
from app.generation.service import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    AnswerGenerator,
)
from app.retrieval.schemas import RetrievedChunk


@pytest.fixture
def retrieved_chunks():
    return [
        RetrievedChunk(
            chunk_id="chunk-001",
            document_id="admission-guide",
            document_name="Admission Guide.pdf",
            page_number=2,
            text="Applicants must complete the online registration form.",
            score=0.91,
        ),
        RetrievedChunk(
            chunk_id="chunk-002",
            document_id="admission-guide",
            document_name="Admission Guide.pdf",
            page_number=3,
            text="Applicants must submit the required documents.",
            score=0.87,
        ),
    ]


@pytest.fixture
def mock_llm_client():
    return Mock()


@pytest.fixture
def answer_generator(mock_llm_client):
    return AnswerGenerator(llm_client=mock_llm_client)


def test_generate_returns_answer_with_resolved_sources(
    answer_generator, mock_llm_client, retrieved_chunks
):
    mock_llm_client.generate.return_value = GeneratedAnswer(
        answer="Complete the online registration form.",
        cited_chunk_ids=["chunk-001"],
    ).model_dump_json()

    response = answer_generator.generate(
        question="How do I register?",
        chunks=retrieved_chunks,
    )

    assert response.answer == "Complete the online registration form."
    assert response.status == "answered"
    assert len(response.sources) == 1

    source = response.sources[0]
    assert source.document_name == "Admission Guide.pdf"
    assert source.page_number == 2
    assert source.chunk_id == "chunk-001"


def test_generate_resolves_multiple_sources(
    answer_generator, mock_llm_client, retrieved_chunks
):
    mock_llm_client.generate.return_value = GeneratedAnswer(
        answer="Complete registration and submit the required documents.",
        cited_chunk_ids=["chunk-001", "chunk-002"],
    ).model_dump_json()

    response = answer_generator.generate(
        question="What is the application process?",
        chunks=retrieved_chunks,
    )

    assert len(response.sources) == 2
    assert [source.chunk_id for source in response.sources] == [
        "chunk-001",
        "chunk-002",
    ]


def test_generate_returns_fallback_when_no_chunks(answer_generator, mock_llm_client):
    response = answer_generator.generate(
        question="What is the application deadline?",
        chunks=[],
    )

    assert response.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert response.sources == []
    assert response.status == "insufficient_evidence"
    mock_llm_client.generate.assert_not_called()


def test_generate_returns_fallback_when_llm_provides_no_citations(
    answer_generator, mock_llm_client, retrieved_chunks
):
    mock_llm_client.generate.return_value = GeneratedAnswer(
        answer="The application deadline is 30 June.",
        cited_chunk_ids=[],
    ).model_dump_json()

    response = answer_generator.generate(
        question="What is the application deadline?",
        chunks=retrieved_chunks,
    )

    assert response.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert response.sources == []
    assert response.status == "insufficient_evidence"


def test_generate_rejects_unknown_citation_ids(
    answer_generator, mock_llm_client, retrieved_chunks
):
    mock_llm_client.generate.return_value = GeneratedAnswer(
        answer="The application deadline is 30 June.",
        cited_chunk_ids=["invented-chunk-id"],
    ).model_dump_json()

    with pytest.raises(
        RuntimeError,
        match="chunk IDs that were not retrieved",
    ):
        answer_generator.generate(
            question="What is the application deadline?",
            chunks=retrieved_chunks,
        )


def test_generate_rejects_invalid_json(
    answer_generator, mock_llm_client, retrieved_chunks
):
    mock_llm_client.generate.return_value = "This is not valid JSON."

    with pytest.raises(
        RuntimeError,
        match="invalid structured response",
    ):
        answer_generator.generate(
            question="How do I register?",
            chunks=retrieved_chunks,
        )


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_generate_rejects_empty_question(
    answer_generator, mock_llm_client, retrieved_chunks, question
):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer_generator.generate(
            question=question,
            chunks=retrieved_chunks,
        )

    mock_llm_client.generate.assert_not_called()
