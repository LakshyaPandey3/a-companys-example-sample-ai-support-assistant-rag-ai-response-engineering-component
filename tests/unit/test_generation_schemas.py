import pytest
from pydantic import ValidationError

from app.generation.schemas import GeneratedAnswer


def test_generated_answer_accepts_valid_data():
    result = GeneratedAnswer(
        answer="Registration begins online.",
        cited_chunk_ids=["chunk-1", "chunk-2"],
    )

    assert result.answer == "Registration begins online."
    assert result.cited_chunk_ids == ["chunk-1", "chunk-2"]


def test_generated_answer_defaults_to_empty_citations():
    result = GeneratedAnswer(answer="I cannot determine that from the evidence.")

    assert result.cited_chunk_ids == []


def test_generated_answer_rejects_empty_answer():
    with pytest.raises(ValidationError):
        GeneratedAnswer(answer="")


def test_generated_answer_rejects_empty_citation_id():
    with pytest.raises(ValidationError, match="Citation identifiers cannot be empty"):
        GeneratedAnswer(
            answer="Registration begins online.",
            cited_chunk_ids=["chunk-1", " "],
        )


def test_generated_answer_rejects_duplicate_citation_ids():
    with pytest.raises(ValidationError, match="Citation identifiers must be unique"):
        GeneratedAnswer(
            answer="Registration begins online.",
            cited_chunk_ids=["chunk-1", "chunk-1"],
        )
