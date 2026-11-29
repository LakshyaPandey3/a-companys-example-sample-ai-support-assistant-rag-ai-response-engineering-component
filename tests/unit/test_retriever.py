from unittest.mock import Mock

import pytest

from app.ingestion.schemas import DocumentChunk
from app.retrieval.retriever import Retriever


@pytest.fixture
def sample_chunk():
    return DocumentChunk(
        chunk_id="123e4567-e89b-12d3-a456-426614174000",
        document_id="sample-document",
        document_name="sample_handbook.pdf",
        page_number=1,
        text="The application process begins with registration.",
    )


@pytest.fixture
def retriever(sample_chunk):
    embedding_model = Mock()
    embedding_model.embed_texts.return_value = [[0.1, 0.2, 0.3]]

    search_result = Mock()
    search_result.payload = sample_chunk.model_dump()
    search_result.score = 0.95

    vector_store = Mock()
    vector_store.search_chunks.return_value = [search_result]

    return Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )


def test_retrieve_generates_query_embedding(retriever):
    retriever.retrieve("How do I apply?")

    retriever.embedding_model.embed_texts.assert_called_once_with(["How do I apply?"])


def test_retrieve_searches_vector_store(retriever):
    retriever.retrieve("How do I apply?")

    retriever.vector_store.search_chunks.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        limit=None,
    )


def test_retrieve_returns_document_metadata_and_score(retriever):
    results = retriever.retrieve("How do I apply?")

    assert len(results) == 1
    assert results[0].document_name == "sample_handbook.pdf"
    assert results[0].page_number == 1
    assert results[0].text == "The application process begins with registration."
    assert results[0].score == 0.95


def test_retrieve_passes_custom_limit_to_vector_store(retriever):
    retriever.retrieve("How do I apply?", limit=3)

    retriever.vector_store.search_chunks.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        limit=3,
    )


def test_retrieve_rejects_empty_question(retriever):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        retriever.retrieve("   ")

    retriever.embedding_model.embed_texts.assert_not_called()
    retriever.vector_store.search_chunks.assert_not_called()


def test_retrieve_handles_missing_embedding(retriever):
    retriever.embedding_model.embed_texts.return_value = []

    with pytest.raises(RuntimeError, match="Failed to generate"):
        retriever.retrieve("How do I apply?")

    retriever.vector_store.search_chunks.assert_not_called()


def test_retrieve_handles_empty_search_results(retriever):
    retriever.vector_store.search_chunks.return_value = []

    results = retriever.retrieve("How do I apply?")

    assert results == []
