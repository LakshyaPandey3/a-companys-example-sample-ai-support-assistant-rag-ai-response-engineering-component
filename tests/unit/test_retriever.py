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


def test_retrieve_multi_query_generates_original_and_rewritten_embeddings(
    sample_chunk,
):
    embedding_model = Mock()
    embedding_model.embed_texts.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
    ]

    vector_store = Mock()
    vector_store.search_chunks.return_value = []

    query_rewriter = Mock()
    query_rewriter.rewrite.return_value = [
        "Application registration requirements",
        "Steps for submitting an application",
    ]

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        query_rewriter=query_rewriter,
    )

    retriever.retrieve_multi_query("How do I apply?")

    query_rewriter.rewrite.assert_called_once_with("How do I apply?")

    embedding_model.embed_texts.assert_called_once_with(
        [
            "How do I apply?",
            "Application registration requirements",
            "Steps for submitting an application",
        ]
    )


def test_retrieve_multi_query_searches_each_embedding(
    sample_chunk,
):
    embedding_model = Mock()
    embedding_model.embed_texts.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
    ]

    vector_store = Mock()
    vector_store.search_chunks.return_value = []

    query_rewriter = Mock()
    query_rewriter.rewrite.return_value = [
        "Application requirements",
        "Application submission steps",
    ]

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        query_rewriter=query_rewriter,
    )

    retriever.retrieve_multi_query(
        "How do I apply?",
        limit=10,
    )

    assert vector_store.search_chunks.call_count == 3

    assert vector_store.search_chunks.call_args_list[0].kwargs == {
        "query_embedding": [0.1, 0.2, 0.3],
        "limit": 10,
    }

    assert vector_store.search_chunks.call_args_list[1].kwargs == {
        "query_embedding": [0.4, 0.5, 0.6],
        "limit": 10,
    }

    assert vector_store.search_chunks.call_args_list[2].kwargs == {
        "query_embedding": [0.7, 0.8, 0.9],
        "limit": 10,
    }


def test_retrieve_multi_query_fuses_duplicate_chunks(sample_chunk):
    embedding_model = Mock()
    embedding_model.embed_texts.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
    ]

    def make_result(score):
        result = Mock()
        result.payload = sample_chunk.model_dump()
        result.score = score
        return result

    vector_store = Mock()
    vector_store.search_chunks.side_effect = [
        [make_result(0.80)],
        [make_result(0.95)],
        [make_result(0.85)],
    ]

    query_rewriter = Mock()
    query_rewriter.rewrite.return_value = [
        "Application registration requirements",
        "Application submission steps",
    ]

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        query_rewriter=query_rewriter,
    )

    results = retriever.retrieve_multi_query("How do I apply?")

    assert len(results) == 1
    assert results[0].chunk_id == sample_chunk.chunk_id
    assert results[0].score == 0.95
    assert results[0].fusion_score == pytest.approx(3 / 61)


def test_retrieve_multi_query_removes_duplicate_queries():
    embedding_model = Mock()
    embedding_model.embed_texts.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    vector_store = Mock()
    vector_store.search_chunks.return_value = []

    query_rewriter = Mock()
    query_rewriter.rewrite.return_value = [
        "How do I apply?",
        "Application submission steps",
    ]

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        query_rewriter=query_rewriter,
    )

    retriever.retrieve_multi_query("How do I apply?")

    embedding_model.embed_texts.assert_called_once_with(
        [
            "How do I apply?",
            "Application submission steps",
        ]
    )

    assert vector_store.search_chunks.call_count == 2


def test_retrieve_multi_query_rejects_empty_question():
    embedding_model = Mock()
    vector_store = Mock()
    query_rewriter = Mock()

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        query_rewriter=query_rewriter,
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        retriever.retrieve_multi_query("   ")

    query_rewriter.rewrite.assert_not_called()
    embedding_model.embed_texts.assert_not_called()
    vector_store.search_chunks.assert_not_called()


def test_retrieve_multi_query_rejects_embedding_count_mismatch():
    embedding_model = Mock()
    embedding_model.embed_texts.return_value = [[0.1, 0.2, 0.3]]

    vector_store = Mock()

    query_rewriter = Mock()
    query_rewriter.rewrite.return_value = [
        "Application requirements",
        "Application submission steps",
    ]

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        query_rewriter=query_rewriter,
    )

    with pytest.raises(
        RuntimeError,
        match="number of generated embeddings",
    ):
        retriever.retrieve_multi_query("How do I apply?")

    vector_store.search_chunks.assert_not_called()


def test_retrieve_multi_query_limits_final_fused_results(sample_chunk):
    embedding_model = Mock()
    embedding_model.embed_texts.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
    ]

    def make_result(index):
        chunk = sample_chunk.model_copy(
            update={
                "chunk_id": f"123e4567-e89b-12d3-a456-42661417400{index}",
                "text": f"Unique policy content {index}.",
            }
        )

        result = Mock()
        result.payload = chunk.model_dump()
        result.score = 0.90 - index * 0.01
        return result

    vector_store = Mock()
    vector_store.search_chunks.side_effect = [
        [make_result(1), make_result(2), make_result(3)],
        [make_result(4), make_result(5), make_result(6)],
        [make_result(7), make_result(8), make_result(9)],
    ]

    query_rewriter = Mock()
    query_rewriter.rewrite.return_value = [
        "Application eligibility requirements",
        "Application submission procedure",
    ]

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        query_rewriter=query_rewriter,
    )

    results = retriever.retrieve_multi_query(
        "How do I apply?",
        limit=2,
    )

    assert len(results) == 2

    for call in vector_store.search_chunks.call_args_list:
        assert call.kwargs["limit"] == 2


def test_retrieve_multi_query_uses_configured_default_limit(
    sample_chunk,
    monkeypatch,
):
    monkeypatch.setattr("app.retrieval.retriever.settings.top_k", 2)

    embedding_model = Mock()
    embedding_model.embed_texts.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9],
    ]

    def make_result(index):
        chunk = sample_chunk.model_copy(
            update={
                "chunk_id": f"123e4567-e89b-12d3-a456-42661417400{index}",
                "text": f"Unique policy content {index}.",
            }
        )

        result = Mock()
        result.payload = chunk.model_dump()
        result.score = 0.90 - index * 0.01
        return result

    vector_store = Mock()
    vector_store.search_chunks.side_effect = [
        [make_result(1), make_result(2)],
        [make_result(3), make_result(4)],
        [make_result(5), make_result(6)],
    ]

    query_rewriter = Mock()
    query_rewriter.rewrite.return_value = [
        "Application eligibility requirements",
        "Application submission procedure",
    ]

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store,
        query_rewriter=query_rewriter,
    )

    results = retriever.retrieve_multi_query("How do I apply?")

    assert len(results) == 2

    for call in vector_store.search_chunks.call_args_list:
        assert call.kwargs["limit"] == 2


def test_retrieve_multi_query_rejects_negative_rrf_before_rewriting():
    query_rewriter = Mock()

    retriever = Retriever(
        embedding_model=Mock(),
        vector_store=Mock(),
        query_rewriter=query_rewriter,
    )

    with pytest.raises(ValueError, match="RRF constant must be zero or greater"):
        retriever.retrieve_multi_query(
            "How do I apply?",
            rrf_k=-1,
        )

    query_rewriter.rewrite.assert_not_called()
