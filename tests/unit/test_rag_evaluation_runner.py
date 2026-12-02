from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts import run_rag_evaluation


def test_unsupported_strategy_is_rejected_before_loading_dataset(monkeypatch):
    def fail_if_called():
        pytest.fail("Dataset should not load for an unsupported strategy.")

    monkeypatch.setattr(run_rag_evaluation, "load_dataset", fail_if_called)

    with pytest.raises(
        ValueError,
        match="Unsupported retrieval strategy: invalid",
    ):
        run_rag_evaluation.run_evaluation(
            top_k=5,
            collection_name="support_knowledge_base",
            strategy="invalid",
        )


def test_dense_strategy_uses_standard_retrieval(monkeypatch):
    dataset = {
        "dataset_metadata": {
            "dataset_name": "PurpleLotus RAG Evaluation",
            "version": "1.0.0",
        },
        "evaluation_cases": [
            {
                "question_id": "TEST-001",
                "category": "direct_retrieval",
                "difficulty": "easy",
                "question": "What is the program duration?",
                "answerable": True,
                "expected_evidence": [
                    {
                        "document_id": "PL-PROG-001",
                        "page_numbers": [1],
                    }
                ],
                "expected_behavior": "Answer using retrieved evidence.",
            }
        ],
    }

    monkeypatch.setattr(
        run_rag_evaluation,
        "load_dataset",
        lambda: dataset,
    )

    fake_qdrant_client = MagicMock()
    fake_qdrant_client.collection_exists.return_value = True

    monkeypatch.setattr(
        run_rag_evaluation,
        "QdrantClient",
        lambda **kwargs: fake_qdrant_client,
    )

    fake_retrieval_client = MagicMock()

    fake_vector_store = SimpleNamespace(
        client=fake_retrieval_client,
    )

    monkeypatch.setattr(
        run_rag_evaluation,
        "VectorStore",
        lambda **kwargs: fake_vector_store,
    )

    fake_chunk = SimpleNamespace(
        document_id="PL-PROG-001",
        document_name="02_program_catalog.pdf",
        page_number=1,
        score=0.85,
    )

    fake_retriever = MagicMock()
    fake_retriever.vector_store = fake_vector_store
    fake_retriever.retrieve.return_value = [fake_chunk]

    retriever_constructor = MagicMock(return_value=fake_retriever)

    monkeypatch.setattr(
        run_rag_evaluation,
        "Retriever",
        retriever_constructor,
    )

    query_rewriter_constructor = MagicMock()

    monkeypatch.setattr(
        run_rag_evaluation,
        "CachedQueryRewriter",
        query_rewriter_constructor,
    )

    report = run_rag_evaluation.run_evaluation(
        top_k=5,
        collection_name="support_knowledge_base",
        strategy="dense",
    )

    fake_retriever.retrieve.assert_called_once_with(
        question="What is the program duration?",
        limit=5,
    )

    fake_retriever.retrieve_multi_query.assert_not_called()
    query_rewriter_constructor.assert_not_called()

    assert report["configuration"]["retrieval_strategy"] == "dense"
    assert report["configuration"]["query_rewrite_model"] is None
    assert report["configuration"]["query_cache_hits"] == 0
    assert report["configuration"]["query_cache_misses"] == 0

    assert report["summary"]["case_count"] == 1
    assert report["summary"]["hit_count"] == 1

    fake_qdrant_client.close.assert_called_once()
    fake_retrieval_client.close.assert_called_once()


def test_multi_query_strategy_uses_cached_query_rewriter(monkeypatch):
    dataset = {
        "dataset_metadata": {
            "dataset_name": "PurpleLotus RAG Evaluation",
            "version": "1.0.0",
        },
        "evaluation_cases": [
            {
                "question_id": "TEST-002",
                "category": "direct_retrieval",
                "difficulty": "easy",
                "question": "What is the program duration?",
                "answerable": True,
                "expected_evidence": [
                    {
                        "document_id": "PL-PROG-001",
                        "page_numbers": [1],
                    }
                ],
                "expected_behavior": "Answer using retrieved evidence.",
            }
        ],
    }

    monkeypatch.setattr(
        run_rag_evaluation,
        "load_dataset",
        lambda: dataset,
    )

    fake_qdrant_client = MagicMock()
    fake_qdrant_client.collection_exists.return_value = True

    monkeypatch.setattr(
        run_rag_evaluation,
        "QdrantClient",
        lambda **kwargs: fake_qdrant_client,
    )

    fake_retrieval_client = MagicMock()

    fake_vector_store = SimpleNamespace(
        client=fake_retrieval_client,
    )

    monkeypatch.setattr(
        run_rag_evaluation,
        "VectorStore",
        lambda **kwargs: fake_vector_store,
    )

    fake_chunk = SimpleNamespace(
        document_id="PL-PROG-001",
        document_name="02_program_catalog.pdf",
        page_number=1,
        score=0.90,
    )

    fake_query_rewriter = SimpleNamespace(
        cache_hits=3,
        cache_misses=1,
    )

    query_rewriter_constructor = MagicMock(
        return_value=fake_query_rewriter,
    )

    monkeypatch.setattr(
        run_rag_evaluation,
        "CachedQueryRewriter",
        query_rewriter_constructor,
    )

    fake_retriever = MagicMock()
    fake_retriever.vector_store = fake_vector_store
    fake_retriever.retrieve_multi_query.return_value = [fake_chunk]

    retriever_constructor = MagicMock(return_value=fake_retriever)

    monkeypatch.setattr(
        run_rag_evaluation,
        "Retriever",
        retriever_constructor,
    )

    report = run_rag_evaluation.run_evaluation(
        top_k=5,
        collection_name="support_knowledge_base",
        strategy="multi_query",
    )

    query_rewriter_constructor.assert_called_once_with(
        cache_path=(
            run_rag_evaluation.PROJECT_ROOT / "storage" / "query_rewrite_cache.json"
        ),
        model_name=run_rag_evaluation.settings.llm_model,
    )

    retriever_constructor.assert_called_once_with(
        vector_store=fake_vector_store,
        query_rewriter=fake_query_rewriter,
    )

    fake_retriever.retrieve_multi_query.assert_called_once_with(
        question="What is the program duration?",
        limit=5,
    )

    fake_retriever.retrieve.assert_not_called()

    assert report["configuration"]["retrieval_strategy"] == "multi_query"
    assert (
        report["configuration"]["query_rewrite_model"]
        == run_rag_evaluation.settings.llm_model
    )
    assert report["configuration"]["query_cache_hits"] == 3
    assert report["configuration"]["query_cache_misses"] == 1

    assert report["summary"]["case_count"] == 1
    assert report["summary"]["hit_count"] == 1

    fake_qdrant_client.close.assert_called_once()
    fake_retrieval_client.close.assert_called_once()


def test_missing_collection_raises_error_and_closes_client(monkeypatch):
    monkeypatch.setattr(
        run_rag_evaluation,
        "load_dataset",
        lambda: {
            "dataset_metadata": {},
            "evaluation_cases": [],
        },
    )

    fake_client = MagicMock()
    fake_client.collection_exists.return_value = False

    monkeypatch.setattr(
        run_rag_evaluation,
        "QdrantClient",
        lambda **kwargs: fake_client,
    )

    with pytest.raises(
        ValueError,
        match="Qdrant collection does not exist: missing_collection",
    ):
        run_rag_evaluation.run_evaluation(
            top_k=5,
            collection_name="missing_collection",
            strategy="dense",
        )

    fake_client.close.assert_called_once()


def test_markdown_report_includes_retrieval_strategy_and_cache_metadata():
    report = {
        "run_timestamp_utc": "2026-12-02T12:00:00+00:00",
        "dataset": {
            "dataset_name": "PurpleLotus RAG Evaluation",
            "version": "1.0.0",
        },
        "total_questions": 1,
        "top_k": 5,
        "configuration": {
            "retrieval_strategy": "multi_query",
            "qdrant_collection": "support_knowledge_base",
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "embedding_dimensions": 384,
            "query_rewrite_model": "openai/gpt-oss-120b",
            "query_cache_hits": 3,
            "query_cache_misses": 1,
        },
        "summary": {
            "case_count": 1,
            "hit_count": 1,
            "hit_rate": 1.0,
            "mean_evidence_coverage": 1.0,
            "mean_document_coverage": 1.0,
            "mrr": 1.0,
        },
        "groups": {
            "answerable": {
                "case_count": 1,
                "hit_count": 1,
                "hit_rate": 1.0,
                "mean_evidence_coverage": 1.0,
                "mean_document_coverage": 1.0,
                "mrr": 1.0,
            },
            "policy_boundary": {
                "case_count": 0,
                "hit_count": 0,
                "hit_rate": None,
                "mean_evidence_coverage": None,
                "mean_document_coverage": None,
                "mrr": None,
            },
        },
        "categories": {},
        "results": [
            {
                "question_id": "TEST-003",
                "category": "direct_retrieval",
                "evaluation_group": "answerable",
                "evidence_hit": True,
                "evidence_coverage": 1.0,
                "first_relevant_rank": 1,
                "retrieved": [
                    {
                        "document_id": "PL-PROG-001",
                        "document_name": "02_program_catalog.pdf",
                        "page_number": 1,
                        "score": 0.90,
                    }
                ],
            }
        ],
    }

    markdown = run_rag_evaluation.build_markdown_report(report)

    assert "- Retrieval strategy: multi_query" in markdown
    assert "- Query rewrite model: openai/gpt-oss-120b" in markdown
    assert "- Query rewrite cache hits: 3" in markdown
    assert "- Query rewrite cache misses: 1" in markdown
