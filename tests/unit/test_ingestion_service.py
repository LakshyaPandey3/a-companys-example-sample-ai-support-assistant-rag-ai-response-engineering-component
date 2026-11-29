from pathlib import Path
from unittest.mock import Mock, call

import pytest

from app.ingestion.schemas import DocumentChunk, DocumentIndexingResult
from app.ingestion.service import DocumentIndexer


@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            chunk_id="123e4567-e89b-12d3-a456-426614174000",
            document_id="sample-document",
            document_name="sample_handbook.pdf",
            page_number=1,
            text="The application process begins with registration.",
        ),
        DocumentChunk(
            chunk_id="223e4567-e89b-12d3-a456-426614174000",
            document_id="sample-document",
            document_name="sample_handbook.pdf",
            page_number=2,
            text="Applicants must submit their academic certificates.",
        ),
    ]


@pytest.fixture
def indexer(monkeypatch, sample_chunks):
    embedding_model = Mock()
    embedding_model.embed_texts.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    vector_store = Mock()

    monkeypatch.setattr(
        "app.ingestion.service.process_pdf",
        lambda file_path: sample_chunks,
    )

    return DocumentIndexer(
        embedding_model=embedding_model,
        vector_store=vector_store,
    )


def test_index_pdf_returns_indexing_summary(indexer):
    result = indexer.index_pdf(Path("sample_handbook.pdf"))

    assert isinstance(result, DocumentIndexingResult)
    assert result.document_id == "sample-document"
    assert result.document_name == "sample_handbook.pdf"
    assert result.pages_processed == 2
    assert result.chunks_indexed == 2


def test_index_pdf_generates_embeddings_for_all_chunks(
    indexer,
    sample_chunks,
):
    indexer.index_pdf(Path("sample_handbook.pdf"))

    indexer.embedding_model.embed_texts.assert_called_once_with(
        [chunk.text for chunk in sample_chunks]
    )


def test_index_pdf_deletes_only_obsolete_chunks(
    indexer,
    sample_chunks,
):
    indexer.index_pdf(Path("sample_handbook.pdf"))

    indexer.vector_store.delete_obsolete_chunks.assert_called_once_with(
        document_id="sample-document",
        retained_chunk_ids=[chunk.chunk_id for chunk in sample_chunks],
    )

    indexer.vector_store.delete_document.assert_not_called()


def test_index_pdf_stores_chunks_and_embeddings(
    indexer,
    sample_chunks,
):
    indexer.index_pdf(Path("sample_handbook.pdf"))

    indexer.vector_store.add_chunks.assert_called_once_with(
        chunks=sample_chunks,
        embeddings=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
    )


def test_index_pdf_does_not_delete_existing_document_when_empty(
    indexer,
    monkeypatch,
):
    monkeypatch.setattr(
        "app.ingestion.service.process_pdf",
        lambda file_path: [],
    )

    with pytest.raises(ValueError, match="No extractable text"):
        indexer.index_pdf(Path("empty.pdf"))

    indexer.vector_store.delete_obsolete_chunks.assert_not_called()
    indexer.embedding_model.embed_texts.assert_not_called()
    indexer.vector_store.add_chunks.assert_not_called()


def test_index_pdf_rejects_mismatched_embedding_count(indexer):
    indexer.embedding_model.embed_texts.return_value = [
        [0.1, 0.2, 0.3],
    ]

    with pytest.raises(
        RuntimeError,
        match="number of generated embeddings",
    ):
        indexer.index_pdf(Path("sample_handbook.pdf"))

    indexer.vector_store.delete_obsolete_chunks.assert_not_called()
    indexer.vector_store.add_chunks.assert_not_called()


def test_index_pdf_does_not_delete_existing_document_when_embedding_fails(
    indexer,
):
    indexer.embedding_model.embed_texts.side_effect = RuntimeError(
        "Embedding generation failed."
    )

    with pytest.raises(RuntimeError, match="Embedding generation failed"):
        indexer.index_pdf(Path("sample_handbook.pdf"))

    indexer.vector_store.delete_obsolete_chunks.assert_not_called()
    indexer.vector_store.add_chunks.assert_not_called()


def test_index_pdf_stores_new_chunks_before_deleting_obsolete_chunks(
    indexer,
    sample_chunks,
):
    indexer.index_pdf(Path("sample_handbook.pdf"))

    assert indexer.vector_store.method_calls == [
        call.add_chunks(
            chunks=sample_chunks,
            embeddings=[
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
            ],
        ),
        call.delete_obsolete_chunks(
            document_id="sample-document",
            retained_chunk_ids=[chunk.chunk_id for chunk in sample_chunks],
        ),
    ]


def test_index_pdf_does_not_delete_obsolete_chunks_when_storage_fails(
    indexer,
):
    indexer.vector_store.add_chunks.side_effect = RuntimeError("Qdrant upsert failed.")

    with pytest.raises(RuntimeError, match="Qdrant upsert failed"):
        indexer.index_pdf(Path("sample_handbook.pdf"))

    indexer.vector_store.add_chunks.assert_called_once()
    indexer.vector_store.delete_obsolete_chunks.assert_not_called()
