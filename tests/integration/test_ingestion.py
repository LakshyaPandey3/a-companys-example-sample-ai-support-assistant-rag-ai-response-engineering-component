from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)
from qdrant_client import QdrantClient

from app.core.config import settings
from app.embeddings.model import EmbeddingModel
from app.ingestion.service import DocumentIndexer
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import VectorStore


def create_text_page(writer, text, document_id=None):
    """Add a PDF page containing extractable text."""

    if document_id is not None:
        text = f"{document_id} | Version 1.0 {text}"

    page = writer.add_blank_page(width=300, height=300)

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )

    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {
                    NameObject("/F1"): font,
                }
            )
        }
    )

    content = DecodedStreamObject()
    content.set_data(f"BT /F1 12 Tf 50 250 Td ({text}) Tj ET".encode("ascii"))

    page[NameObject("/Contents")] = content


def test_end_to_end_document_indexing_and_retrieval(tmp_path):
    """Verify PDF ingestion, embedding, storage, and semantic retrieval."""

    pdf_path = tmp_path / "applicant_support_guide.pdf"

    writer = PdfWriter()

    create_text_page(
        writer,
        "Applicants must submit academic transcripts and "
        "government issued identity proof during registration.",
        document_id="PL-TEST-INGEST-001",
    )

    create_text_page(
        writer,
        "Applicants can contact the admissions office by email "
        "to check their application status.",
    )

    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    client = QdrantClient(location=":memory:")

    try:
        embedding_model = EmbeddingModel()

        vector_store = VectorStore(
            collection_name="integration_ingestion_knowledge_base",
            vector_size=settings.embedding_dimensions,
            client=client,
        )

        indexer = DocumentIndexer(
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

        indexing_result = indexer.index_pdf(pdf_path)

        assert indexing_result.document_id == "PL-TEST-INGEST-001"
        assert indexing_result.document_name == "applicant_support_guide.pdf"
        assert indexing_result.pages_processed == 2
        assert indexing_result.chunks_indexed >= 2

        stored_count = client.count(
            collection_name=vector_store.collection_name,
            exact=True,
        )

        assert stored_count.count == indexing_result.chunks_indexed

        retriever = Retriever(
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

        results = retriever.retrieve(
            "Which educational records and identity documents must applicants submit?",
            limit=3,
        )

        assert len(results) > 0
        assert results[0].document_name == "applicant_support_guide.pdf"
        assert results[0].page_number == 1
        assert "academic transcripts" in results[0].text.lower()
        assert isinstance(results[0].score, float)

    finally:
        client.close()


def test_end_to_end_document_reindexing_removes_obsolete_chunks(tmp_path):
    """Verify that re-indexing replaces outdated document chunks."""

    pdf_path = tmp_path / "applicant_support_guide.pdf"

    client = QdrantClient(location=":memory:")

    try:
        embedding_model = EmbeddingModel()

        vector_store = VectorStore(
            collection_name="integration_reindexing_knowledge_base",
            vector_size=settings.embedding_dimensions,
            client=client,
        )

        indexer = DocumentIndexer(
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

        retriever = Retriever(
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

        # First version of the PDF.
        first_writer = PdfWriter()

        create_text_page(
            first_writer,
            "Applicants must submit academic transcripts "
            "during the initial registration process.",
            document_id="PL-TEST-REINDEX-001",
        )

        with pdf_path.open("wb") as pdf_file:
            first_writer.write(pdf_file)

        first_result = indexer.index_pdf(pdf_path)

        assert first_result.chunks_indexed >= 1

        first_points, _ = client.scroll(
            collection_name=vector_store.collection_name,
            limit=100,
            with_payload=True,
        )

        old_chunk_ids = {point.id for point in first_points}

        assert len(old_chunk_ids) == first_result.chunks_indexed

        # Replace the PDF content with a new version.
        second_writer = PdfWriter()

        create_text_page(
            second_writer,
            "Applicants can track scholarship payment schedules "
            "through the student finance portal.",
            document_id="PL-TEST-REINDEX-001",
        )

        with pdf_path.open("wb") as pdf_file:
            second_writer.write(pdf_file)

        second_result = indexer.index_pdf(pdf_path)

        assert second_result.document_id == first_result.document_id
        assert second_result.document_name == first_result.document_name
        assert second_result.pages_processed == 1

        second_points, _ = client.scroll(
            collection_name=vector_store.collection_name,
            limit=100,
            with_payload=True,
        )

        new_chunk_ids = {point.id for point in second_points}

        # Verify that obsolete chunks have been removed.
        assert old_chunk_ids.isdisjoint(new_chunk_ids)

        # Verify that the replacement document is stored.
        assert len(new_chunk_ids) == second_result.chunks_indexed

        stored_texts = [point.payload["text"] for point in second_points]

        assert any(
            "scholarship payment schedules" in text.lower() for text in stored_texts
        )

        assert not any("academic transcripts" in text.lower() for text in stored_texts)

        # Verify that the replacement content is searchable.
        results = retriever.retrieve(
            "How can applicants track scholarship payment schedules?",
            limit=3,
        )

        assert len(results) > 0
        assert any(
            "scholarship payment schedules" in result.text.lower() for result in results
        )

    finally:
        client.close()
