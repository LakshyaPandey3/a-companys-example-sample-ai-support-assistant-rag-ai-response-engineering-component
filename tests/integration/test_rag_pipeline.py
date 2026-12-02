from unittest.mock import Mock

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)
from qdrant_client import QdrantClient

from app.api.routes import get_answer_generator, get_retriever
from app.core.config import settings
from app.embeddings.model import EmbeddingModel
from app.generation.schemas import GeneratedAnswer
from app.generation.service import AnswerGenerator
from app.ingestion.service import DocumentIndexer
from app.main import app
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


def test_end_to_end_rag_api_pipeline(tmp_path):
    """Verify PDF ingestion through the final grounded API response."""

    pdf_path = tmp_path / "applicant_support_guide.pdf"

    writer = PdfWriter()

    create_text_page(
        writer,
        "Applicants must submit academic transcripts and "
        "government issued identity proof during registration.",
        document_id="PL-TEST-RAG-001",
    )

    create_text_page(
        writer,
        "Applicants can contact the admissions office by email "
        "to check their application status.",
    )

    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    qdrant_client = QdrantClient(location=":memory:")

    try:
        embedding_model = EmbeddingModel()

        vector_store = VectorStore(
            collection_name="integration_rag_api_knowledge_base",
            vector_size=settings.embedding_dimensions,
            client=qdrant_client,
        )

        indexer = DocumentIndexer(
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

        indexing_result = indexer.index_pdf(pdf_path)

        assert indexing_result.pages_processed == 2
        assert indexing_result.chunks_indexed >= 2

        retriever = Retriever(
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

        question = (
            "Which educational records and identification "
            "documents must applicants submit?"
        )

        retrieved_chunks = retriever.retrieve(
            question=question,
            limit=3,
        )

        assert retrieved_chunks
        assert retrieved_chunks[0].document_name == ("applicant_support_guide.pdf")
        assert retrieved_chunks[0].page_number == 1

        supporting_chunk = retrieved_chunks[0]

        mock_llm_client = Mock()

        mock_llm_client.generate.return_value = GeneratedAnswer(
            answer=(
                "Applicants must submit academic transcripts "
                "and government-issued identity proof."
            ),
            cited_chunk_ids=[supporting_chunk.chunk_id],
        ).model_dump_json()

        answer_generator = AnswerGenerator(
            llm_client=mock_llm_client,
        )

        app.dependency_overrides[get_retriever] = lambda: retriever
        app.dependency_overrides[get_answer_generator] = lambda: answer_generator

        try:
            with TestClient(app) as test_client:
                response = test_client.post(
                    "/api/v1/chat",
                    json={"question": question},
                )

            assert response.status_code == 200

            data = response.json()

            assert data["answer"] == (
                "Applicants must submit academic transcripts "
                "and government-issued identity proof."
            )
            assert data["status"] == "answered"

            assert data["sources"] == [
                {
                    "document_name": "applicant_support_guide.pdf",
                    "page_number": 1,
                    "chunk_id": supporting_chunk.chunk_id,
                }
            ]

            mock_llm_client.generate.assert_called_once()

        finally:
            app.dependency_overrides.pop(get_retriever, None)
            app.dependency_overrides.pop(get_answer_generator, None)

    finally:
        qdrant_client.close()
