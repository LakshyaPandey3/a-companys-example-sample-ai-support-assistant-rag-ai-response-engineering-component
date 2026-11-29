from qdrant_client import QdrantClient

from app.core.config import settings
from app.embeddings.model import EmbeddingModel
from app.ingestion.schemas import DocumentChunk
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import VectorStore


def test_end_to_end_semantic_retrieval():
    client = QdrantClient(location=":memory:")

    try:
        embedding_model = EmbeddingModel()

        vector_store = VectorStore(
            collection_name="integration_test_knowledge_base",
            vector_size=settings.embedding_dimensions,
            client=client,
        )

        chunks = [
            DocumentChunk(
                chunk_id="323e4567-e89b-12d3-a456-426614174000",
                document_id="admission-policy",
                document_name="admission_policy.pdf",
                page_number=2,
                text=(
                    "Applicants must submit academic transcripts "
                    "and government-issued identity proof during "
                    "the application process."
                ),
            ),
            DocumentChunk(
                chunk_id="423e4567-e89b-12d3-a456-426614174000",
                document_id="campus-guide",
                document_name="campus_guide.pdf",
                page_number=4,
                text=(
                    "The campus cafeteria serves breakfast and "
                    "lunch throughout the academic year."
                ),
            ),
            DocumentChunk(
                chunk_id="523e4567-e89b-12d3-a456-426614174000",
                document_id="contact-guide",
                document_name="contact_guide.pdf",
                page_number=1,
                text=(
                    "Applicants can contact the admissions "
                    "office by email to check their application status."
                ),
            ),
        ]

        document_embeddings = embedding_model.embed_texts(
            [chunk.text for chunk in chunks]
        )

        vector_store.add_chunks(
            chunks=chunks,
            embeddings=document_embeddings,
        )

        retriever = Retriever(
            embedding_model=embedding_model,
            vector_store=vector_store,
        )

        results = retriever.retrieve(
            "Which educational records and identification documents are required?",
            limit=3,
        )

        assert len(results) > 0
        assert results[0].document_name == "admission_policy.pdf"
        assert results[0].page_number == 2
        assert "academic transcripts" in results[0].text
        assert isinstance(results[0].score, float)

    finally:
        client.close()
