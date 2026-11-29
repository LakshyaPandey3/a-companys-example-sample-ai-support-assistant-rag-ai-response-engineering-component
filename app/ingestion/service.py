from pathlib import Path

from app.embeddings.model import EmbeddingModel
from app.ingestion.pipeline import process_pdf
from app.ingestion.schemas import DocumentIndexingResult
from app.retrieval.vector_store import VectorStore


class DocumentIndexer:
    """Coordinate PDF processing, embedding generation, and vector storage."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_store = vector_store or VectorStore()

    def index_pdf(self, file_path: Path) -> DocumentIndexingResult:
        """Process a PDF and store its chunks as searchable vectors."""

        chunks = process_pdf(file_path)

        if not chunks:
            raise ValueError(f"No extractable text found in PDF: {file_path.name}")

        embeddings = self.embedding_model.embed_texts([chunk.text for chunk in chunks])

        if len(embeddings) != len(chunks):
            raise RuntimeError(
                "The number of generated embeddings does not match "
                "the number of document chunks."
            )

        self.vector_store.add_chunks(
            chunks=chunks,
            embeddings=embeddings,
        )

        self.vector_store.delete_obsolete_chunks(
            document_id=chunks[0].document_id,
            retained_chunk_ids=[chunk.chunk_id for chunk in chunks],
        )

        return DocumentIndexingResult(
            document_id=chunks[0].document_id,
            document_name=chunks[0].document_name,
            pages_processed=len({chunk.page_number for chunk in chunks}),
            chunks_indexed=len(chunks),
        )
