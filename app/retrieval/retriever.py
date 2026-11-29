from app.embeddings.model import EmbeddingModel
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.vector_store import VectorStore


class Retriever:
    """Coordinate query embedding generation and vector similarity search."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_store = vector_store or VectorStore()

    def retrieve(
        self,
        question: str,
        limit: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the most relevant document chunks for a question."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        query_embeddings = self.embedding_model.embed_texts([question])

        if not query_embeddings:
            raise RuntimeError("Failed to generate the question embedding.")

        results = self.vector_store.search_chunks(
            query_embedding=query_embeddings[0],
            limit=limit,
        )

        return [
            RetrievedChunk(
                **result.payload,
                score=result.score,
            )
            for result in results
            if result.payload is not None
        ]
