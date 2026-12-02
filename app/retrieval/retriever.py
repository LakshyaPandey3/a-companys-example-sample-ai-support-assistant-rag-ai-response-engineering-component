from app.core.config import settings
from app.embeddings.model import EmbeddingModel
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.query_rewriter import QueryRewriter
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.vector_store import VectorStore


class Retriever:
    """Coordinate query embedding generation and vector similarity search."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        vector_store: VectorStore | None = None,
        query_rewriter: QueryRewriter | None = None,
    ) -> None:
        self.embedding_model = (
            embedding_model if embedding_model is not None else EmbeddingModel()
        )
        self.vector_store = vector_store if vector_store is not None else VectorStore()
        self.query_rewriter = query_rewriter

    def retrieve(
        self,
        question: str,
        limit: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the most relevant document chunks using one query."""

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

    def retrieve_multi_query(
        self,
        question: str,
        limit: int | None = None,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Retrieve and fuse results from the original and rewritten queries."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if rrf_k < 0:
            raise ValueError("RRF constant must be zero or greater.")

        # Keep the final evidence budget consistent with dense retrieval.
        effective_limit = limit if limit is not None else settings.top_k

        query_rewriter = (
            self.query_rewriter if self.query_rewriter is not None else QueryRewriter()
        )

        rewritten_queries = query_rewriter.rewrite(question)

        all_queries = [question.strip(), *rewritten_queries]

        # Remove duplicate queries while preserving their original order.
        unique_queries = []
        seen_queries = set()

        for query in all_queries:
            normalized_query = query.strip()
            query_key = normalized_query.casefold()

            if normalized_query and query_key not in seen_queries:
                unique_queries.append(normalized_query)
                seen_queries.add(query_key)

        query_embeddings = self.embedding_model.embed_texts(unique_queries)

        if len(query_embeddings) != len(unique_queries):
            raise RuntimeError(
                "The number of generated embeddings does not match "
                "the number of retrieval queries."
            )

        ranked_results = []

        for embedding in query_embeddings:
            search_results = self.vector_store.search_chunks(
                query_embedding=embedding,
                limit=effective_limit,
            )

            retrieved_chunks = [
                RetrievedChunk(
                    **result.payload,
                    score=result.score,
                )
                for result in search_results
                if result.payload is not None
            ]

            ranked_results.append(retrieved_chunks)

        fused_results = reciprocal_rank_fusion(
            ranked_results=ranked_results,
            rrf_k=rrf_k,
        )

        return fused_results[:effective_limit]

    def close(self) -> None:
        """Release the vector database client."""
        self.vector_store.client.close()
