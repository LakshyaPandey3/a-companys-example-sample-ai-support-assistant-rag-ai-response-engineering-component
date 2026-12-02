from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.ingestion.schemas import DocumentChunk


class VectorStore:
    """Manage local or cloud-based vector storage using Qdrant."""

    COLLECTION_NAME = "support_knowledge_base"

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        vector_size: int | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = (
            vector_size if vector_size is not None else settings.embedding_dimensions
        )

        if self.vector_size <= 0:
            raise ValueError("Vector size must be greater than zero.")

        if client is not None:
            self.client = client
        elif settings.qdrant_url:
            api_key = (
                settings.qdrant_api_key.get_secret_value()
                if settings.qdrant_api_key is not None
                else None
            )

            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=api_key,
            )
        else:
            settings.qdrant_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            self.client = QdrantClient(path=str(settings.qdrant_path))

        self._ensure_collection()
        self._ensure_payload_indexes()

    def _ensure_collection(self) -> None:
        """Create the collection or validate its existing vector configuration."""

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        collection_info = self.client.get_collection(self.collection_name)
        vector_config = collection_info.config.params.vectors

        if not isinstance(vector_config, models.VectorParams):
            raise TypeError(
                "The collection must use a single dense vector configuration."
            )

        if vector_config.size != self.vector_size:
            raise ValueError(
                f"Collection vector dimension mismatch: "
                f"expected {self.vector_size}, received {vector_config.size}."
            )

        if vector_config.distance != models.Distance.COSINE:
            raise ValueError(
                "Collection distance metric mismatch: "
                f"expected {models.Distance.COSINE}, "
                f"received {vector_config.distance}."
            )

    def _ensure_payload_indexes(self) -> None:
        """Create keyword indexes required by document-level filtering."""

        collection_info = self.client.get_collection(self.collection_name)
        existing_indexes = collection_info.payload_schema

        for field_name in ("document_id", "chunk_id"):
            if field_name not in existing_indexes:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Store document chunks and their corresponding embedding vectors."""

        if len(chunks) != len(embeddings):
            raise ValueError(
                "The number of chunks must match the number of embeddings."
            )

        if not chunks:
            return

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Chunk IDs must be unique within an indexing batch.")

        points = []

        for chunk, embedding in zip(chunks, embeddings):
            if len(embedding) != self.vector_size:
                raise ValueError(
                    f"Expected embedding dimension {self.vector_size}, "
                    f"received {len(embedding)}."
                )

            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector=embedding,
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "document_name": chunk.document_name,
                        "page_number": chunk.page_number,
                        "text": chunk.text,
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def delete_document(self, document_id: str) -> None:
        """Delete all stored chunks belonging to a document."""

        if not document_id.strip():
            raise ValueError("Document ID cannot be empty.")

        document_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=document_filter,
            wait=True,
        )

    def delete_obsolete_chunks(
        self,
        document_id: str,
        retained_chunk_ids: list[str],
    ) -> None:
        """Delete outdated chunks while retaining the newly indexed chunks."""

        if not document_id.strip():
            raise ValueError("Document ID cannot be empty.")

        if not retained_chunk_ids:
            raise ValueError("At least one retained chunk ID is required.")

        obsolete_chunks_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ],
            must_not=[
                models.FieldCondition(
                    key="chunk_id",
                    match=models.MatchAny(any=retained_chunk_ids),
                )
            ],
        )

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=obsolete_chunks_filter,
            wait=True,
        )

    def search_chunks(
        self,
        query_embedding: list[float],
        limit: int | None = None,
    ) -> list[models.ScoredPoint]:
        """Find the most relevant document chunks using vector similarity."""

        if len(query_embedding) != self.vector_size:
            raise ValueError(
                f"Expected query embedding dimension {self.vector_size}, "
                f"received {len(query_embedding)}."
            )

        search_limit = limit if limit is not None else settings.top_k

        if search_limit <= 0:
            raise ValueError("Search limit must be greater than zero.")

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=search_limit,
            with_payload=True,
        )

        return results.points
