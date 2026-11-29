from app.ingestion.schemas import DocumentChunk


class RetrievedChunk(DocumentChunk):
    """A document chunk returned by semantic search with its relevance score."""

    score: float
