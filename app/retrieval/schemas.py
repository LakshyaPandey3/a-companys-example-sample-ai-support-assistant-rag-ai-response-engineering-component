from app.ingestion.schemas import DocumentChunk


class RetrievedChunk(DocumentChunk):
    """A retrieved document chunk with similarity and optional fusion scores."""

    score: float
    fusion_score: float | None = None
