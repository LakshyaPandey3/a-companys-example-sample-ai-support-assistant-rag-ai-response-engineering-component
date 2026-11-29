import pytest
from qdrant_client import QdrantClient, models

from app.ingestion.schemas import DocumentChunk
from app.retrieval.vector_store import VectorStore


@pytest.fixture
def vector_store():
    """Provide an isolated in-memory Qdrant instance for each test."""
    client = QdrantClient(location=":memory:")
    store = VectorStore(
        collection_name="test_knowledge_base",
        vector_size=3,
        client=client,
    )

    yield store

    client.close()


def create_sample_chunk() -> DocumentChunk:
    """Create a sample document chunk for testing."""
    return DocumentChunk(
        chunk_id="123e4567-e89b-12d3-a456-426614174000",
        document_id="sample-document",
        document_name="sample_handbook.pdf",
        page_number=1,
        text="The application process begins with registration.",
    )


def test_collection_is_created(vector_store):
    assert vector_store.client.collection_exists(vector_store.collection_name)


def test_add_chunks_stores_vectors_and_metadata(vector_store):
    chunk = create_sample_chunk()
    embedding = [0.1, 0.2, 0.3]

    vector_store.add_chunks(
        chunks=[chunk],
        embeddings=[embedding],
    )

    result = vector_store.client.query_points(
        collection_name=vector_store.collection_name,
        query=embedding,
        limit=1,
        with_payload=True,
    )

    assert len(result.points) == 1

    stored_point = result.points[0]

    assert stored_point.id == chunk.chunk_id
    assert stored_point.payload["chunk_id"] == chunk.chunk_id
    assert stored_point.payload["document_id"] == chunk.document_id
    assert stored_point.payload["document_name"] == chunk.document_name
    assert stored_point.payload["page_number"] == chunk.page_number
    assert stored_point.payload["text"] == chunk.text


def test_add_chunks_rejects_mismatched_input_lengths(vector_store):
    chunk = create_sample_chunk()

    with pytest.raises(ValueError, match="number of chunks"):
        vector_store.add_chunks(
            chunks=[chunk],
            embeddings=[],
        )


def test_add_chunks_rejects_incorrect_embedding_dimensions(vector_store):
    chunk = create_sample_chunk()

    with pytest.raises(ValueError, match="Expected embedding dimension"):
        vector_store.add_chunks(
            chunks=[chunk],
            embeddings=[[0.1, 0.2]],
        )


def test_add_chunks_handles_empty_input(vector_store):
    vector_store.add_chunks(
        chunks=[],
        embeddings=[],
    )

    result = vector_store.client.count(
        collection_name=vector_store.collection_name,
        exact=True,
    )

    assert result.count == 0


def test_search_chunks_returns_most_relevant_results(vector_store):
    first_chunk = create_sample_chunk()

    second_chunk = DocumentChunk(
        chunk_id="223e4567-e89b-12d3-a456-426614174000",
        document_id="another-document",
        document_name="admission_guide.pdf",
        page_number=2,
        text="Applicants must submit their academic certificates.",
    )

    vector_store.add_chunks(
        chunks=[first_chunk, second_chunk],
        embeddings=[
            [0.1, 0.2, 0.3],
            [0.9, 0.1, 0.1],
        ],
    )

    results = vector_store.search_chunks(
        query_embedding=[0.1, 0.2, 0.3],
        limit=1,
    )

    assert len(results) == 1
    assert results[0].id == first_chunk.chunk_id
    assert results[0].payload["document_name"] == "sample_handbook.pdf"


def test_search_chunks_returns_payload_and_score(vector_store):
    chunk = create_sample_chunk()
    embedding = [0.1, 0.2, 0.3]

    vector_store.add_chunks(
        chunks=[chunk],
        embeddings=[embedding],
    )

    results = vector_store.search_chunks(
        query_embedding=embedding,
    )

    assert len(results) == 1
    assert results[0].payload["text"] == chunk.text
    assert isinstance(results[0].score, float)


def test_search_chunks_rejects_incorrect_query_dimensions(vector_store):
    with pytest.raises(ValueError, match="Expected query embedding dimension"):
        vector_store.search_chunks(
            query_embedding=[0.1, 0.2],
        )


def test_search_chunks_rejects_non_positive_limit(vector_store):
    with pytest.raises(ValueError, match="Search limit"):
        vector_store.search_chunks(
            query_embedding=[0.1, 0.2, 0.3],
            limit=0,
        )


def test_delete_document_removes_all_its_chunks(vector_store):
    first_chunk = create_sample_chunk()

    second_chunk = DocumentChunk(
        chunk_id="223e4567-e89b-12d3-a456-426614174000",
        document_id="sample-document",
        document_name="sample_handbook.pdf",
        page_number=2,
        text="The admission process requires academic documents.",
    )

    vector_store.add_chunks(
        chunks=[first_chunk, second_chunk],
        embeddings=[
            [0.1, 0.2, 0.3],
            [0.2, 0.3, 0.4],
        ],
    )

    vector_store.delete_document("sample-document")

    result = vector_store.client.count(
        collection_name=vector_store.collection_name,
        exact=True,
    )

    assert result.count == 0


def test_delete_document_preserves_other_documents(vector_store):
    first_chunk = create_sample_chunk()

    second_chunk = DocumentChunk(
        chunk_id="323e4567-e89b-12d3-a456-426614174000",
        document_id="another-document",
        document_name="admission_guide.pdf",
        page_number=1,
        text="Applicants must submit their academic certificates.",
    )

    vector_store.add_chunks(
        chunks=[first_chunk, second_chunk],
        embeddings=[
            [0.1, 0.2, 0.3],
            [0.9, 0.1, 0.1],
        ],
    )

    vector_store.delete_document("sample-document")

    results = vector_store.search_chunks(
        query_embedding=[0.9, 0.1, 0.1],
        limit=5,
    )

    assert len(results) == 1
    assert results[0].payload["document_id"] == "another-document"
    assert results[0].payload["document_name"] == "admission_guide.pdf"


def test_delete_document_rejects_empty_document_id(vector_store):
    with pytest.raises(ValueError, match="Document ID cannot be empty"):
        vector_store.delete_document("   ")


def test_delete_obsolete_chunks_retains_new_chunks(vector_store):
    old_chunk = create_sample_chunk()

    retained_chunk = DocumentChunk(
        chunk_id="423e4567-e89b-12d3-a456-426614174000",
        document_id="sample-document",
        document_name="sample_handbook.pdf",
        page_number=1,
        text="Updated application process information.",
    )

    vector_store.add_chunks(
        chunks=[old_chunk, retained_chunk],
        embeddings=[
            [0.1, 0.2, 0.3],
            [0.2, 0.3, 0.4],
        ],
    )

    vector_store.delete_obsolete_chunks(
        document_id="sample-document",
        retained_chunk_ids=[retained_chunk.chunk_id],
    )

    remaining_points = vector_store.client.retrieve(
        collection_name=vector_store.collection_name,
        ids=[old_chunk.chunk_id, retained_chunk.chunk_id],
    )

    remaining_ids = {point.id for point in remaining_points}

    assert old_chunk.chunk_id not in remaining_ids
    assert retained_chunk.chunk_id in remaining_ids


def test_delete_obsolete_chunks_preserves_other_documents(vector_store):
    first_chunk = create_sample_chunk()

    other_document_chunk = DocumentChunk(
        chunk_id="523e4567-e89b-12d3-a456-426614174000",
        document_id="another-document",
        document_name="admission_guide.pdf",
        page_number=1,
        text="Applicants must submit academic certificates.",
    )

    vector_store.add_chunks(
        chunks=[first_chunk, other_document_chunk],
        embeddings=[
            [0.1, 0.2, 0.3],
            [0.9, 0.1, 0.1],
        ],
    )

    vector_store.delete_obsolete_chunks(
        document_id="sample-document",
        retained_chunk_ids=["623e4567-e89b-12d3-a456-426614174000"],
    )

    remaining_points = vector_store.client.retrieve(
        collection_name=vector_store.collection_name,
        ids=[first_chunk.chunk_id, other_document_chunk.chunk_id],
    )

    remaining_ids = {point.id for point in remaining_points}

    assert first_chunk.chunk_id not in remaining_ids
    assert other_document_chunk.chunk_id in remaining_ids


def test_delete_obsolete_chunks_rejects_empty_document_id(vector_store):
    with pytest.raises(ValueError, match="Document ID cannot be empty"):
        vector_store.delete_obsolete_chunks(
            document_id="   ",
            retained_chunk_ids=["123e4567-e89b-12d3-a456-426614174000"],
        )


def test_delete_obsolete_chunks_rejects_empty_retained_ids(vector_store):
    with pytest.raises(ValueError, match="At least one retained chunk ID"):
        vector_store.delete_obsolete_chunks(
            document_id="sample-document",
            retained_chunk_ids=[],
        )


def test_collection_rejects_incorrect_existing_vector_dimension():
    client = QdrantClient(location=":memory:")

    client.create_collection(
        collection_name="test_knowledge_base",
        vectors_config=models.VectorParams(
            size=4,
            distance=models.Distance.COSINE,
        ),
    )

    try:
        with pytest.raises(ValueError, match="vector dimension"):
            VectorStore(
                collection_name="test_knowledge_base",
                vector_size=3,
                client=client,
            )
    finally:
        client.close()


def test_collection_accepts_matching_existing_vector_dimension():
    client = QdrantClient(location=":memory:")

    client.create_collection(
        collection_name="test_knowledge_base",
        vectors_config=models.VectorParams(
            size=3,
            distance=models.Distance.COSINE,
        ),
    )

    try:
        store = VectorStore(
            collection_name="test_knowledge_base",
            vector_size=3,
            client=client,
        )

        assert store.client.collection_exists(store.collection_name)
    finally:
        client.close()


def test_collection_rejects_incorrect_distance_metric():
    client = QdrantClient(location=":memory:")

    client.create_collection(
        collection_name="test_knowledge_base",
        vectors_config=models.VectorParams(
            size=3,
            distance=models.Distance.DOT,
        ),
    )

    try:
        with pytest.raises(ValueError, match="distance metric mismatch"):
            VectorStore(
                collection_name="test_knowledge_base",
                vector_size=3,
                client=client,
            )
    finally:
        client.close()


def test_add_chunks_rejects_duplicate_chunk_ids(vector_store):
    """Verify duplicate chunk IDs are rejected before storage."""

    first_chunk = create_sample_chunk()
    second_chunk = first_chunk.model_copy(
        update={"text": "Different content with the same chunk ID."}
    )

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    with pytest.raises(ValueError, match="Chunk IDs must be unique"):
        vector_store.add_chunks(
            chunks=[first_chunk, second_chunk],
            embeddings=embeddings,
        )

    result = vector_store.client.count(
        collection_name=vector_store.collection_name,
        exact=True,
    )

    assert result.count == 0
