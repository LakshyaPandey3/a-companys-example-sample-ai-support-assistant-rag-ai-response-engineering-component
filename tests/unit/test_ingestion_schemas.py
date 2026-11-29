import pytest
from pydantic import ValidationError

from app.ingestion.schemas import DocumentIndexingResult, DocumentPage


def test_document_page_accepts_valid_data():
    """Verify that a valid document page can be created."""

    page = DocumentPage(
        document_id="sample-policy-001",
        document_name="sample_policy.pdf",
        page_number=1,
        text="This is sample policy content.",
    )

    assert page.document_id == "sample-policy-001"
    assert page.document_name == "sample_policy.pdf"
    assert page.page_number == 1
    assert page.text == "This is sample policy content."


def test_document_page_rejects_empty_document_id():
    """Verify that an empty document ID is rejected."""

    with pytest.raises(ValidationError):
        DocumentPage(
            document_id="",
            document_name="sample_policy.pdf",
            page_number=1,
            text="Sample content.",
        )


def test_document_page_rejects_invalid_page_number():
    """Verify that page numbers must start from one."""

    with pytest.raises(ValidationError):
        DocumentPage(
            document_id="sample-policy-001",
            document_name="sample_policy.pdf",
            page_number=0,
            text="Sample content.",
        )


def test_document_page_rejects_empty_text():
    """Verify that empty extracted text is rejected."""

    with pytest.raises(ValidationError):
        DocumentPage(
            document_id="sample-policy-001",
            document_name="sample_policy.pdf",
            page_number=1,
            text="",
        )


def test_document_indexing_result_accepts_valid_data():
    """Verify that a valid document indexing result can be created."""

    result = DocumentIndexingResult(
        document_id="sample-policy-001",
        document_name="sample_policy.pdf",
        pages_processed=5,
        chunks_indexed=12,
    )

    assert result.document_id == "sample-policy-001"
    assert result.document_name == "sample_policy.pdf"
    assert result.pages_processed == 5
    assert result.chunks_indexed == 12


def test_document_indexing_result_accepts_zero_processed_pages():
    """Verify that zero processed pages is valid at the schema level."""

    result = DocumentIndexingResult(
        document_id="sample-policy-001",
        document_name="sample_policy.pdf",
        pages_processed=0,
        chunks_indexed=1,
    )

    assert result.pages_processed == 0


def test_document_indexing_result_rejects_zero_indexed_chunks():
    """Verify that a successful indexing result requires at least one chunk."""

    with pytest.raises(ValidationError):
        DocumentIndexingResult(
            document_id="sample-policy-001",
            document_name="sample_policy.pdf",
            pages_processed=5,
            chunks_indexed=0,
        )


def test_document_indexing_result_rejects_negative_page_count():
    """Verify that negative page counts are rejected."""

    with pytest.raises(ValidationError):
        DocumentIndexingResult(
            document_id="sample-policy-001",
            document_name="sample_policy.pdf",
            pages_processed=-1,
            chunks_indexed=1,
        )
