import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.ingestion.pdf_loader import load_pdf

DOCUMENT_ID = "PL-ADM-001"


def create_text_page(writer, text):
    """Add a PDF page containing extractable text."""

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


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a two-page PDF with a valid ID and meaningful content."""

    pdf_path = tmp_path / "sample_policy.pdf"

    writer = PdfWriter()

    create_text_page(
        writer,
        f"{DOCUMENT_ID} | Version 1.0.0 Admission policy overview.",
    )
    create_text_page(
        writer,
        "Second page policy content.",
    )

    writer.add_metadata(
        {
            "/Title": "Sample Policy",
        }
    )

    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    return pdf_path


def test_load_pdf_rejects_nonexistent_file(tmp_path):
    """Verify that missing PDF files raise FileNotFoundError."""

    missing_file = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        load_pdf(missing_file)


def test_load_pdf_rejects_non_pdf_file(tmp_path):
    """Verify that files with unsupported extensions are rejected."""

    text_file = tmp_path / "sample.txt"
    text_file.write_text("Sample content.", encoding="utf-8")

    with pytest.raises(ValueError, match="Only PDF files are supported"):
        load_pdf(text_file)


def test_load_pdf_rejects_pdf_without_document_id(tmp_path):
    """Verify that PDFs without a valid document ID are rejected."""

    pdf_path = tmp_path / "sample_policy.pdf"

    writer = PdfWriter()
    create_text_page(writer, "Sample policy content.")

    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    with pytest.raises(ValueError, match="Could not identify a valid document ID"):
        load_pdf(pdf_path)


def test_load_pdf_rejects_pdf_with_no_pages(tmp_path):
    """Verify that PDFs without pages are rejected."""

    pdf_path = tmp_path / "empty.pdf"

    writer = PdfWriter()

    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    with pytest.raises(ValueError, match="PDF contains no pages"):
        load_pdf(pdf_path)


def test_load_pdf_extracts_document_id_from_first_page(sample_pdf):
    """Verify that the embedded ID is used instead of the filename."""

    pages = load_pdf(sample_pdf)

    assert len(pages) == 2
    assert all(page.document_id == DOCUMENT_ID for page in pages)


def test_load_pdf_extracts_text_and_preserves_page_numbers(sample_pdf):
    """Verify text extraction and original PDF page numbering."""

    pages = load_pdf(sample_pdf)

    assert len(pages) == 2

    assert pages[0].document_name == "sample_policy.pdf"
    assert pages[0].page_number == 1
    assert "Admission policy overview." in pages[0].text
    assert "PL-ADM-001" not in pages[0].text

    assert pages[1].document_name == "sample_policy.pdf"
    assert pages[1].page_number == 2
    assert "Second page policy content." in pages[1].text


def test_load_pdf_skips_footer_only_pages_and_preserves_page_numbers(tmp_path):
    """Verify boilerplate-only pages are excluded without renumbering."""

    pdf_path = tmp_path / "sample_policy.pdf"

    writer = PdfWriter()

    create_text_page(
        writer,
        f"{DOCUMENT_ID} | Version 1.0.0 Policy title and actual policy content.",
    )

    create_text_page(
        writer,
        f"{DOCUMENT_ID} | Version 1.0.0 Page 2 "
        "End of document. For questions or clarification, contact the fictional "
        "PurpleLotus Learner Support team through support@purplelotus.example.",
    )

    create_text_page(
        writer,
        "Additional policy content on the third page.",
    )

    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    pages = load_pdf(pdf_path)

    assert len(pages) == 2
    assert [page.page_number for page in pages] == [1, 3]
    assert all(page.document_id == DOCUMENT_ID for page in pages)
    assert "Additional policy content" in pages[1].text
