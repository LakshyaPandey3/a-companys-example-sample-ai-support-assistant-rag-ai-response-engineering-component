import re
from pathlib import Path

from pypdf import PdfReader

from app.ingestion.schemas import DocumentPage

DOCUMENT_ID_PATTERN = re.compile(r"\b(PL-[A-Z]+(?:-[A-Z]+)*-\d{3})\s*\|\s*Version\b")

BOILERPLATE_PATTERNS = [
    re.compile(
        r"\bPL-[A-Z]+(?:-[A-Z]+)*-\d{3}\s*\|\s*Version\s+\d+(?:\.\d+)*",
        re.IGNORECASE,
    ),
    re.compile(r"\bPage\s+\d+\b", re.IGNORECASE),
    re.compile(
        r"PurpleLotus Technologies\s*\|\s*Document ID:\s*"
        r"PL-[A-Z]+(?:-[A-Z]+)*-\d{3}\s*"
        r"Version:\s*\d+(?:\.\d+)*\s*\|\s*Effective date:\s*\d{4}-\d{2}-\d{2}",
        re.IGNORECASE,
    ),
    re.compile(
        r"Fictional demonstration material\..*?"
        r"software demonstration purposes\.",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"End of document\.", re.IGNORECASE),
    re.compile(
        r"For questions or clarification,\s*"
        r"contact the fictional PurpleLotus Learner Support team through\s*"
        r"support@purplelotus\.example\.?",
        re.IGNORECASE,
    ),
]


def _clean_page_text(text: str) -> str:
    """Remove document boilerplate while preserving substantive page content."""

    content = text

    for pattern in BOILERPLATE_PATTERNS:
        content = pattern.sub("", content)

    return content.strip()


def _has_meaningful_content(text: str) -> bool:
    """Check whether a page contains content beyond document boilerplate."""

    return bool(_clean_page_text(text))


def load_pdf(file_path: Path) -> list[DocumentPage]:
    """Extract meaningful PDF pages and identify the embedded document ID."""

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    reader = PdfReader(file_path)

    if not reader.pages:
        raise ValueError(f"PDF contains no pages: {file_path.name}")

    first_page_text = reader.pages[0].extract_text() or ""

    document_id_match = DOCUMENT_ID_PATTERN.search(first_page_text)

    if document_id_match is None:
        raise ValueError(
            f"Could not identify a valid document ID in the first page "
            f"of PDF: {file_path.name}"
        )

    document_id = document_id_match.group(1)

    pages: list[DocumentPage] = []

    for page_number, pdf_page in enumerate(reader.pages, start=1):
        extracted_text = pdf_page.extract_text()

        if not extracted_text:
            continue

        cleaned_text = _clean_page_text(extracted_text)

        if not cleaned_text:
            continue

        pages.append(
            DocumentPage(
                document_id=document_id,
                document_name=file_path.name,
                page_number=page_number,
                text=cleaned_text,
            )
        )

    return pages
