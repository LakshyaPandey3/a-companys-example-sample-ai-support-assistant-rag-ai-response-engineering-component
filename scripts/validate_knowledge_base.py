from __future__ import annotations

import json
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/source/purplelotus/company_specification.json"
PDF_DIR = ROOT / "data/knowledge_base/purplelotus"

EXPECTED_DOCUMENTS = {
    "01_company_overview.pdf": "PL-COMP-001",
    "02_program_catalog.pdf": "PL-PROG-001",
    "03_admission_and_eligibility.pdf": "PL-ADM-001",
    "04_application_process.pdf": "PL-APP-001",
    "05_fees_and_refund_policy.pdf": "PL-FIN-001",
    "06_learning_and_attendance_policy.pdf": "PL-LEARN-001",
    "07_project_and_assessment_policy.pdf": "PL-ASSESS-001",
    "08_internship_handbook.pdf": "PL-INT-001",
    "09_certification_policy.pdf": "PL-CERT-001",
    "10_support_and_escalation_policy.pdf": "PL-SUPPORT-001",
}


def normalize(text: str) -> str:
    """Normalize extracted PDF text for reliable phrase checks."""

    return re.sub(r"\s+", " ", text).casefold().strip()


def extract_pdf(path: Path) -> tuple[str, list[str]]:
    """Extract full text and individual page text."""

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]

    return "\n".join(pages), pages


def main() -> None:
    json.loads(SOURCE.read_text(encoding="utf-8"))

    print("\n=== KNOWLEDGE BASE QUALITY VALIDATION ===")

    failures = []
    all_documents = {}

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if len(pdf_files) != len(EXPECTED_DOCUMENTS):
        failures.append(f"Expected 10 PDFs, found {len(pdf_files)}.")

    total_pages = 0
    total_characters = 0

    # -------------------------------------------------------------
    # 1. Document identity and page-level validation
    # -------------------------------------------------------------

    print("\n--- Document and page checks ---")

    for filename, expected_id in EXPECTED_DOCUMENTS.items():
        path = PDF_DIR / filename

        if not path.exists():
            failures.append(f"Missing document: {filename}")
            continue

        full_text, pages = extract_pdf(path)
        normalized = normalize(full_text)

        total_pages += len(pages)
        total_characters += len(full_text)

        id_valid = expected_id.casefold() in normalized
        pages_valid = all(page.strip() for page in pages)

        page_numbers_valid = all(
            f"page {number}".casefold() in normalize(page)
            for number, page in enumerate(pages, start=1)
        )

        print(
            f"{filename}: "
            f"ID={'PASS' if id_valid else 'FAIL'}, "
            f"nonblank pages={'PASS' if pages_valid else 'FAIL'}, "
            f"page numbers={'PASS' if page_numbers_valid else 'FAIL'}"
        )

        if not id_valid:
            failures.append(f"Incorrect or missing ID in {filename}")

        if not pages_valid:
            failures.append(f"Blank page in {filename}")

        if not page_numbers_valid:
            failures.append(f"Page numbering issue in {filename}")

        all_documents[filename] = normalized

    # -------------------------------------------------------------
    # 2. Critical policy phrase checks
    # -------------------------------------------------------------

    required_phrases = {
        "01_company_overview.pdf": [
            "PurpleLotus Technologies",
            "Pune",
            "support@purplelotus.example",
            "Monday to Friday",
        ],
        "02_program_catalog.pdf": [
            "Full Stack Web Development",
            "Data Analytics",
            "Applied AI and Machine Learning",
            "16 weeks",
            "12 weeks",
        ],
        "03_admission_and_eligibility.pdf": [
            "Educational background",
            "Government-issued identity proof",
            "eligibility review",
            "does not guarantee admission",
        ],
        "04_application_process.pdf": [
            "Application review timeline",
            "5 business days",
            "Accepted",
            "Waitlisted",
            "Additional information required",
            "Not selected",
        ],
        "05_fees_and_refund_policy.pdf": [
            "INR 30,000",
            "INR 24,000",
            "INR 36,000",
            "60%",
            "40%",
            "90%",
            "75%",
        ],
        "06_learning_and_attendance_policy.pdf": [
            "80%",
            "Maximum extension days: 3",
            "Learning and Academics",
        ],
        "07_project_and_assessment_policy.pdf": [
            "60%",
            "resubmission",
            "academic integrity",
        ],
        "08_internship_handbook.pdf": [
            "8 weeks",
            "weekly",
            "mentor",
            "completion certificate",
        ],
        "09_certification_policy.pdf": [
            "60%",
            "7 business days",
            "registered email address",
        ],
        "10_support_and_escalation_policy.pdf": [
            "support@purplelotus.example",
            "Finance",
            "human escalation",
            "cannot approve admissions",
            "cannot issue refunds",
        ],
    }

    print("\n--- Critical policy coverage ---")

    for filename, phrases in required_phrases.items():
        text = all_documents.get(filename, "")

        for phrase in phrases:
            passed = normalize(phrase) in text

            print(f"{filename} | {phrase}: {'PASS' if passed else 'FAIL'}")

            if not passed:
                failures.append(f"Missing phrase '{phrase}' in {filename}")

    # -------------------------------------------------------------
    # 3. Duplicate evidence checks
    # -------------------------------------------------------------

    print("\n--- Admission/application separation ---")

    admission = all_documents.get("03_admission_and_eligibility.pdf", "")

    application = all_documents.get("04_application_process.pdf", "")

    duplicated_content = [
        "select a training program",
        "complete the online application",
        "provide the required applicant information",
        "upload the requested supporting documents",
    ]

    for phrase in duplicated_content:
        duplicated = normalize(phrase) in admission and normalize(phrase) in application

        print(f"{phrase}: {'DUPLICATED' if duplicated else 'SEPARATED'}")

        if duplicated:
            failures.append(f"Duplicate admission/application content: {phrase}")

    # -------------------------------------------------------------
    # 4. Summary
    # -------------------------------------------------------------

    print("\n=== SUMMARY ===")
    print(f"PDF documents: {len(all_documents)}")
    print(f"Total pages: {total_pages}")
    print(f"Extracted characters: {total_characters}")
    print(f"Validation failures: {len(failures)}")

    if failures:
        print("\nFAILED CHECKS:")

        for failure in failures:
            print(f"- {failure}")

        raise SystemExit(1)

    print("\nAll knowledge-base quality checks passed.")


if __name__ == "__main__":
    main()
