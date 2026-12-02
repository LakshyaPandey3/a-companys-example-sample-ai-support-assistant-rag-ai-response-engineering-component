from __future__ import annotations

import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

# ---------------------------------------------------------------------
# 1. Paths and document configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_FILE = (
    PROJECT_ROOT / "data" / "source" / "purplelotus" / "company_specification.json"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "knowledge_base" / "purplelotus"


DOCUMENTS = [
    {
        "id": "PL-COMP-001",
        "filename": "01_company_overview.pdf",
        "title": "PurpleLotus Technologies - Company Overview",
        "sections": ["company", "organization"],
    },
    {
        "id": "PL-PROG-001",
        "filename": "02_program_catalog.pdf",
        "title": "Training Program Catalog",
        "sections": ["programs"],
    },
    {
        "id": "PL-ADM-001",
        "filename": "03_admission_and_eligibility.pdf",
        "title": "Admission and Eligibility Policy",
        "sections": ["admissions"],
        "filter": [
            "required_information",
            "required_documents",
            "eligibility_review",
            "important_rules",
        ],
    },
    {
        "id": "PL-APP-001",
        "filename": "04_application_process.pdf",
        "title": "Applicant Application Process",
        "sections": ["admissions"],
        "filter": [
            "application_steps",
            "review_sla_business_days",
            "decisions",
        ],
    },
    {
        "id": "PL-FIN-001",
        "filename": "05_fees_and_refund_policy.pdf",
        "title": "Fees, Payments and Refund Policy",
        "sections": ["fees_and_payments"],
    },
    {
        "id": "PL-LEARN-001",
        "filename": "06_learning_and_attendance_policy.pdf",
        "title": "Learning and Attendance Policy",
        "sections": ["learning_policy"],
    },
    {
        "id": "PL-ASSESS-001",
        "filename": "07_project_and_assessment_policy.pdf",
        "title": "Project and Assessment Policy",
        "sections": ["assessment_policy"],
    },
    {
        "id": "PL-INT-001",
        "filename": "08_internship_handbook.pdf",
        "title": "Internship Handbook",
        "sections": ["internship"],
    },
    {
        "id": "PL-CERT-001",
        "filename": "09_certification_policy.pdf",
        "title": "Program Completion and Certification Policy",
        "sections": ["certification"],
    },
    {
        "id": "PL-SUPPORT-001",
        "filename": "10_support_and_escalation_policy.pdf",
        "title": "Learner Support and Escalation Policy",
        "sections": ["support_and_escalation"],
    },
]


PROGRAM_NAMES = {
    "full_stack_web_development": "Full Stack Web Development",
    "data_analytics": "Data Analytics",
    "applied_ai_ml": "Applied AI and Machine Learning",
}


# ---------------------------------------------------------------------
# 2. PDF typography and layout
# ---------------------------------------------------------------------

styles = getSampleStyleSheet()

styles.add(
    ParagraphStyle(
        name="DocumentTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=21,
        leading=27,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#25345C"),
        spaceAfter=12,
    )
)

styles.add(
    ParagraphStyle(
        name="DocumentSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=18,
    )
)

styles.add(
    ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=20,
        textColor=colors.HexColor("#25345C"),
        spaceBefore=13,
        spaceAfter=8,
        keepWithNext=True,
    )
)

styles.add(
    ParagraphStyle(
        name="SubsectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#334A70"),
        spaceBefore=9,
        spaceAfter=5,
        keepWithNext=True,
    )
)

styles.add(
    ParagraphStyle(
        name="PolicyBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=15,
        alignment=TA_LEFT,
        textColor=colors.HexColor("#263238"),
        spaceAfter=6,
    )
)

styles.add(
    ParagraphStyle(
        name="PolicyBullet",
        parent=styles["PolicyBody"],
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=4,
    )
)

styles.add(
    ParagraphStyle(
        name="Notice",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=12,
        textColor=colors.HexColor("#7C5B20"),
        backColor=colors.HexColor("#FFF8E7"),
        borderColor=colors.HexColor("#E8D7AA"),
        borderWidth=0.5,
        borderPadding=8,
        spaceBefore=8,
        spaceAfter=12,
    )
)


# ---------------------------------------------------------------------
# 3. Convert JSON field names into readable labels
# ---------------------------------------------------------------------


def humanize(value: str) -> str:
    """Convert identifiers into clear, human-readable labels."""

    custom_labels = {
        "review_sla_business_days": "Application review timeline",
        "first_installment_percentage": "First installment percentage",
        "second_installment_percentage": "Second installment percentage",
        "passing_score_percentage": "Minimum passing score",
        "duration_weeks": "Program duration",
        "issuance_time_business_days": "Certificate processing time",
    }

    if value in custom_labels:
        return custom_labels[value]

    if value in PROGRAM_NAMES:
        return PROGRAM_NAMES[value]

    value = value.replace("_", " ")
    value = re.sub(r"\s+", " ", value).strip()

    return value[:1].upper() + value[1:]


def format_value(key: str, value: object, parent_key: str = "") -> str:
    """Format common policy values for human-readable PDF text."""

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, float):
        return f"{value:g}"

    if isinstance(value, int):
        if key.endswith("_percentage") or key == "passing_score_percentage":
            return f"{value}%"

        if parent_key == "program_fees":
            return f"INR {value:,.0f}"

        if key.endswith("_weeks"):
            return f"{value} weeks"

        if key.endswith("_business_days"):
            return f"{value} business days"

        if key.endswith("_calendar_days"):
            return f"{value} calendar days"

        return f"{value:,}"

    if value is None:
        return "Not specified"

    return str(value)


# ---------------------------------------------------------------------
# 4. Convert structured JSON into PDF sections
# ---------------------------------------------------------------------


def add_field(story: list, key: str, value: object, parent_key: str = ""):
    """Add a single readable field to the PDF."""

    label = escape(humanize(key))
    formatted = escape(format_value(key, value, parent_key))

    story.append(
        Paragraph(
            f"<b>{label}:</b> {formatted}",
            styles["PolicyBody"],
        )
    )


def add_content(
    story: list,
    key: str,
    value: object,
    depth: int = 0,
    parent_key: str = "",
):
    """Recursively render dictionaries and lists into PDF content."""

    heading_style = (
        styles["SectionHeading"] if depth == 0 else styles["SubsectionHeading"]
    )

    if isinstance(value, dict):
        story.append(Paragraph(escape(humanize(key)), heading_style))

        for child_key, child_value in value.items():
            add_content(
                story,
                child_key,
                child_value,
                depth + 1,
                key,
            )

        return

    if isinstance(value, list):
        story.append(Paragraph(escape(humanize(key)), heading_style))

        for index, item in enumerate(value, start=1):
            if isinstance(item, dict):
                item_title = (
                    item.get("name")
                    or item.get("category")
                    or item.get("id")
                    or f"Item {index}"
                )

                story.append(
                    Paragraph(
                        escape(humanize(str(item_title))),
                        styles["SubsectionHeading"],
                    )
                )

                for child_key, child_value in item.items():
                    if child_key == "id":
                        continue

                    add_content(
                        story,
                        child_key,
                        child_value,
                        depth + 1,
                        key,
                    )

            elif isinstance(item, list):
                add_content(
                    story,
                    f"Item {index}",
                    item,
                    depth + 1,
                    key,
                )

            else:
                formatted = escape(format_value(key, item, parent_key))

                story.append(
                    Paragraph(
                        f"&bull; {formatted}",
                        styles["PolicyBullet"],
                    )
                )

        return

    add_field(story, key, value, parent_key)


# ---------------------------------------------------------------------
# 5. Add document identity and page footer
# ---------------------------------------------------------------------


def make_page_footer(document_id: str, version: str):
    """Create a footer callback with document ID and page number."""

    def draw_footer(canvas, document):
        canvas.saveState()

        page_width, _ = A4

        canvas.setStrokeColor(colors.HexColor("#D9E0EA"))
        canvas.setLineWidth(0.5)
        canvas.line(
            18 * mm,
            16 * mm,
            page_width - 18 * mm,
            16 * mm,
        )

        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))

        canvas.drawString(
            18 * mm,
            11 * mm,
            f"{document_id} | Version {version}",
        )

        canvas.drawRightString(
            page_width - 18 * mm,
            11 * mm,
            f"Page {document.page}",
        )

        canvas.restoreState()

    return draw_footer


# ---------------------------------------------------------------------
# 6. Generate one PDF from its selected source sections
# ---------------------------------------------------------------------


def generate_document(
    specification: dict,
    document_config: dict,
    version: str,
    effective_date: str,
):
    """Build one topic-specific PDF."""

    document_id = document_config["id"]
    filename = document_config["filename"]
    title = document_config["title"]

    output_path = OUTPUT_DIR / filename

    story = [
        Spacer(1, 12 * mm),
        Paragraph(
            escape(title),
            styles["DocumentTitle"],
        ),
        Paragraph(
            (
                f"PurpleLotus Technologies | "
                f"Document ID: {escape(document_id)}<br/>"
                f"Version: {escape(version)} | "
                f"Effective date: {escape(effective_date)}"
            ),
            styles["DocumentSubtitle"],
        ),
        HRFlowable(
            width="100%",
            thickness=1,
            color=colors.HexColor("#D9E0EA"),
            spaceAfter=12,
        ),
        Paragraph(
            (
                "<b>Fictional demonstration material.</b> "
                "PurpleLotus Technologies and all policies, fees, "
                "timelines, contact details, and procedures in this "
                "document are fictional and exist exclusively for "
                "software demonstration and evaluation."
            ),
            styles["Notice"],
        ),
    ]

    for section_name in document_config["sections"]:
        section_data = specification[section_name]

        selected_fields = document_config.get("filter")

        if selected_fields:
            section_data = {
                key: section_data[key] for key in selected_fields if key in section_data
            }

        add_content(
            story,
            section_name,
            section_data,
        )

    story.extend(
        [
            Spacer(1, 12),
            HRFlowable(
                width="100%",
                thickness=0.5,
                color=colors.HexColor("#D9E0EA"),
            ),
            Spacer(1, 6),
            Paragraph(
                (
                    "End of document. For questions or clarification, "
                    "contact the fictional PurpleLotus Learner Support "
                    "team through support@purplelotus.example."
                ),
                styles["PolicyBody"],
            ),
        ]
    )

    footer = make_page_footer(document_id, version)

    pdf = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=23 * mm,
        title=title,
        author="PurpleLotus Technologies - Fictional Demonstration",
        subject="Fictional knowledge-base document for RAG evaluation",
    )

    pdf.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer,
    )

    return output_path


# ---------------------------------------------------------------------
# 7. Main execution
# ---------------------------------------------------------------------


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(f"Company specification not found: {SOURCE_FILE}")

    specification = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))

    document_control = specification["document_control"]
    version = document_control["specification_version"]
    effective_date = document_control["effective_date"]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n=== PURPLELOTUS KNOWLEDGE BASE GENERATION ===")
    print(f"Source: {SOURCE_FILE}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Version: {version}")
    print(f"Effective date: {effective_date}")

    generated_files = []

    for document_config in DOCUMENTS:
        output_path = generate_document(
            specification=specification,
            document_config=document_config,
            version=version,
            effective_date=effective_date,
        )

        generated_files.append(output_path)

        print(f"Generated: {output_path.name} ({output_path.stat().st_size:,} bytes)")

    print("\n=== GENERATION SUMMARY ===")
    print(f"Documents generated: {len(generated_files)}")
    print(f"Output directory: {OUTPUT_DIR}")

    for path in generated_files:
        print(f" - {path.name}")


if __name__ == "__main__":
    main()
