import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.service import DocumentIndexer
from app.retrieval.vector_store import VectorStore

KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base" / "purplelotus"

EXPECTED_DOCUMENTS = {
    "01_company_overview.pdf": ("PL-COMP-001", [1, 2, 3]),
    "02_program_catalog.pdf": ("PL-PROG-001", [1, 2, 3]),
    "03_admission_and_eligibility.pdf": ("PL-ADM-001", [1]),
    "04_application_process.pdf": ("PL-APP-001", [1]),
    "05_fees_and_refund_policy.pdf": ("PL-FIN-001", [1, 2]),
    "06_learning_and_attendance_policy.pdf": ("PL-LEARN-001", [1]),
    "07_project_and_assessment_policy.pdf": ("PL-ASSESS-001", [1]),
    "08_internship_handbook.pdf": ("PL-INT-001", [1]),
    "09_certification_policy.pdf": ("PL-CERT-001", [1]),
    "10_support_and_escalation_policy.pdf": ("PL-SUPPORT-001", [1, 2, 3]),
}


def validate_knowledge_base() -> list[Path]:
    """Validate all expected PDFs before indexing any documents."""

    if not KNOWLEDGE_BASE_DIR.exists():
        raise FileNotFoundError(
            f"Knowledge-base directory not found: {KNOWLEDGE_BASE_DIR}"
        )

    pdf_files = sorted(KNOWLEDGE_BASE_DIR.glob("*.pdf"))

    actual_names = {path.name for path in pdf_files}
    expected_names = set(EXPECTED_DOCUMENTS)

    missing = expected_names - actual_names
    unexpected = actual_names - expected_names

    if missing or unexpected:
        raise ValueError(
            f"PDF inventory mismatch. Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(unexpected)}."
        )

    print(f"PDF inventory: {len(pdf_files)} documents")

    total_pages = 0
    discovered_ids = set()

    for pdf_path in pdf_files:
        expected_id, expected_pages = EXPECTED_DOCUMENTS[pdf_path.name]

        pages = load_pdf(pdf_path)

        if not pages:
            raise ValueError(f"No meaningful content pages found: {pdf_path.name}")

        actual_id = pages[0].document_id
        actual_pages = [page.page_number for page in pages]

        if actual_id != expected_id:
            raise ValueError(
                f"Document ID mismatch in {pdf_path.name}: "
                f"expected {expected_id}, found {actual_id}."
            )

        if actual_pages != expected_pages:
            raise ValueError(
                f"Page mismatch in {pdf_path.name}: "
                f"expected {expected_pages}, found {actual_pages}."
            )

        if actual_id in discovered_ids:
            raise ValueError(f"Duplicate document ID detected: {actual_id}")

        discovered_ids.add(actual_id)
        total_pages += len(pages)

        print(f"PASS | {pdf_path.name} | ID: {actual_id} | Pages: {len(pages)}")

    if total_pages != 17:
        raise ValueError(f"Expected 17 meaningful pages, found {total_pages}.")

    print(f"\nPreflight validation passed: {total_pages} meaningful pages.")

    return pdf_files


def main() -> None:
    """Index the validated knowledge base into a selected Qdrant collection."""

    parser = argparse.ArgumentParser(
        description="Index PurpleLotus knowledge-base PDFs into Qdrant."
    )

    parser.add_argument(
        "--collection-name",
        default=VectorStore.COLLECTION_NAME,
        help="Qdrant collection name (default: support_knowledge_base).",
    )

    args = parser.parse_args()

    indexer = None

    try:
        pdf_files = validate_knowledge_base()

        vector_store = VectorStore(
            collection_name=args.collection_name,
        )

        indexer = DocumentIndexer(
            vector_store=vector_store,
        )

        collection_name = vector_store.collection_name

        initial_count = vector_store.client.count(
            collection_name=collection_name,
            exact=True,
        ).count

        print(f"\nQdrant collection: {collection_name}")
        print(f"Existing points: {initial_count}")

        if initial_count != 0:
            raise RuntimeError(
                "The Qdrant collection is not empty. "
                "Indexing stopped to protect existing records."
            )

        total_pages = 0
        total_chunks = 0

        print("\nStarting document indexing...\n")

        for pdf_path in pdf_files:
            result = indexer.index_pdf(pdf_path)

            total_pages += result.pages_processed
            total_chunks += result.chunks_indexed

            print(
                f"INDEXED | {result.document_name} | "
                f"ID: {result.document_id} | "
                f"Pages: {result.pages_processed} | "
                f"Chunks: {result.chunks_indexed}"
            )

        final_count = vector_store.client.count(
            collection_name=collection_name,
            exact=True,
        ).count

        print("\n" + "=" * 65)
        print("KNOWLEDGE-BASE INDEXING SUMMARY")
        print("=" * 65)

        print(f"Documents indexed: {len(pdf_files)}")
        print(f"Meaningful pages processed: {total_pages}")
        print(f"Chunks generated: {total_chunks}")
        print(f"Qdrant points stored: {final_count}")

        if total_pages != 17:
            raise RuntimeError(f"Expected 17 processed pages, found {total_pages}.")

        if total_chunks == 0 or final_count != total_chunks:
            raise RuntimeError(
                "Indexing verification failed: generated chunk count "
                "does not match the stored Qdrant point count."
            )

        print("\nFINAL RESULT: PASS")

    except Exception as exc:
        print(f"\nINDEXING FAILED: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc

    finally:
        if indexer is not None:
            indexer.vector_store.client.close()


if __name__ == "__main__":
    main()
