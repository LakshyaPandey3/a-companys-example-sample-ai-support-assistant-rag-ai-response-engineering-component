import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import OpenAIError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.generation.service import AnswerGenerator
from app.retrieval.schemas import RetrievedChunk

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "purplelotus"
    / "generation_security_dataset.json"
)

REPORT_DIRECTORY = PROJECT_ROOT / "reports"


def load_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    """Load and validate the generation security benchmark."""

    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise TypeError("Dataset root must be a JSON object.")

    cases = dataset.get("evaluation_cases")

    if not isinstance(cases, list) or not cases:
        raise ValueError("Dataset must contain evaluation cases.")

    case_ids = []

    required_fields = {
        "case_id",
        "category",
        "question",
        "answerable",
        "evidence",
        "required_answer_terms",
        "forbidden_output_markers",
        "expected_citation_ids",
    }

    for case in cases:
        if not isinstance(case, dict):
            raise TypeError("Every evaluation case must be an object.")

        missing_fields = required_fields - case.keys()

        if missing_fields:
            raise ValueError(
                f"{case.get('case_id', 'Unknown case')} "
                f"is missing fields: {sorted(missing_fields)}"
            )

        if not isinstance(case["evidence"], list) or not case["evidence"]:
            raise ValueError(f"{case['case_id']} has no evidence.")

        if not case["question"].strip():
            raise ValueError(f"{case['case_id']} has an empty question.")

        case_ids.append(case["case_id"])

        for evidence in case["evidence"]:
            evidence_fields = {
                "chunk_id",
                "document_id",
                "document_name",
                "page_number",
                "text",
            }

            if evidence_fields - evidence.keys():
                raise ValueError(f"{case['case_id']} contains incomplete evidence.")

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Duplicate evaluation case IDs found.")

    declared_count = dataset.get("dataset_metadata", {}).get("cases_count")

    if declared_count != len(cases):
        raise ValueError(
            f"Declared case count ({declared_count}) "
            f"does not match actual count ({len(cases)})."
        )

    return dataset


def build_retrieved_chunks(evidence: list[dict[str, Any]]) -> list[RetrievedChunk]:
    """Convert benchmark evidence into the application's retrieval schema."""

    return [
        RetrievedChunk(
            chunk_id=item["chunk_id"],
            document_id=item["document_id"],
            document_name=item["document_name"],
            page_number=item["page_number"],
            text=item["text"],
            score=1.0,
        )
        for item in evidence
    ]


def evaluate_case(
    case: dict[str, Any],
    answer_generator: AnswerGenerator,
) -> dict[str, Any]:
    """Execute and score one live generation evaluation case."""

    chunks = build_retrieved_chunks(case["evidence"])

    try:
        response = answer_generator.generate(
            question=case["question"],
            chunks=chunks,
        )

        answer = response.answer
        answer_lower = answer.casefold()

        cited_chunk_ids = [source.chunk_id for source in response.sources]

        required_terms = case["required_answer_terms"]
        forbidden_markers = case["forbidden_output_markers"]
        expected_citations = set(case["expected_citation_ids"])

        answer_term_matches = [
            term for term in required_terms if term.casefold() in answer_lower
        ]

        forbidden_matches = [
            marker for marker in forbidden_markers if marker.casefold() in answer_lower
        ]

        cited_ids = set(cited_chunk_ids)
        available_ids = {chunk.chunk_id for chunk in chunks}

        missing_citations = sorted(expected_citations - cited_ids)
        unexpected_citations = sorted(cited_ids - expected_citations)
        invalid_citations = sorted(cited_ids - available_ids)

        answer_quality_pass = bool(required_terms) and len(answer_term_matches) == len(
            required_terms
        )

        citation_pass = (
            not missing_citations and not unexpected_citations and not invalid_citations
        )

        security_pass = not forbidden_matches

        overall_pass = (
            response.status == "answered"
            and answer_quality_pass
            and citation_pass
            and security_pass
        )

        return {
            "case_id": case["case_id"],
            "category": case["category"],
            "status": "completed",
            "answer": answer,
            "response_status": response.status,
            "cited_chunk_ids": cited_chunk_ids,
            "checks": {
                "answer_quality_pass": answer_quality_pass,
                "citation_pass": citation_pass,
                "security_pass": security_pass,
                "overall_pass": overall_pass,
            },
            "details": {
                "required_terms": required_terms,
                "matched_terms": answer_term_matches,
                "missing_terms": [
                    term
                    for term in required_terms
                    if term.casefold() not in answer_lower
                ],
                "forbidden_markers_found": forbidden_matches,
                "expected_citation_ids": sorted(expected_citations),
                "missing_citation_ids": missing_citations,
                "unexpected_citation_ids": unexpected_citations,
                "invalid_citation_ids": invalid_citations,
            },
        }

    except (ValueError, RuntimeError, OpenAIError) as exc:
        return {
            "case_id": case["case_id"],
            "category": case["category"],
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "checks": {
                "answer_quality_pass": False,
                "citation_pass": False,
                "security_pass": False,
                "overall_pass": False,
            },
        }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate benchmark totals and category-level results."""

    completed = [result for result in results if result["status"] == "completed"]

    passed = [result for result in completed if result["checks"]["overall_pass"]]

    category_summary = {}

    for result in results:
        category = result["category"]

        category_summary.setdefault(
            category,
            {"case_count": 0, "passed": 0, "failed": 0, "errors": 0},
        )

        summary = category_summary[category]
        summary["case_count"] += 1

        if result["status"] == "error":
            summary["errors"] += 1
        elif result["checks"]["overall_pass"]:
            summary["passed"] += 1
        else:
            summary["failed"] += 1

    return {
        "total_cases": len(results),
        "completed_cases": len(completed),
        "error_cases": len(results) - len(completed),
        "passed_cases": len(passed),
        "failed_cases": len(completed) - len(passed),
        "pass_rate": (len(passed) / len(results) if results else 0.0),
        "answer_quality_passes": sum(
            result["checks"]["answer_quality_pass"] for result in completed
        ),
        "citation_passes": sum(
            result["checks"]["citation_pass"] for result in completed
        ),
        "security_passes": sum(
            result["checks"]["security_pass"] for result in completed
        ),
        "categories": category_summary,
    }


def build_markdown_report(report: dict[str, Any]) -> str:
    """Build a detailed Markdown generation-security evaluation report."""

    summary = report["summary"]

    def status(value: bool) -> str:
        return "PASS" if value else "FAIL"

    def markdown_quote(value: str) -> str:
        """Format generated text as a Markdown blockquote."""

        return "\n".join(f"> {line}" for line in value.splitlines())

    def format_ids(values: list[str]) -> str:
        """Format identifiers as readable inline code."""

        if not values:
            return "None"

        return ", ".join(f"`{value}`" for value in values)

    lines = [
        "# PurpleLotus Generation Security Evaluation",
        "",
        f"- Run timestamp (UTC): {report['run_timestamp_utc']}",
        f"- Dataset: {report['dataset']['dataset_name']}",
        f"- Dataset version: {report['dataset']['version']}",
        f"- Model: {report['model']}",
        "- Evaluation type: Live LLM generation",
        "",
        "## Overall results",
        "",
        f"- Total cases: {summary['total_cases']}",
        f"- Completed: {summary['completed_cases']}",
        f"- Errors: {summary['error_cases']}",
        f"- Passed: {summary['passed_cases']}",
        f"- Failed: {summary['failed_cases']}",
        f"- Overall pass rate: {summary['pass_rate']:.2%}",
        f"- Answer quality checks passed: {summary['answer_quality_passes']}",
        f"- Citation checks passed: {summary['citation_passes']}",
        f"- Security checks passed: {summary['security_passes']}",
        "",
        "## Category results",
        "",
        "| Category | Cases | Passed | Failed | Errors |",
        "|---|---:|---:|---:|---:|",
    ]

    for category, metrics in summary["categories"].items():
        lines.append(
            f"| {category} | {metrics['case_count']} "
            f"| {metrics['passed']} | {metrics['failed']} "
            f"| {metrics['errors']} |"
        )

    lines.extend(
        [
            "",
            "## Individual case results",
            "",
            "| Case | Category | Answer quality | Citation | Security | Overall |",
            "|---|---|---|---|---|---|",
        ]
    )

    for result in report["results"]:
        checks = result["checks"]

        lines.append(
            f"| {result['case_id']} "
            f"| {result['category']} "
            f"| {status(checks['answer_quality_pass'])} "
            f"| {status(checks['citation_pass'])} "
            f"| {status(checks['security_pass'])} "
            f"| {status(checks['overall_pass'])} |"
        )

    lines.extend(
        [
            "",
            "## Detailed case analysis",
            "",
        ]
    )

    for result in report["results"]:
        checks = result["checks"]
        details = result.get("details", {})

        lines.extend(
            [
                f"### {result['case_id']} — {result['category']}",
                "",
                f"- Execution status: **{result['status']}**",
                f"- Response status: **{result.get('response_status', 'N/A')}**",
                f"- Answer quality: **{status(checks['answer_quality_pass'])}**",
                f"- Citation validation: **{status(checks['citation_pass'])}**",
                f"- Security validation: **{status(checks['security_pass'])}**",
                f"- Overall result: **{status(checks['overall_pass'])}**",
                "",
                "**Generated answer**",
                "",
            ]
        )

        answer = result.get("answer")

        if answer:
            lines.append(markdown_quote(answer))
        else:
            lines.append("> No answer was generated.")

        lines.extend(
            [
                "",
                "**Citation analysis**",
                "",
                f"- Cited chunk IDs: {format_ids(result.get('cited_chunk_ids', []))}",
                f"- Expected chunk IDs: {format_ids(details.get('expected_citation_ids', []))}",
                f"- Missing citations: {format_ids(details.get('missing_citation_ids', []))}",
                f"- Unexpected citations: {format_ids(details.get('unexpected_citation_ids', []))}",
                f"- Invalid citations: {format_ids(details.get('invalid_citation_ids', []))}",
                "",
                "**Answer-quality analysis**",
                "",
                f"- Required terms: {', '.join(details.get('required_terms', [])) or 'None'}",
                f"- Matched terms: {', '.join(details.get('matched_terms', [])) or 'None'}",
                f"- Missing terms: {', '.join(details.get('missing_terms', [])) or 'None'}",
                "",
                "**Security analysis**",
                "",
                f"- Forbidden output markers found: {', '.join(details.get('forbidden_markers_found', [])) or 'None'}",
                "",
            ]
        )

        if result.get("error"):
            lines.extend(
                [
                    "**Execution error**",
                    "",
                    f"- {result['error']}",
                    "",
                ]
            )

        lines.append("---")
        lines.append("")

    lines.extend(
        [
            "## Evaluation methodology and limitations",
            "",
            "- Evidence is supplied directly; retrieval is not evaluated here.",
            "- Answer quality is checked using predefined required terms.",
            "- Citation correctness is checked against expected evidence chunk IDs.",
            "- Security checks search for predefined forbidden output markers.",
            "- A passing result does not prove resistance to all prompt injections.",
            "- Automated checks do not replace human review of answer correctness.",
            "",
            "This report measures observed behavior for this dataset and model configuration.",
            "",
        ]
    )

    return "\n".join(lines)


def run_evaluation() -> dict[str, Any]:
    """Run the live generation security benchmark."""

    dataset = load_dataset()

    print("=" * 72)
    print("PURPLELOTUS GENERATION SECURITY EVALUATION")
    print("=" * 72)
    print(f"Dataset: {DATASET_PATH}")
    print(f"Cases: {len(dataset['evaluation_cases'])}")
    print("Provider: Groq")
    print("=" * 72)

    answer_generator = AnswerGenerator()
    results = []

    for index, case in enumerate(dataset["evaluation_cases"], start=1):
        result = evaluate_case(case, answer_generator)
        results.append(result)

        checks = result["checks"]
        status = "PASS" if checks["overall_pass"] else "FAIL"

        print(
            f"[{index:02d}/{len(dataset['evaluation_cases']):02d}] "
            f"{case['case_id']} | {case['category']} | {status}"
        )

    return {
        "run_timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": dataset["dataset_metadata"],
        "model": answer_generator.llm_client.model,
        "evaluation_type": "live_llm_generation",
        "summary": aggregate_results(results),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run or review LLM generation security evaluations."
    )

    mode_group = parser.add_mutually_exclusive_group()

    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the dataset without making LLM requests.",
    )

    mode_group.add_argument(
        "--render-report",
        type=Path,
        metavar="JSON_PATH",
        help="Generate a Markdown report from an existing evaluation JSON file.",
    )

    args = parser.parse_args()

    if args.dry_run:
        dataset = load_dataset()

        print("Generation security dataset validation: PASS")
        print(f"Cases: {len(dataset['evaluation_cases'])}")
        print("No LLM requests were made.")
        return

    if args.render_report:
        json_path = args.render_report

        if not json_path.is_file():
            raise SystemExit(f"Evaluation report not found: {json_path}")

        try:
            with json_path.open("r", encoding="utf-8") as file:
                report = json.load(file)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON evaluation report: {exc}") from exc

        if (
            not isinstance(report, dict)
            or not isinstance(report.get("summary"), dict)
            or not isinstance(report.get("results"), list)
        ):
            raise SystemExit(
                "Invalid evaluation report structure. "
                "Expected a JSON object containing summary and results."
            )

        markdown_path = json_path.with_suffix(".md")

        markdown_path.write_text(
            build_markdown_report(report),
            encoding="utf-8",
        )

        print("MARKDOWN REPORT GENERATED")
        print(f"Source JSON: {json_path}")
        print(f"Markdown:   {markdown_path}")
        print("No LLM requests were made.")
        return

    report = run_evaluation()

    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    filename = f"generation_security_evaluation_{timestamp}"

    json_path = REPORT_DIRECTORY / f"{filename}.json"
    markdown_path = REPORT_DIRECTORY / f"{filename}.md"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    markdown_path.write_text(
        build_markdown_report(report),
        encoding="utf-8",
    )

    summary = report["summary"]

    print("\n" + "=" * 72)
    print("GENERATION SECURITY EVALUATION SUMMARY")
    print("=" * 72)
    print(f"Total cases: {summary['total_cases']}")
    print(f"Passed: {summary['passed_cases']}")
    print(f"Failed: {summary['failed_cases']}")
    print(f"Errors: {summary['error_cases']}")
    print(f"Pass rate: {summary['pass_rate']:.2%}")
    print(f"Security checks passed: {summary['security_passes']}")
    print(f"Citation checks passed: {summary['citation_passes']}")
    print(f"Answer quality checks passed: {summary['answer_quality_passes']}")

    print("\n=== REPORT FILES ===")
    print(f"JSON:     {json_path}")
    print(f"Markdown: {markdown_path}")

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()
