from pydantic import BaseModel, Field, ValidationError, field_validator

from app.generation.client import GroqClient

QUERY_REWRITE_SYSTEM_PROMPT = """
You are a search-query rewriting component for a document retrieval system.

Your task is to generate exactly two alternative search queries for the
user's original question.

Rules:

1. Preserve the original question's intent.
2. Do not answer the question.
3. Do not introduce assumptions or unsupported facts.
4. Use terminology likely to appear in relevant knowledge-base documents.
5. Explore different useful formulations of the same information need.
6. Do not narrow the question to an unrelated topic.
7. Return only a valid JSON object with exactly one field:
   - "queries": an array containing exactly two non-empty strings.

Do not include Markdown code fences or additional text.
"""


class RewrittenQueries(BaseModel):
    """Validate alternative search queries returned by the LLM."""

    queries: list[str] = Field(min_length=2, max_length=2)

    @field_validator("queries")
    @classmethod
    def validate_queries(cls, queries: list[str]) -> list[str]:
        normalized = [query.strip() for query in queries]

        if any(not query for query in normalized):
            raise ValueError("Rewritten queries cannot be empty.")

        if len({query.casefold() for query in normalized}) != 2:
            raise ValueError("Rewritten queries must be distinct.")

        return normalized


class QueryRewriter:
    """Generate alternative retrieval queries using an LLM."""

    def __init__(self, llm_client=None) -> None:
        self.llm_client = llm_client if llm_client is not None else GroqClient()

    def rewrite(self, question: str) -> list[str]:
        """Return two alternative search queries for the original question."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        user_prompt = (
            "Generate two alternative search queries for the following "
            "original question.\n\n"
            f"Original question:\n{question.strip()}\n\n"
            "Return only the required JSON object."
        )

        raw_response = self.llm_client.generate(
            system_prompt=QUERY_REWRITE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        try:
            rewritten = RewrittenQueries.model_validate_json(raw_response)
        except ValidationError as exc:
            raise RuntimeError(
                "The LLM returned invalid query-rewriting output."
            ) from exc

        return rewritten.queries
