from pydantic import BaseModel, ConfigDict, Field, field_validator


class GeneratedAnswer(BaseModel):
    """Structured answer returned by the LLM before citation resolution."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(
        min_length=1,
        description="Answer generated from the supplied document evidence.",
    )

    cited_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Identifiers of retrieved chunks that support the answer.",
    )

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, answer: str) -> str:
        """Reject answers containing only whitespace."""

        answer = answer.strip()

        if not answer:
            raise ValueError("Generated answer cannot be empty or whitespace.")

        return answer

    @field_validator("cited_chunk_ids")
    @classmethod
    def validate_citations(cls, chunk_ids: list[str]) -> list[str]:
        """Ensure citation identifiers are non-empty and unique."""

        if any(not chunk_id.strip() for chunk_id in chunk_ids):
            raise ValueError("Citation identifiers cannot be empty.")

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Citation identifiers must be unique.")

        return chunk_ids
