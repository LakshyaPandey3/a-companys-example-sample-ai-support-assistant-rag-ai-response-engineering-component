from pydantic import ValidationError

from app.api.schemas import ChatResponse, SourceReference
from app.generation.client import GroqClient
from app.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from app.generation.schemas import GeneratedAnswer
from app.retrieval.schemas import RetrievedChunk

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I could not find sufficient information in the available "
    "documents to answer your question. Please contact the support "
    "team for further assistance."
)


class AnswerGenerator:
    """Generate evidence-grounded answers and resolve source references."""

    def __init__(self, llm_client=None) -> None:
        self.llm_client = llm_client if llm_client is not None else GroqClient()

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> ChatResponse:
        """Generate an answer using retrieved evidence."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not chunks:
            return ChatResponse(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                sources=[],
                status="insufficient_evidence",
            )

        user_prompt = build_user_prompt(
            question=question,
            chunks=chunks,
        )

        raw_response = self.llm_client.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        try:
            generated_answer = GeneratedAnswer.model_validate_json(raw_response)
        except ValidationError as exc:
            raise RuntimeError(
                "The LLM returned an invalid structured response."
            ) from exc

        retrieved_chunks = {chunk.chunk_id: chunk for chunk in chunks}

        unknown_chunk_ids = [
            chunk_id
            for chunk_id in generated_answer.cited_chunk_ids
            if chunk_id not in retrieved_chunks
        ]

        if unknown_chunk_ids:
            raise RuntimeError("The LLM cited chunk IDs that were not retrieved.")

        if not generated_answer.cited_chunk_ids:
            return ChatResponse(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                sources=[],
                status="insufficient_evidence",
            )

        sources = [
            SourceReference(
                document_name=retrieved_chunks[chunk_id].document_name,
                page_number=retrieved_chunks[chunk_id].page_number,
                chunk_id=chunk_id,
            )
            for chunk_id in generated_answer.cited_chunk_ids
        ]

        return ChatResponse(
            answer=generated_answer.answer,
            sources=sources,
            status="answered",
        )
