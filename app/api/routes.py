from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
)
from app.generation.service import AnswerGenerator
from app.retrieval.retriever import Retriever

router = APIRouter(
    prefix="/api/v1",
)


@lru_cache
def get_retriever() -> Retriever:
    """Provide a reusable document retriever."""

    return Retriever()


@lru_cache
def get_answer_generator() -> AnswerGenerator:
    """Provide a reusable LLM answer generator."""

    return AnswerGenerator()


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
async def health_check() -> HealthResponse:
    """Check whether the API service is responding."""

    return HealthResponse(status="healthy")


@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
)
def chat(
    request: ChatRequest,
    retriever: Annotated[Retriever, Depends(get_retriever)],
    answer_generator: Annotated[
        AnswerGenerator,
        Depends(get_answer_generator),
    ],
) -> ChatResponse:
    """Retrieve supporting evidence and generate an answer."""

    if not request.question.strip():
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    retrieved_chunks = retriever.retrieve(
        question=request.question,
    )

    return answer_generator.generate(
        question=request.question,
        chunks=retrieved_chunks,
    )
