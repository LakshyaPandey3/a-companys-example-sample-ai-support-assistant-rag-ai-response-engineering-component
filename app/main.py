from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import (
    get_answer_generator,
    get_retriever,
    router,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and resource cleanup."""

    try:
        yield
    finally:
        if get_retriever.cache_info().currsize:
            try:
                get_retriever().close()
            finally:
                get_retriever.cache_clear()

        if get_answer_generator.cache_info().currsize:
            try:
                get_answer_generator().llm_client.close()
            finally:
                get_answer_generator.cache_clear()


app = FastAPI(
    title="AI Support Assistant API",
    description=(
        "A retrieval-augmented generation (RAG) service "
        "for evidence-based question answering."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)
