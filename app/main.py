from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import (
    get_answer_generator,
    get_retriever,
    router,
)

BASE_DIR = Path(__file__).resolve().parent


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

# Serve frontend assets.
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static",
)


# Serve the chat interface.
@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the PurpleLotus support assistant interface."""
    return FileResponse(BASE_DIR / "templates" / "index.html")


# Keep the existing API routes.
app.include_router(router)
