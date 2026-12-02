from fastapi.testclient import TestClient

from app.api import routes
from app.api.routes import get_answer_generator, get_retriever
from app.main import app


def test_lifespan_closes_cached_clients(monkeypatch):
    """Verify cached service clients are closed during application shutdown."""

    get_retriever.cache_clear()
    get_answer_generator.cache_clear()

    class FakeRetriever:
        closed = False

        def close(self):
            self.closed = True

    class FakeLLMClient:
        closed = False

        def close(self):
            self.closed = True

    class FakeAnswerGenerator:
        def __init__(self, llm_client):
            self.llm_client = llm_client

    fake_retriever = FakeRetriever()
    fake_llm_client = FakeLLMClient()
    fake_answer_generator = FakeAnswerGenerator(fake_llm_client)

    monkeypatch.setattr(
        routes,
        "Retriever",
        lambda: fake_retriever,
    )
    monkeypatch.setattr(
        routes,
        "AnswerGenerator",
        lambda: fake_answer_generator,
    )

    try:
        with TestClient(app):
            assert get_retriever() is fake_retriever
            assert get_answer_generator() is fake_answer_generator

            assert not fake_retriever.closed
            assert not fake_llm_client.closed

        assert fake_retriever.closed
        assert fake_llm_client.closed

        assert get_retriever.cache_info().currsize == 0
        assert get_answer_generator.cache_info().currsize == 0

    finally:
        get_retriever.cache_clear()
        get_answer_generator.cache_clear()
