from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import SecretStr

from app.core.config import settings
from app.generation.client import GroqClient


@pytest.fixture
def mock_client():
    return Mock()


@pytest.fixture
def groq_client(mock_client, monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", SecretStr(""))
    return GroqClient(client=mock_client)


def test_groq_client_uses_configured_model(groq_client):
    assert groq_client.model == settings.llm_model


def test_groq_client_uses_injected_client(groq_client, mock_client):
    assert groq_client.client is mock_client


def test_groq_client_rejects_missing_api_key(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", SecretStr(""))

    with pytest.raises(ValueError, match="GROQ_API_KEY is not configured"):
        GroqClient()


def test_generate_sends_prompts_to_llm(groq_client, mock_client):
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="  Registration starts online.  ")
            )
        ]
    )

    result = groq_client.generate(
        system_prompt="Answer using the supplied evidence.",
        user_prompt="How do I register?",
    )

    assert result == "Registration starts online."

    mock_client.chat.completions.create.assert_called_once_with(
        model=settings.llm_model,
        messages=[
            {
                "role": "system",
                "content": "Answer using the supplied evidence.",
            },
            {
                "role": "user",
                "content": "How do I register?",
            },
        ],
        temperature=0.2,
    )


@pytest.mark.parametrize("content", [None, "", "   "])
def test_generate_rejects_empty_llm_response(groq_client, mock_client, content):
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )

    with pytest.raises(RuntimeError, match="LLM returned an empty response"):
        groq_client.generate(
            system_prompt="System instructions.",
            user_prompt="User question.",
        )
