from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.api.routes import get_answer_generator, get_retriever
from app.api.schemas import ChatResponse, SourceReference
from app.main import app
from app.retrieval.schemas import RetrievedChunk


@pytest.fixture
def mock_retriever():
    retriever = Mock()

    retriever.retrieve.return_value = [
        RetrievedChunk(
            chunk_id="chunk-001",
            document_id="admission-guide",
            document_name="Admission Guide.pdf",
            page_number=2,
            text="Applicants must complete the online registration form.",
            score=0.91,
        )
    ]

    return retriever


@pytest.fixture
def mock_answer_generator():
    generator = Mock()

    generator.generate.return_value = ChatResponse(
        answer="Complete the online registration form.",
        sources=[
            SourceReference(
                document_name="Admission Guide.pdf",
                page_number=2,
                chunk_id="chunk-001",
            )
        ],
        status="answered",
    )

    return generator


@pytest.fixture
def client(mock_retriever, mock_answer_generator):
    app.dependency_overrides[get_retriever] = lambda: mock_retriever
    app.dependency_overrides[get_answer_generator] = lambda: mock_answer_generator

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.pop(get_retriever, None)
    app.dependency_overrides.pop(get_answer_generator, None)


def test_chat_endpoint_returns_generated_answer(
    client, mock_retriever, mock_answer_generator
):
    response = client.post(
        "/api/v1/chat",
        json={"question": "How do I register?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "Complete the online registration form."
    assert data["status"] == "answered"
    assert data["sources"] == [
        {
            "document_name": "Admission Guide.pdf",
            "page_number": 2,
            "chunk_id": "chunk-001",
        }
    ]

    mock_retriever.retrieve.assert_called_once_with(question="How do I register?")

    mock_answer_generator.generate.assert_called_once()


def test_chat_endpoint_returns_insufficient_evidence(
    client, mock_retriever, mock_answer_generator
):
    mock_retriever.retrieve.return_value = []

    mock_answer_generator.generate.return_value = ChatResponse(
        answer="I could not find sufficient information.",
        sources=[],
        status="insufficient_evidence",
    )

    response = client.post(
        "/api/v1/chat",
        json={"question": "What is the application deadline?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "insufficient_evidence"
    assert data["sources"] == []

    mock_answer_generator.generate.assert_called_once_with(
        question="What is the application deadline?",
        chunks=[],
    )


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_chat_endpoint_rejects_empty_or_whitespace_question(
    client, mock_retriever, mock_answer_generator, question
):
    response = client.post(
        "/api/v1/chat",
        json={"question": question},
    )

    assert response.status_code == 422

    mock_retriever.retrieve.assert_not_called()
    mock_answer_generator.generate.assert_not_called()


def test_chat_endpoint_rejects_missing_question(client):
    response = client.post(
        "/api/v1/chat",
        json={},
    )

    assert response.status_code == 422
