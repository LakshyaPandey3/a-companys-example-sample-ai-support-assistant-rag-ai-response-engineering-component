from unittest.mock import Mock

import pytest

from app.retrieval.query_rewriter import (
    QUERY_REWRITE_SYSTEM_PROMPT,
    QueryRewriter,
)


@pytest.fixture
def mock_llm_client():
    client = Mock()
    client.generate.return_value = (
        '{"queries": ['
        '"Documented placement statistics", '
        '"Approved employment outcome figures"'
        "]}"
    )
    return client


@pytest.fixture
def query_rewriter(mock_llm_client):
    return QueryRewriter(llm_client=mock_llm_client)


def test_rewrite_returns_two_alternative_queries(query_rewriter):
    queries = query_rewriter.rewrite("What percentage of learners get placed in jobs?")

    assert queries == [
        "Documented placement statistics",
        "Approved employment outcome figures",
    ]


def test_rewrite_sends_original_question_to_llm(
    query_rewriter,
    mock_llm_client,
):
    question = "What percentage of learners get placed in jobs?"

    query_rewriter.rewrite(question)

    mock_llm_client.generate.assert_called_once()

    call_arguments = mock_llm_client.generate.call_args.kwargs

    assert call_arguments["system_prompt"] == QUERY_REWRITE_SYSTEM_PROMPT
    assert question in call_arguments["user_prompt"]


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_rewrite_rejects_empty_question(
    query_rewriter,
    mock_llm_client,
    question,
):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        query_rewriter.rewrite(question)

    mock_llm_client.generate.assert_not_called()


@pytest.mark.parametrize(
    "response",
    [
        "not valid JSON",
        '{"queries": ["only one query"]}',
        '{"queries": []}',
        '{"queries": ["", "valid query"]}',
        '{"queries": ["same query", "same query"]}',
        '{"queries": ["valid query", "   "]}',
        '{"queries": ["one", "two", "three"]}',
    ],
)
def test_rewrite_rejects_invalid_llm_output(
    query_rewriter,
    mock_llm_client,
    response,
):
    mock_llm_client.generate.return_value = response

    with pytest.raises(
        RuntimeError,
        match="invalid query-rewriting output",
    ):
        query_rewriter.rewrite("What is the application process?")


def test_rewrite_trims_query_whitespace(
    query_rewriter,
    mock_llm_client,
):
    mock_llm_client.generate.return_value = (
        '{"queries": ["  Admission requirements  ", "  Application eligibility  "]}'
    )

    queries = query_rewriter.rewrite("What are the admission requirements?")

    assert queries == [
        "Admission requirements",
        "Application eligibility",
    ]
