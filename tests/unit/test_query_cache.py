import json
from unittest.mock import Mock

import pytest

from app.retrieval.query_cache import CachedQueryRewriter


@pytest.fixture
def mock_rewriter():
    rewriter = Mock()
    rewriter.rewrite.return_value = [
        "Application eligibility requirements",
        "Admission application procedure",
    ]
    return rewriter


def test_cache_miss_calls_rewriter_and_saves_results(
    tmp_path,
    mock_rewriter,
):
    cache_path = tmp_path / "query_cache.json"

    cached_rewriter = CachedQueryRewriter(
        cache_path=cache_path,
        rewriter=mock_rewriter,
        model_name="test-model",
    )

    results = cached_rewriter.rewrite("How do I apply?")

    assert results == mock_rewriter.rewrite.return_value
    mock_rewriter.rewrite.assert_called_once_with("How do I apply?")

    assert cached_rewriter.cache_misses == 1
    assert cached_rewriter.cache_hits == 0
    assert cache_path.exists()

    saved_cache = json.loads(cache_path.read_text(encoding="utf-8"))

    assert len(saved_cache["entries"]) == 1


def test_cache_hit_does_not_call_rewriter_again(
    tmp_path,
    mock_rewriter,
):
    cache_path = tmp_path / "query_cache.json"

    first_rewriter = CachedQueryRewriter(
        cache_path=cache_path,
        rewriter=mock_rewriter,
        model_name="test-model",
    )

    first_rewriter.rewrite("How do I apply?")

    mock_rewriter.rewrite.reset_mock()

    second_rewriter = CachedQueryRewriter(
        cache_path=cache_path,
        rewriter=mock_rewriter,
        model_name="test-model",
    )

    results = second_rewriter.rewrite("How do I apply?")

    assert results == [
        "Application eligibility requirements",
        "Admission application procedure",
    ]

    mock_rewriter.rewrite.assert_not_called()

    assert second_rewriter.cache_hits == 1
    assert second_rewriter.cache_misses == 0


def test_cache_reuses_case_and_whitespace_variations(
    tmp_path,
    mock_rewriter,
):
    cache_path = tmp_path / "query_cache.json"

    cached_rewriter = CachedQueryRewriter(
        cache_path=cache_path,
        rewriter=mock_rewriter,
        model_name="test-model",
    )

    cached_rewriter.rewrite("How do I apply?")

    results = cached_rewriter.rewrite("  HOW DO I APPLY?  ")

    assert results == mock_rewriter.rewrite.return_value
    assert mock_rewriter.rewrite.call_count == 1
    assert cached_rewriter.cache_hits == 1


def test_different_models_use_separate_cache_entries(
    tmp_path,
    mock_rewriter,
):
    cache_path = tmp_path / "query_cache.json"

    first = CachedQueryRewriter(
        cache_path=cache_path,
        rewriter=mock_rewriter,
        model_name="model-a",
    )

    first.rewrite("How do I apply?")

    second = CachedQueryRewriter(
        cache_path=cache_path,
        rewriter=mock_rewriter,
        model_name="model-b",
    )

    second.rewrite("How do I apply?")

    assert mock_rewriter.rewrite.call_count == 2
    assert second.cache_misses == 1


def test_invalid_cached_queries_are_regenerated(
    tmp_path,
    mock_rewriter,
):
    cache_path = tmp_path / "query_cache.json"

    cached_rewriter = CachedQueryRewriter(
        cache_path=cache_path,
        rewriter=mock_rewriter,
        model_name="test-model",
    )

    cached_rewriter.rewrite("How do I apply?")

    cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
    key = cached_rewriter._cache_key("How do I apply?")
    cache_data["entries"][key]["queries"] = ["Only one query"]

    cache_path.write_text(
        json.dumps(cache_data),
        encoding="utf-8",
    )

    second_rewriter = CachedQueryRewriter(
        cache_path=cache_path,
        rewriter=mock_rewriter,
        model_name="test-model",
    )

    results = second_rewriter.rewrite("How do I apply?")

    assert len(results) == 2
    assert second_rewriter.cache_misses == 1


def test_empty_question_is_rejected(tmp_path, mock_rewriter):
    cached_rewriter = CachedQueryRewriter(
        cache_path=tmp_path / "query_cache.json",
        rewriter=mock_rewriter,
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        cached_rewriter.rewrite("   ")

    mock_rewriter.rewrite.assert_not_called()


def test_failed_rewrite_is_not_cached(tmp_path):
    rewriter = Mock()
    rewriter.rewrite.side_effect = RuntimeError("LLM request failed")

    cache_path = tmp_path / "query_cache.json"

    cached_rewriter = CachedQueryRewriter(
        cache_path=cache_path,
        rewriter=rewriter,
    )

    with pytest.raises(RuntimeError, match="LLM request failed"):
        cached_rewriter.rewrite("How do I apply?")

    assert not cache_path.exists()
