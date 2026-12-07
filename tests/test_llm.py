"""Unit tests for GeminiLLM — the google-genai client is fully mocked."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.generation.llm import FALLBACK_MODEL, PRIMARY_MODEL, GeminiLLM

CHUNKS = [{"text": "Deductible is $500.", "document": "policy_x", "page": 1}]


def _resp(text, p=10, c=5):
    usage = SimpleNamespace(prompt_token_count=p, candidates_token_count=c)
    return SimpleNamespace(text=text, usage_metadata=usage)


def _chunk(text, usage=None):
    return SimpleNamespace(text=text, usage_metadata=usage)


@pytest.fixture
def llm():
    with patch("app.generation.llm.genai.Client") as client_cls:
        client_cls.return_value = MagicMock()
        yield GeminiLLM(api_key="test-key")


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        GeminiLLM(api_key=None)


def test_generate_primary(llm):
    llm._client.models.generate_content.return_value = _resp("  Answer.  ", 42, 7)
    out = llm.generate("q?", CHUNKS)
    assert out == {"answer": "Answer.", "model": PRIMARY_MODEL,
                   "prompt_tokens": 42, "completion_tokens": 7}


def test_generate_fallback_reports_used_model(llm):
    """Bug fix: model must be the fallback model actually used, not self.model."""
    llm._client.models.generate_content.side_effect = [
        Exception("429 RESOURCE_EXHAUSTED"), _resp("Lite answer"),
    ]
    out = llm.generate("q?", CHUNKS)
    assert out["model"] == FALLBACK_MODEL
    assert out["answer"] == "Lite answer"
    second_call = llm._client.models.generate_content.call_args_list[1]
    assert second_call.kwargs["model"] == FALLBACK_MODEL


def test_generate_non_retryable_error_raises(llm):
    llm._client.models.generate_content.side_effect = Exception("400 INVALID_ARGUMENT")
    with pytest.raises(Exception, match="INVALID_ARGUMENT"):
        llm.generate("q?", CHUNKS)


def test_generate_stream_tokens_and_done(llm):
    final_usage = SimpleNamespace(prompt_token_count=33, candidates_token_count=4)
    llm._client.models.generate_content_stream.return_value = iter(
        [_chunk("Hello "), _chunk("world"), _chunk(None, final_usage)]
    )
    events = list(llm.generate_stream("q?", CHUNKS))
    assert [e["text"] for e in events if e["type"] == "token"] == ["Hello ", "world"]
    done = events[-1]
    assert done["type"] == "done"
    assert done["answer"] == "Hello world"
    assert done["model"] == PRIMARY_MODEL
    assert (done["prompt_tokens"], done["completion_tokens"]) == (33, 4)


def test_generate_stream_fallback_before_first_token(llm):
    def failing():
        raise Exception("503 UNAVAILABLE")
        yield  # pragma: no cover

    llm._client.models.generate_content_stream.side_effect = [
        failing(), iter([_chunk("Lite")]),
    ]
    events = list(llm.generate_stream("q?", CHUNKS))
    assert events[-1]["model"] == FALLBACK_MODEL
    assert events[-1]["answer"] == "Lite"


def test_generate_stream_error_after_tokens_is_raised(llm):
    def partial():
        yield _chunk("partial ")
        raise Exception("503 UNAVAILABLE")

    llm._client.models.generate_content_stream.return_value = partial()
    with pytest.raises(Exception, match="503"):
        list(llm.generate_stream("q?", CHUNKS))
    assert llm._client.models.generate_content_stream.call_count == 1


def test_primary_cooldown_skips_rate_limited_model(llm):
    """After a 429/503 on primary, next call goes straight to fallback during cooldown."""
    llm._client.models.generate_content.side_effect = [
        Exception("503 UNAVAILABLE"),
        _resp("First lite"),
        _resp("Second lite"),
    ]
    out1 = llm.generate("q1?", CHUNKS)
    out2 = llm.generate("q2?", CHUNKS)
    assert out1["model"] == FALLBACK_MODEL
    assert out2["model"] == FALLBACK_MODEL
    # Only 3 total calls (primary fail + fallback, then direct fallback) — no wasted 2nd primary hit
    assert llm._client.models.generate_content.call_count == 3
    assert llm._client.models.generate_content.call_args_list[2].kwargs["model"] == FALLBACK_MODEL

