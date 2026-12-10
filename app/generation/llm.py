"""
ClauseIQ — Gemini LLM Wrapper
Handles communication with the Google Gemini API (Free Tier) for answer generation.

Primary model: gemini-flash-latest
Fallback:      gemini-flash-lite-latest (auto-switch on 429 / 503 / quota errors)
"""

import os
import re
import time
from collections.abc import Iterator
from typing import TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.generation.prompt import build_answer_prompt

T = TypeVar("T", bound=BaseModel)

PRIMARY_MODEL = "gemini-flash-latest"
FALLBACK_MODEL = "gemini-flash-lite-latest"
_RETRYABLE_MARKERS = (
    "503", "504", "500", "429",
    "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "INTERNAL",
    "timed out", "timeout",
)


def _is_retryable(err: Exception) -> bool:
    err_str = str(err).lower()
    return any(marker.lower() in err_str for marker in _RETRYABLE_MARKERS)


def _fallback_for(model: str) -> str:
    return FALLBACK_MODEL if model != FALLBACK_MODEL else PRIMARY_MODEL


def _usage_tokens(response) -> tuple[int, int]:
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return 0, 0
    prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
    completion_tokens = getattr(usage, "candidates_token_count", 0) or 0
    return int(prompt_tokens), int(completion_tokens)


def _strip_json_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_structured_response(response, response_schema: type[T]) -> tuple[T, str]:
    parsed = getattr(response, "parsed", None)
    raw_text = (getattr(response, "text", None) or "").strip()
    if isinstance(parsed, response_schema):
        return parsed, raw_text or parsed.model_dump_json()
    if isinstance(parsed, dict):
        model_obj = response_schema.model_validate(parsed)
        return model_obj, raw_text or model_obj.model_dump_json()
    cleaned = _strip_json_fences(raw_text)
    model_obj = response_schema.model_validate_json(cleaned)
    return model_obj, raw_text


class GeminiLLM:
    """
    Thin wrapper around Google Gemini API for RAG answer generation.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = PRIMARY_MODEL,
        request_timeout_ms: int = 30_000,
        primary_cooldown_seconds: float = 60.0,
    ):
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "GOOGLE_API_KEY not found. Set it in your .env file or environment."
            )
        self.model = model
        self.primary_cooldown_seconds = primary_cooldown_seconds
        self._primary_cooldown_until: float = 0.0
        # Disable SDK's slow multi-attempt exponential backoff (which stalls 30-45s on 429/503)
        # so we fail fast and immediately switch to gemini-flash-lite-latest.
        http_options = types.HttpOptions(
            timeout=request_timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        self._client = genai.Client(api_key=self.api_key, http_options=http_options)
        print(f"Gemini LLM initialized: {self.model}")

    def _ordered_models(self) -> list[str]:
        """Return [first_model, fallback_model], respecting primary cooldown."""
        fallback = _fallback_for(self.model)
        if time.monotonic() < self._primary_cooldown_until:
            return [fallback, self.model]
        return [self.model, fallback]

    def _mark_primary_cooldown(self, failed_model: str) -> None:
        if failed_model == self.model and self.primary_cooldown_seconds > 0:
            self._primary_cooldown_until = time.monotonic() + self.primary_cooldown_seconds

    @staticmethod
    def _config(temperature: float, max_tokens: int) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    def generate(
        self,
        question: str,
        chunks: list[dict],
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> dict:
        """
        Generate an answer for a question given retrieved chunks.

        Returns:
            dict with keys: answer, model (the model actually used),
            prompt_tokens, completion_tokens
        """
        prompt = build_answer_prompt(question=question, chunks=chunks)
        config = self._config(temperature, max_tokens)

        models_to_try = self._ordered_models()
        used_model = models_to_try[0]
        try:
            response = self._client.models.generate_content(
                model=used_model, contents=prompt, config=config,
            )
        except Exception as e:
            if not _is_retryable(e):
                raise
            self._mark_primary_cooldown(used_model)
            fallback_model = models_to_try[1]
            print(f"  [Notice: {used_model} unavailable/rate-limited, falling back to {fallback_model}]")
            used_model = fallback_model
            response = self._client.models.generate_content(
                model=used_model, contents=prompt, config=config,
            )

        answer = response.text.strip() if response.text else ""
        prompt_tokens, completion_tokens = _usage_tokens(response)

        return {
            "answer": answer,
            "model": used_model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    def generate_stream(
        self,
        question: str,
        chunks: list[dict],
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> Iterator[dict]:
        """
        Stream an answer token-by-token.

        Yields:
            {"type": "token", "text": str}  for each text delta
            {"type": "done", "answer", "model", "prompt_tokens", "completion_tokens"}
            once at the end.

        Fallback: if the primary model fails before any text is produced
        (429 / 503 / quota), the stream restarts on the fallback model.
        Errors after text has been emitted are re-raised (no duplicate output).
        """
        prompt = build_answer_prompt(question=question, chunks=chunks)
        config = self._config(temperature, max_tokens)

        models_to_try = self._ordered_models()
        for attempt, used_model in enumerate(models_to_try):
            parts: list[str] = []
            prompt_tokens = completion_tokens = 0
            try:
                stream = self._client.models.generate_content_stream(
                    model=used_model, contents=prompt, config=config,
                )
                for chunk in stream:
                    p, c = _usage_tokens(chunk)
                    if p or c:
                        prompt_tokens, completion_tokens = p, c
                    text = getattr(chunk, "text", None)
                    if text:
                        parts.append(text)
                        yield {"type": "token", "text": text}
            except Exception as e:
                is_last = attempt == len(models_to_try) - 1
                if parts or is_last or not _is_retryable(e):
                    raise
                self._mark_primary_cooldown(used_model)
                print(f"  [Notice: {used_model} unavailable/rate-limited, falling back to {models_to_try[attempt + 1]}]")
                continue

            yield {
                "type": "done",
                "answer": "".join(parts).strip(),
                "model": used_model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
            return

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> dict:
        """
        Generate a schema-validated Pydantic object using Gemini JSON mode
        (`response_mime_type="application/json"` + `response_schema`).

        Uses an 8192-token output budget so Gemini Flash thinking tokens and the
        structured JSON response both fit without truncation. Reuses the same
        fail-fast retry, 60s primary cooldown, and `gemini-flash-lite-latest` fallback.

        Returns:
            dict with keys: parsed (response_schema instance), raw_text,
            model (actual model used), prompt_tokens, completion_tokens
        """
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
            response_schema=response_schema,
        )

        models_to_try = self._ordered_models()
        last_err: Exception | None = None
        for attempt, used_model in enumerate(models_to_try):
            is_last = attempt == len(models_to_try) - 1
            try:
                response = self._client.models.generate_content(
                    model=used_model, contents=prompt, config=config,
                )
                parsed, raw_text = _parse_structured_response(response, response_schema)
                prompt_tokens, completion_tokens = _usage_tokens(response)
                return {
                    "parsed": parsed,
                    "raw_text": raw_text,
                    "model": used_model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
            except Exception as e:
                last_err = e
                retryable = _is_retryable(e) or "json_invalid" in str(e) or "EOF while parsing" in str(e)
                if is_last or not retryable:
                    raise
                self._mark_primary_cooldown(used_model)
                print(
                    f"  [Notice: {used_model} failed ({type(e).__name__}), "
                    f"falling back to {models_to_try[attempt + 1]}]"
                )
        raise last_err if last_err is not None else RuntimeError("Structured generation failed")  # pragma: no cover
