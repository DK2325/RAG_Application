"""The one place that talks to NVIDIA's OpenAI-compatible inference API."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import requests

from .config import Settings

log = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 64
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_MAX_RETRY_DELAY = 30.0
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)


class NvidiaAPIError(RuntimeError):
    """A request to the NVIDIA API failed. The message is safe to show to users."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def strip_thinking(text: str | None) -> str:
    """Remove any reasoning the model wrote into its answer, leaving only the answer.

    Reasoning normally arrives in a separate ``reasoning_content`` field, which is never
    read. This also covers models and chat templates that put it inline in ``<think>`` tags.
    """
    if not text:
        return ""
    text = _THINK_BLOCK.sub("", text)
    # Some templates open the think tag inside the prompt, so only the closing tag comes back.
    text = _THINK_CLOSE.split(text)[-1]
    # An unclosed tag means the reply was cut off mid-thought; nothing after it is answer text.
    text = _THINK_OPEN.split(text)[0]
    return text.strip()


class NvidiaClient:
    def __init__(
        self,
        settings: Settings,
        *,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._session = session or requests.Session()
        self._sleep = sleep
        self._headers = {
            "Authorization": f"Bearer {settings.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def embed(self, texts: Sequence[str], input_type: str) -> np.ndarray:
        """Embed texts. Use input_type "passage" for document chunks and "query" for questions."""
        if input_type not in ("query", "passage"):
            raise ValueError(f"input_type must be 'query' or 'passage', not {input_type!r}")
        if not texts:
            raise ValueError("embed() needs at least one text")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = list(texts[start : start + EMBED_BATCH_SIZE])
            data = self._post(
                "embeddings",
                {
                    "model": self._settings.embed_model,
                    "input": batch,
                    "input_type": input_type,
                    "truncate": "END",
                },
            )
            try:
                items = sorted(data["data"], key=lambda item: item.get("index", 0))
                batch_vectors = [item["embedding"] for item in items]
            except (KeyError, TypeError) as exc:
                raise NvidiaAPIError("The embeddings API returned an unexpected response.") from exc
            if len(batch_vectors) != len(batch):
                raise NvidiaAPIError(
                    f"The embeddings API returned {len(batch_vectors)} vectors for {len(batch)} texts."
                )
            vectors.extend(batch_vectors)
        return np.asarray(vectors, dtype=np.float32)

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int,
        temperature: float | None = None,
        reasoning_effort: str = "",
    ) -> str:
        """Return the model's final answer with any reasoning removed. May be "" if it ran out of tokens."""
        payload: dict[str, Any] = {
            "model": self._settings.llm_model,
            "messages": [dict(m) for m in messages],
            "max_tokens": max_tokens,
            "stream": False,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort

        data = self._post("chat/completions", payload)
        try:
            choice = data["choices"][0]
            content = choice["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise NvidiaAPIError("The chat API returned an unexpected response.") from exc

        answer = strip_thinking(content)
        if not answer:
            log.warning("Model returned no answer text (finish_reason=%s)", choice.get("finish_reason"))
        return answer

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._settings.base_url}/{path}"
        attempts = self._settings.max_retries + 1
        for attempt in range(attempts):
            last_attempt = attempt == attempts - 1
            try:
                response = self._session.post(
                    url, json=payload, headers=self._headers, timeout=self._settings.request_timeout
                )
            except requests.Timeout as exc:
                raise NvidiaAPIError(
                    f"The NVIDIA API did not respond within {self._settings.request_timeout:g} seconds. "
                    "Try again, or raise NVIDIA_TIMEOUT."
                ) from exc
            except requests.ConnectionError as exc:
                if last_attempt:
                    raise NvidiaAPIError(
                        "Could not reach the NVIDIA API. Check your internet connection."
                    ) from exc
                delay = _backoff(attempt)
                log.warning("Connection to NVIDIA API failed; retrying in %.1fs", delay)
                self._sleep(delay)
                continue

            if response.status_code in _RETRY_STATUSES and not last_attempt:
                delay = _retry_delay(response, attempt)
                log.warning("NVIDIA API returned %s; retrying in %.1fs", response.status_code, delay)
                self._sleep(delay)
                continue
            if not response.ok:
                raise _error_for(response, payload.get("model", ""))
            try:
                return response.json()
            except ValueError as exc:
                raise NvidiaAPIError("The NVIDIA API returned a response that is not JSON.") from exc
        raise AssertionError("unreachable")  # the loop always returns or raises


def _backoff(attempt: int) -> float:
    return min(2.0**attempt, _MAX_RETRY_DELAY)


def _retry_delay(response: requests.Response, attempt: int) -> float:
    retry_after = response.headers.get("Retry-After", "")
    try:
        return min(max(float(retry_after), 0.0), _MAX_RETRY_DELAY)
    except ValueError:
        return _backoff(attempt)


def _error_for(response: requests.Response, model: str) -> NvidiaAPIError:
    status = response.status_code
    messages = {
        400: "The NVIDIA API rejected the request as invalid (400).",
        401: "NVIDIA rejected the API key (401). Check NVIDIA_API_KEY.",
        402: "The NVIDIA account has run out of credits (402).",
        403: f"This API key is not allowed to use '{model}' (403).",
        404: f"The model '{model}' is not available to this account (404). Choose another model in your settings.",
        410: f"The model '{model}' has been retired by NVIDIA (410). Choose another model in your settings.",
        422: "The NVIDIA API could not process the request (422).",
        429: "NVIDIA's rate limit was reached (429). Wait a minute and try again.",
    }
    message = messages.get(status, f"The NVIDIA API returned an error ({status}).")
    detail = _error_detail(response)
    if detail:
        message = f"{message} Details: {detail}"
    return NvidiaAPIError(message, status=status)


def _error_detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text.strip()[:300]
    if isinstance(body, dict):
        for key in ("detail", "message", "error"):
            value = body.get(key)
            if isinstance(value, dict):
                value = value.get("message")
            if isinstance(value, str) and value.strip():
                return value.strip()[:300]
    return ""
