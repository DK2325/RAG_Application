import pytest
import requests

from rag.client import EMBED_BATCH_SIZE, NvidiaAPIError, NvidiaClient, strip_thinking


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self._body = body if body is not None else {}
        self.headers = headers or {}
        self.text = str(self._body)

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, json, headers, timeout):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def chat_body(content, finish_reason="stop"):
    return {"choices": [{"message": {"content": content, "reasoning_content": "secret"}, "finish_reason": finish_reason}]}


def make_client(settings, responses):
    session = FakeSession(responses)
    sleeps = []
    return NvidiaClient(settings, session=session, sleep=sleeps.append), session, sleeps


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Plain answer", "Plain answer"),
        ("<think>reasoning here</think>\nThe answer.", "The answer."),
        ("<THINK>a</THINK>One<think>b</think> two", "One two"),
        ("reasoning opened by the template</think>Answer", "Answer"),
        ("Answer<think>cut off mid thought", "Answer"),
        ("<think>never finished", ""),
        (None, ""),
    ],
)
def test_strip_thinking(raw, expected):
    assert strip_thinking(raw) == expected


def test_chat_sends_expected_payload_and_drops_reasoning(settings):
    client, session, _ = make_client(settings, [FakeResponse(body=chat_body("<think>x</think>Hello"))])
    reply = client.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2, reasoning_effort="none")
    assert reply == "Hello"
    payload = session.calls[0]["json"]
    assert payload["model"] == settings.llm_model
    assert payload["stream"] is False
    assert payload["reasoning_effort"] == "none"
    assert payload["max_tokens"] == 50
    assert session.calls[0]["url"].endswith("/chat/completions")
    assert session.calls[0]["headers"]["Authorization"] == "Bearer test-key"


def test_chat_omits_reasoning_effort_when_empty(settings):
    client, session, _ = make_client(settings, [FakeResponse(body=chat_body("ok"))])
    client.chat([{"role": "user", "content": "hi"}], max_tokens=5, reasoning_effort="")
    assert "reasoning_effort" not in session.calls[0]["json"]


def test_chat_with_no_content_returns_empty_string(settings):
    client, _, _ = make_client(settings, [FakeResponse(body=chat_body(None, finish_reason="length"))])
    assert client.chat([{"role": "user", "content": "hi"}], max_tokens=5) == ""


def test_embed_batches_and_keeps_order(settings):
    texts = [f"text {i}" for i in range(EMBED_BATCH_SIZE + 6)]

    def body(batch_start, count):
        # Return items out of order; the client must sort them by index.
        items = [{"index": i, "embedding": [float(batch_start + i), 1.0]} for i in range(count)]
        return {"data": list(reversed(items))}

    client, session, _ = make_client(
        settings, [FakeResponse(body=body(0, EMBED_BATCH_SIZE)), FakeResponse(body=body(EMBED_BATCH_SIZE, 6))]
    )
    vectors = client.embed(texts, "passage")
    assert vectors.shape == (len(texts), 2)
    assert vectors[:, 0].tolist() == [float(i) for i in range(len(texts))]
    assert [len(call["json"]["input"]) for call in session.calls] == [EMBED_BATCH_SIZE, 6]
    assert session.calls[0]["json"]["input_type"] == "passage"
    assert session.calls[0]["json"]["truncate"] == "END"


def test_embed_rejects_bad_input_type(settings):
    client, _, _ = make_client(settings, [])
    with pytest.raises(ValueError):
        client.embed(["x"], "document")


def test_retries_rate_limit_then_succeeds(settings):
    client, session, sleeps = make_client(
        settings,
        [FakeResponse(429, headers={"Retry-After": "2"}), FakeResponse(503), FakeResponse(body=chat_body("done"))],
    )
    assert client.chat([{"role": "user", "content": "hi"}], max_tokens=5) == "done"
    assert len(session.calls) == 3
    assert sleeps == [2.0, 2.0]  # Retry-After honoured, then exponential backoff


def test_gives_up_after_max_retries(settings):
    client, session, _ = make_client(settings, [FakeResponse(503)] * 3)
    with pytest.raises(NvidiaAPIError) as error:
        client.chat([{"role": "user", "content": "hi"}], max_tokens=5)
    assert error.value.status == 503
    assert len(session.calls) == settings.max_retries + 1


@pytest.mark.parametrize(
    "status, body, expected",
    [
        (401, {"detail": "bad key"}, "rejected the API key"),
        (410, {"detail": "end of life"}, "has been retired"),
        (404, {"detail": "Function not found"}, "not available to this account"),
        (400, {"message": "Invalid request"}, "Details: Invalid request"),
    ],
)
def test_errors_are_readable(settings, status, body, expected):
    client, _, _ = make_client(settings, [FakeResponse(status, body)])
    with pytest.raises(NvidiaAPIError, match=expected):
        client.chat([{"role": "user", "content": "hi"}], max_tokens=5)


def test_connection_errors_are_retried_then_reported(settings):
    client, session, sleeps = make_client(settings, [requests.ConnectionError("down")] * 3)
    with pytest.raises(NvidiaAPIError, match="Could not reach"):
        client.embed(["x"], "query")
    assert len(session.calls) == 3
    assert sleeps == [1.0, 2.0]


def test_timeout_is_reported_without_retry(settings):
    client, session, _ = make_client(settings, [requests.Timeout("slow")])
    with pytest.raises(NvidiaAPIError, match="did not respond"):
        client.embed(["x"], "query")
    assert len(session.calls) == 1
