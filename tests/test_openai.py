"""OpenAI-style protocol handling against a fake loopback server.

This does not show that OpenAI itself works. test_ollama_live.py runs the same provider against a
real server that speaks this protocol.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.conftest import statements
from thinkairson import ConfigurationError, ResearchStatus, ThinkAirson, ThinkAirsonConfig
from thinkairson.exceptions import ProviderError, ProviderTimeoutError
from thinkairson.providers import (
    GenerationRequest,
    OpenAICompatibleProvider,
    OpenAIProvider,
    ProviderLocality,
)

QUESTION = "What does the document processing service cost?"
KEY = "sk-test-0123456789abcdef"


def chunk(text="", reason=None):
    return {"choices": [{"delta": {"content": text}, "finish_reason": reason}]}


class FakeServer:
    def __init__(self) -> None:
        text = statements(("It costs ₹40,000.", ["E1"]))
        self.events: list = [chunk(text[:20]), chunk(text[20:]), chunk(reason="stop"), "[DONE]"]
        self.failures: list[tuple[int, dict]] = []  # served first, one per request
        self.requests: list[dict] = []
        self.keys: list[str | None] = []
        self.delay = 0.0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, data):
                self.send_response(status)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.keys.append(self.headers.get("Authorization"))
                self.send(200, json.dumps({"data": [{"id": "tiny"}]}).encode())

            def do_POST(self):
                fake.keys.append(self.headers.get("Authorization"))
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                if fake.failures:
                    status, reply = fake.failures.pop(0)
                    self.send(status, json.dumps(reply).encode())
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b": comment\n\n")
                try:
                    for event in fake.events:
                        data = event if isinstance(event, str) else json.dumps(event)
                        self.wfile.write(f"data: {data}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(fake.delay)
                except OSError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.01), daemon=True
        ).start()


@pytest.fixture
def fake():
    server = FakeServer()
    yield server
    server.server.shutdown()
    server.server.server_close()


def engine(fake, **config):
    return ThinkAirson(
        {
            "mode": "hybrid",
            "provider": "openai-compatible",
            "compatible_url": fake.url,
            "compatible_api_key": KEY,
            "model": "tiny",
            "max_retries": 0,
            **config,
        }
    )


def ask(fake, **request):
    provider = OpenAICompatibleProvider(fake.url, api_key=KEY, default_model="tiny")
    return provider.generate(GenerationRequest(system="s", prompt="p", **request))


def test_answers_through_the_engine(fake, proposals):
    result = engine(fake).research(QUESTION, documents=proposals)
    assert result.status is ResearchStatus.COMPLETED
    assert result.answer == "It costs ₹40,000. [E1]"
    body = fake.requests[0]
    assert body["response_format"]["json_schema"]["schema"]["type"] == "object"
    assert set(fake.keys) == {f"Bearer {KEY}"}
    assert KEY not in result.model_dump_json()


def test_unsupported_parameters_are_dropped_once_and_remembered(fake):
    def refuse(parameter):
        return 400, {"error": {"message": f"Unsupported: {parameter}", "param": parameter}}

    fake.failures = [
        refuse("temperature"),
        refuse("max_completion_tokens"),
        refuse("response_format"),
    ]
    provider = OpenAICompatibleProvider(fake.url, default_model="tiny")
    request = GenerationRequest(system="s", prompt="p", json_schema={"title": "Marker"})
    provider.generate(request)
    provider.generate(request)
    assert len(fake.requests) == 5
    for body in fake.requests[-2:]:
        assert body["max_tokens"] == 1024
        assert not {"temperature", "max_completion_tokens", "response_format"} & body.keys()
        assert "Marker" in body["messages"][0]["content"]


def test_errors_are_clear_and_never_show_the_key(fake):
    cases = [
        (401, {"error": {"message": f"Incorrect API key provided: {KEY}"}}, "refused the API key"),
        (429, {"error": {"message": f"slow down {KEY}"}}, "429"),
        (400, {"error": "bad things"}, "bad things"),
        (302, {}, "302"),  # redirects are not followed
    ]
    for status, body, words in cases:
        fake.failures = [(status, body)]
        with pytest.raises(ProviderError, match=words) as error:
            ask(fake)
        assert KEY not in str(error.value)
        assert error.value.retryable is (status == 429)


@pytest.mark.parametrize(
    ("events", "words"),
    [
        ([chunk("x", "length")], "output limit"),
        ([chunk("x", "content_filter")], "content filter"),
        ([chunk("x")], "closed the connection"),
        ([{"error": {"message": "overloaded"}}], "overloaded"),
        ([{"choices": [{"delta": {"refusal": "no"}}]}], "refused to answer"),
        (["not json"], "unreadable"),
        ([{"choices": ["x"]}], "Unexpected"),
    ],
)
def test_bad_streams_are_errors(fake, events, words):
    fake.events = events
    with pytest.raises(ProviderError, match=words):
        ask(fake)


def test_time_limit_and_cancellation(fake):
    fake.delay = 0.1
    fake.events = [chunk("x")] * 50
    with pytest.raises(ProviderTimeoutError):
        ask(fake, timeout_seconds=0.3)
    with pytest.raises(ProviderError, match="abandoned"):
        ask(fake, should_stop=lambda: True)


def test_health(fake):
    assert engine(fake).provider_health().available
    assert not engine(fake, model="other").provider_health().available


def test_offline_mode_needs_an_explicit_promise(fake, proposals):
    with pytest.raises(ConfigurationError, match="offline"):
        engine(fake, mode="offline").research(QUESTION, documents=proposals)
    assert fake.requests == []
    tw = engine(fake, mode="offline", compatible_is_local=True)
    assert tw.research(QUESTION, documents=proposals).status is ResearchStatus.COMPLETED
    with pytest.raises(ConfigurationError, match="this machine"):
        OpenAICompatibleProvider("https://example.com/v1", local=True)


def test_openai_is_network_and_its_key_goes_nowhere_else():
    assert OpenAIProvider(KEY).locality is ProviderLocality.NETWORK
    env = {"OPENAI_API_KEY": KEY, "THINKAIRSON_PROVIDER": "openai"}
    config = ThinkAirsonConfig.from_env(env)
    assert config.openai_api_key.get_secret_value() == KEY
    assert KEY not in repr(config) + config.model_dump_json()
    env["THINKAIRSON_PROVIDER"] = "openai-compatible"
    config = ThinkAirsonConfig.from_env(env)
    assert config.openai_api_key is None
    assert config.compatible_api_key is None
    with pytest.raises(ConfigurationError, match="openai_api_key"):
        ThinkAirson({"provider": "openai", "mode": "hybrid"})
    with pytest.raises(ConfigurationError, match="compatible_url"):
        ThinkAirson({"provider": "openai-compatible", "mode": "hybrid"})


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("ftp://x/v1", None),
        ("https://user:pw@x/v1", None),
        ("https://x:99999/v1", None),
        ("http://example.com/v1", KEY),  # would send the key unencrypted
        ("https://x/v1", "bad\r\nHeader: 1"),
    ],
)
def test_bad_settings(url, key):
    with pytest.raises(ConfigurationError) as error:
        OpenAICompatibleProvider(url, api_key=key)
    assert "pw" not in str(error.value)
