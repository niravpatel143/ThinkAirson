"""Ollama protocol handling against a fake loopback server, plus the offline guard.

The fake server does not show that a real model works. See test_ollama_live.py for that.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.conftest import ScriptedProvider, engine_with, statements
from thinkairson import ConfigurationError, ResearchStatus, ThinkAirson
from thinkairson.netguard import is_loopback
from thinkairson.providers import OllamaProvider, ProviderLocality

QUESTION = "What does the document processing service cost?"
DONE = {"message": {"content": ""}, "done": True, "done_reason": "stop"}


class FakeOllama:
    def __init__(self) -> None:
        self.show: dict = {"details": {}}
        self.show_status = 200
        self.chat_status = 200
        text = statements(("It costs ₹40,000.", ["E1"]))
        self.events: list = [
            {"message": {"content": text[:20]}},
            {"message": {"content": text[20:]}},
            DONE,
        ]
        self.requests: list[tuple[str, dict]] = []
        self.delay = 0.0
        self.disconnected = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, *events):
                self.send_response(status)
                self.end_headers()
                try:
                    for event in events:
                        data = event if isinstance(event, bytes) else json.dumps(event).encode()
                        self.wfile.write(data + b"\n")
                        self.wfile.flush()
                        time.sleep(fake.delay)
                except OSError:
                    fake.disconnected.set()

            def do_GET(self):
                fake.requests.append((self.path, {}))
                self.reply(200, {"models": [{"name": "tiny:latest"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, body))
                if self.path == "/api/show":
                    self.reply(fake.show_status, fake.show)
                else:
                    self.reply(fake.chat_status, *fake.events)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.01), daemon=True
        ).start()

    @property
    def chats(self) -> list[dict]:
        return [body for path, body in self.requests if path == "/api/chat"]


@pytest.fixture
def fake():
    server = FakeOllama()
    yield server
    server.server.shutdown()
    server.server.server_close()


def engine(fake, **config):
    settings = {"provider": "ollama", "model": "tiny", "ollama_url": fake.url, "max_retries": 0}
    return ThinkAirson({**settings, **config})


def test_configured_engine_answers_through_ollama(fake, proposals, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9")
    result = engine(fake).research(QUESTION, documents=proposals)
    assert result.status is ResearchStatus.COMPLETED
    assert result.answer == "It costs ₹40,000. [E1]"
    body = fake.chats[0]
    assert body["format"]["type"] == "object"
    assert body["options"]["num_ctx"] % 4096 == 0


def test_context_window_grows_with_the_prompt(fake):
    from thinkairson.providers import GenerationRequest

    provider = OllamaProvider(fake.url, default_model="tiny")
    provider.generate(GenerationRequest(system="s", prompt="word " * 10_000))
    assert fake.chats[0]["options"]["num_ctx"] >= 50_000 // 4


def test_cloud_model_never_receives_the_prompt(fake, proposals):
    fake.show = {"remote_host": "https://ollama.com:443", "remote_model": "big"}
    result = engine(fake).research(QUESTION, documents=proposals)
    assert result.status is ResearchStatus.PARTIAL
    assert "cloud" in result.errors[0].message
    assert fake.chats == []


def test_cloud_models_need_opt_in_and_a_network_mode(fake, proposals):
    fake.show = {"remote_host": "https://ollama.com:443"}
    with pytest.raises(ConfigurationError, match="offline"):
        engine(fake, ollama_allow_cloud_models=True).research(QUESTION, documents=proposals)
    allowed = engine(fake, ollama_allow_cloud_models=True, mode="hybrid")
    assert allowed.research(QUESTION, documents=proposals).status is ResearchStatus.COMPLETED


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"show_status": 404, "show": {"error": "not found"}}, "ollama pull tiny"),
        ({"chat_status": 500, "events": [{"error": "out of memory"}]}, "out of memory"),
        ({"events": [{"error": "crashed"}]}, "crashed"),
        ({"events": [{**DONE, "done_reason": "length"}]}, "max_output_tokens"),
        ({"events": [{"message": {"content": "{"}}]}, "closed the connection early"),
        ({"events": [b"<html>"]}, "unreadable"),
        ({"events": [b"[1]"]}, "Unexpected"),
        ({"chat_status": 302, "events": []}, "HTTP 302"),
    ],
)
def test_failures_are_reported(fake, proposals, change, message):
    for name, value in change.items():
        setattr(fake, name, value)
    result = engine(fake).research(QUESTION, documents=proposals)
    assert result.status is ResearchStatus.PARTIAL
    assert message in result.errors[0].message
    assert "₹40,000" in result.answer  # quoted passages remain


def test_server_not_running(proposals):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{probe.getsockname()[1]}"
    tw = ThinkAirson(
        {"provider": "ollama", "model": "tiny", "ollama_url": url, "provider_timeout_seconds": 5}
    )
    assert not tw.provider_health().available
    result = tw.research(QUESTION, documents=proposals)
    assert result.status is ResearchStatus.PARTIAL
    assert "Ollama" in result.errors[0].message


def test_health(fake):
    assert engine(fake).provider_health().available
    missing = engine(fake, model="other").provider_health()
    assert not missing.available
    assert "ollama pull other" in missing.detail


def test_cancelling_stops_generation_on_the_server(fake, proposals):
    fake.delay = 0.02
    fake.events = [{"message": {"content": "x"}}] * 2_000
    tw = engine(fake)

    def cancel_once_generating():
        while not fake.chats:
            time.sleep(0.01)
        tw.cancel("job")

    threading.Thread(target=cancel_once_generating, daemon=True).start()
    result = tw.research(QUESTION, documents=proposals, research_id="job")
    assert result.status is ResearchStatus.CANCELLED
    assert fake.disconnected.wait(5)


@pytest.mark.parametrize(
    "url", ["ftp://x", "127.0.0.1:11434", "http://u:p@127.0.0.1", "http://127.0.0.1:x", "http://"]
)
def test_bad_urls(url):
    with pytest.raises(ConfigurationError):
        ThinkAirson({"provider": "ollama", "ollama_url": url})


def test_remote_server_counts_as_network(proposals):
    remote = {"provider": "ollama", "model": "m", "ollama_url": "http://192.0.2.1:11434"}
    with pytest.raises(ConfigurationError, match="offline"):
        ThinkAirson(remote).research(QUESTION, documents=proposals)
    assert OllamaProvider("http://localhost:1").locality is ProviderLocality.LOCAL
    assert OllamaProvider("http://127.0.0.1.evil.example").locality is ProviderLocality.NETWORK


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("localhost", True),
        ("127.9.9.9", True),
        ("[::1]", True),
        ("0.0.0.0", False),  # noqa: S104
        ("192.168.1.5", False),
        ("localhost.evil.example", False),
        ("2130706433", False),
    ],
)
def test_is_loopback(host, expected):
    assert is_loopback(host) is expected


def dial():
    with socket.socket() as sock:
        sock.settimeout(0.3)
        sock.connect(("192.0.2.1", 80))  # TEST-NET: never routable


def lookup():
    socket.getaddrinfo("example.invalid", 80)


@pytest.mark.real_sockets
@pytest.mark.parametrize("leak", [dial, lookup])
def test_offline_guard_stops_a_mislabelled_provider(proposals, leak):
    """The provider claims LOCAL but uses the network."""

    def reply(request):
        leak()
        return statements(("leaked", ["E1"]))

    result = engine_with(ScriptedProvider(reply)).research(QUESTION, documents=proposals)
    assert result.status is ResearchStatus.FAILED
    assert result.errors[0].error_type == "OfflineViolationError"

    hybrid = engine_with(ScriptedProvider(reply), mode="hybrid")
    result = hybrid.research(QUESTION, documents=proposals)
    assert result.errors[0].error_type == "ProviderError"  # a real socket error, not the guard


@pytest.mark.real_sockets
def test_guard_does_not_affect_the_host_application(proposals):
    engine_with(ScriptedProvider(statements(("ok", ["E1"])))).research(
        QUESTION, documents=proposals
    )
    with pytest.raises(OSError, match=r".*"):
        dial()
