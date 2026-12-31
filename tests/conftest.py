"""Shared fixtures. ScriptedProvider is a test double: it proves nothing about real models."""

from __future__ import annotations

import json
import socket
from collections.abc import Callable

import pytest

from thinkairson import ThinkAirson
from thinkairson.providers import (
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    ProviderHealth,
    ProviderLocality,
)

PROPOSAL_A = """# Proposal A

## Pricing

The document processing service costs ₹40,000 to launch. Monthly hosting is Rs. 2,000.

## Risks

The main risk is slow customer adoption. Accuracy problems could cause refunds.

## Market

Small accounting firms in Gujarat are the target customers.
"""

PROPOSAL_B = """# Proposal B

## Pricing

The chatbot agency needs an investment of ₹90,000 before launch.

## Benefits

Recurring revenue from support contracts is the biggest benefit.

## Risks

Competition from larger agencies is a serious threat.
"""


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """Any connection that is not loopback fails the default suite."""
    if request.node.get_closest_marker("real_sockets"):
        return
    connect, lookup = socket.socket.connect, socket.getaddrinfo

    def guarded_connect(self, address):
        assert address[0] in ("127.0.0.1", "::1"), "network access attempted"
        return connect(self, address)

    def guarded_lookup(host, *args, **kwargs):
        assert host in ("127.0.0.1", "::1", "localhost"), "network access attempted"
        return lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_lookup)


@pytest.fixture
def proposals(tmp_path):
    a, b = tmp_path / "proposal_a.md", tmp_path / "proposal_b.md"
    a.write_text(PROPOSAL_A, encoding="utf-8")
    b.write_text(PROPOSAL_B, encoding="utf-8")
    return [a, b]


Reply = str | Exception | Callable[[GenerationRequest], str]


class ScriptedProvider(LLMProvider):
    name = "scripted"
    locality = ProviderLocality.LOCAL

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return GenerationResponse(text=reply(request) if callable(reply) else reply)

    def health(self) -> ProviderHealth:
        return ProviderHealth(available=True)


class NetworkProvider(ScriptedProvider):
    name = "cloud"
    locality = ProviderLocality.NETWORK


def statements(*items: tuple[str, list[str]]) -> str:
    return json.dumps({"statements": [{"text": t, "evidence_ids": e} for t, e in items]})


def engine_with(provider: LLMProvider, **config: object) -> ThinkAirson:
    settings = {"provider": provider.name, "retry_backoff_seconds": 0, **config}
    tw = ThinkAirson(settings)
    tw.register_provider(provider)
    return tw
