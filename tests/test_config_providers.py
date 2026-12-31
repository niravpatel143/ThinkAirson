from __future__ import annotations

import io
import json
import logging

import pytest

from tests.conftest import NetworkProvider, ScriptedProvider, engine_with
from thinkairson import ConfigurationError, InvalidOutputError, ProviderError, ThinkAirson
from thinkairson.config import ExecutionMode, ThinkAirsonConfig
from thinkairson.logs import JsonFormatter, redact
from thinkairson.providers import LLMProvider, ProviderHealth, ProviderRegistry


def test_defaults_are_offline_without_a_model():
    config = ThinkAirsonConfig()
    assert config.mode is ExecutionMode.OFFLINE
    assert config.provider is None


def test_unknown_and_invalid_settings_are_rejected_without_echoing_values():
    with pytest.raises(ConfigurationError, match="api_key") as caught:
        ThinkAirsonConfig.load({"api_key": "super-secret-value"})
    assert "super-secret-value" not in str(caught.value)
    with pytest.raises(ConfigurationError, match="max_tasks"):
        ThinkAirson({"max_tasks": 10_000})


def test_from_env():
    env = {"THINKAIRSON_MODE": "hybrid", "THINKAIRSON_MAX_TASKS": "5", "PATH": "x"}
    config = ThinkAirsonConfig.from_env(env, max_evidence=3)
    assert (config.mode, config.max_tasks, config.max_evidence) == (ExecutionMode.HYBRID, 5, 3)
    with pytest.raises(ConfigurationError, match="mod"):
        ThinkAirsonConfig.from_env({"THINKAIRSON_MOD": "offline"})


def test_online_mode_needs_something_to_read():
    with pytest.raises(ConfigurationError, match="search_provider"):
        ThinkAirson({"mode": "online"}).research("costs?")


def test_registry_rules():
    registry = ProviderRegistry(ExecutionMode.HYBRID, LLMProvider)
    registry.register(ScriptedProvider("x"))
    with pytest.raises(ConfigurationError, match="already"):
        registry.register(ScriptedProvider("y"))
    registry.register(ScriptedProvider("y"), replace=True)
    registry.register(NetworkProvider("z"))
    assert registry.names() == ["cloud", "scripted"]
    assert registry.get("cloud").name == "cloud"
    with pytest.raises(ConfigurationError, match="not registered"):
        registry.get("missing")


def test_provider_must_declare_locality():
    class Undeclared(LLMProvider):
        name = "undeclared"

        def generate(self, request):
            raise NotImplementedError

        def health(self):
            return ProviderHealth(available=False)

    with pytest.raises(ConfigurationError, match="ProviderLocality"):
        ThinkAirson().register_provider(Undeclared())


def test_offline_mode_never_calls_a_network_provider(proposals):
    provider = NetworkProvider("{}")
    tw = engine_with(provider)
    with pytest.raises(ConfigurationError, match="offline"):
        tw.research("costs?", documents=proposals)
    with pytest.raises(ConfigurationError, match="offline"):
        tw.provider_health()
    assert provider.requests == []


def test_configured_but_missing_provider_is_an_error(proposals):
    with pytest.raises(ConfigurationError, match="not registered"):
        ThinkAirson({"provider": "missing"}).research("costs?", documents=proposals)


def test_health():
    class Broken(ScriptedProvider):
        def health(self):
            raise OSError("down")

    assert engine_with(ScriptedProvider("x")).provider_health().available
    health = engine_with(Broken("x")).provider_health()
    assert (health.available, health.detail) == (False, "OSError")


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Bearer abcdef123456",
        "api_key=abcdef123456",
        '{"api_key": "abcdef123456"}',
        "bad key sk-abcdef1234567890",
        "https://user:abcdef123456@host/x",
    ],
)
def test_redaction(text):
    assert "abcdef123456" not in redact(text)
    assert "[REDACTED]" in redact(text)


def test_logs_are_json_and_contain_no_content(proposals):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("thinkairson")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        ThinkAirson().research("What does Gujarat accounting cost?", documents=proposals)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(logging.NOTSET)
    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert records[-1]["event"] == "research finished"
    assert records[-1]["evidence"] > 0
    assert "Gujarat" not in stream.getvalue()


def test_error_types():
    assert issubclass(InvalidOutputError, ProviderError)
