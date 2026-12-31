"""Opt-in check against a real SearXNG and the real web. Set THINKAIRSON_TEST_SEARXNG_URL."""

from __future__ import annotations

import os

import pytest

from thinkairson import ResearchStatus, ThinkAirson

URL = os.environ.get("THINKAIRSON_TEST_SEARXNG_URL")
pytestmark = [
    pytest.mark.searxng,
    pytest.mark.real_sockets,
    pytest.mark.skipif(not URL, reason="THINKAIRSON_TEST_SEARXNG_URL is not set"),
]


def test_real_search_reads_real_pages():
    """Checks integration only. It does not judge the quality of the sources."""
    tw = ThinkAirson({"mode": "online", "search_provider": "searxng", "searxng_url": URL})
    result = tw.research("What is the Python programming language used for?", depth="quick")
    assert result.status is ResearchStatus.COMPLETED, result.errors
    assert result.metadata["web_pages_read"] >= 1
    assert all(source.uri.startswith("http") for source in result.sources)
