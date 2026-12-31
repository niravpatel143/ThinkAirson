"""Opt-in checks against a real Ollama. Set THINKAIRSON_TEST_OLLAMA_MODEL to an installed model."""

from __future__ import annotations

import os

import pytest

from thinkairson import ResearchStatus, ThinkAirson

MODEL = os.environ.get("THINKAIRSON_TEST_OLLAMA_MODEL")
pytestmark = [
    pytest.mark.ollama,
    pytest.mark.skipif(not MODEL, reason="THINKAIRSON_TEST_OLLAMA_MODEL is not set"),
]


def test_real_model_returns_schema_valid_cited_output(proposals):
    """Checks integration only. It does not judge whether the answer is right."""
    tw = ThinkAirson({"provider": "ollama", "model": MODEL, "max_output_tokens": 400})
    assert tw.provider_health().available
    result = tw.research("What does the document processing service cost?", documents=proposals)
    print(result.answer)
    assert result.status is ResearchStatus.COMPLETED, result.errors
    assert result.metadata["synthesis"] == "model"
    assert any(claim.evidence_ids for claim in result.claims)


def test_real_model_checks_and_scores(proposals):
    """Checks that replies fit the schemas. Printed judgements need a human to assess them."""
    tw = ThinkAirson(
        {"provider": "ollama", "model": MODEL, "verifier": "model", "max_output_tokens": 600}
    )
    report = tw.verify(["The document processing service costs ₹90,000."], documents=proposals)
    print(report.claims)
    assert report.status is ResearchStatus.COMPLETED, report.errors
    assert report.claims[0].method == "model"
    assert report.claims[0].status != "supported"  # the amounts differ, whatever the model says
    result = tw.compare(["proposal_a", "proposal_b"], ["startup_cost", "risk"], documents=proposals)
    print(result.comparison)
    assert result.comparison.cell("proposal_a", "startup_cost").method == "measured"


def test_openai_compatible_provider_against_a_real_server(proposals):
    """Ollama also speaks the OpenAI protocol. This does not show that OpenAI itself works."""
    tw = ThinkAirson(
        {
            "provider": "openai-compatible",
            "compatible_url": "http://127.0.0.1:11434/v1",
            "compatible_is_local": True,
            "model": MODEL,
            "max_output_tokens": 400,
        }
    )
    assert tw.provider_health().available
    result = tw.research("What does the document processing service cost?", documents=proposals)
    print(result.answer)
    assert result.status is ResearchStatus.COMPLETED, result.errors
    assert result.metadata["synthesis"] == "model"
