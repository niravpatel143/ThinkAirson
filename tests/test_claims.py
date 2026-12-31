"""The wording rules. Each case is a statement, a passage, its context, and what we expect."""

from __future__ import annotations

import pytest

from thinkairson.claims import Quantity, extract_claims, judge, profile, quantities
from thinkairson.facets import matches

LAUNCH = "The document processing service costs ₹40,000 to launch."
CASES = [
    # supported
    ("The document processing service costs ₹40,000.", LAUNCH, "", "supports"),
    ("The document processing service costs under ₹50,000.", LAUNCH, "", "supports"),
    ("The document processing service costs Rs. 40k.", LAUNCH, "", "supports"),
    ("Proposal A costs Rs. 40,000", "To start, Proposal A costs ₹40,000.", "", "supports"),
    ("The drug is not safe.", "The drug is unsafe.", "", "supports"),
    ("Sales grew 5% in 2024.", "In 2024 sales increased by 5 percent.", "", "supports"),
    ("The fee is 1.5 lakh rupees.", "The fee is ₹1,50,000.", "", "supports"),
    # contradicted
    ("The document processing service costs ₹90,000.", LAUNCH, "", "contradicts"),
    ("The service costs ₹90,000.", "The service costs ₹40,000, not ₹90,000.", "", "contradicts"),
    ("The drug is safe.", "The drug is not safe.", "", "contradicts"),
    ("Proposal A costs ₹90,000", LAUNCH, "Proposal A", "contradicts"),
    ("The drug is safe.", "The drug is unsafe.", "", "contradicts"),
    ("Prices rose 5% in 2024.", "Prices fell 5% in 2024.", "", "contradicts"),
    ("The company was founded in 1998.", "The company was founded in 2001.", "", "contradicts"),
    # close, but not enough to say 'supported'
    ("Accuracy problems cause refunds.", "Accuracy problems could cause refunds.", "", "partial"),
    ("Proposal A costs ₹40,000", LAUNCH, "Proposal A", "partial"),
    ("Git is a centralized control system.", "Git is a control system.", "", "partial"),
    ("Neptune is a moon.", "A picture of Neptune's moons.", "", "partial"),
    ("Git was released in 2005.", "Version 2 of Git was released in 2014.", "", "unrelated"),
    ("Saturn is a star.", "Ptolemy believed Saturn and stars orbit Earth.", "", "partial"),
    ("The Earth is flat.", "Is the Earth flat?", "", "unrelated"),
    ("The Moon is a planet.", "The Moon is what we call a satellite of a planet.", "", "partial"),
    ("Google acquired Fitbit.", "Fitbit acquired Google.", "", "partial"),
    ("Solar costs ₹60,000 per kW.", "Solar costs ₹55,000 to ₹85,000 per kW.", "", "partial"),
    ("The service costs $40,000.", "The service costs ₹40,000.", "", "partial"),
    ("The plan costs ₹500 monthly.", "The plan costs ₹500 per year.", "", "unrelated"),
    ("The service costs ₹40,000 in 2025.", "The service costs ₹40,000.", "", "partial"),
    # found by checking real pages
    (
        "SQLite is a client server database engine.",
        "Unlike client-server database systems, the SQLite engine has no standalone processes.",
        "",
        "partial",
    ),
    (
        "Python 3.0 was released in 2005.",
        "Python 3.0, released in 2008, was a major revision.",
        "",
        "contradicts",
    ),
    ("Python 3.0 was released in 2008.", "Python 2 was released in 2008.", "", "unrelated"),
    ("Python 3.0 was released.", "Bug fix releases,[189] of Python came out.", "", "unrelated"),
    # about something else
    ("The tower is in London.", "The tower is in Paris.", "", "unrelated"),
    ("SQLite costs $5.", "The book about databases costs $9.", "SQLite", "unrelated"),
    ("Proposal B costs ₹40,000", LAUNCH, "Proposal A", "unrelated"),
    ("Germany has 84 million people.", "France has 68 million people.", "", "unrelated"),
    ("Revenue was $5 million in 2020.", "Revenue was $7 million in 2023.", "", "unrelated"),
    ("The plan costs ₹500 monthly.", "The plan costs ₹6,000 per year.", "", "unrelated"),
    ("The chatbot agency costs ₹40,000.", LAUNCH, "", "unrelated"),
    ("The moon is made of cheese.", LAUNCH, "", "unrelated"),
]


@pytest.mark.parametrize(("claim", "passage", "context", "expected"), CASES)
def test_judgement(claim, passage, context, expected):
    assert judge(profile(claim), profile(passage), profile(context)).relation == expected


@pytest.mark.parametrize(
    ("text", "low", "high", "kind"),
    [
        ("₹1,50,000", 150_000, 150_000, "inr"),
        ("1-2 lakh rupees", 100_000, 200_000, "inr"),
        ("between $5 and $7", 5, 7, "usd"),
        ("$5m", 5e6, 5e6, "usd"),
        ("5 kW", 5, 5, "kw"),
        ("at least 30 days", 30, float("inf"), "day"),
        ("up to 12.5%", float("-inf"), 12.5, "%"),
        ("in 2024", 2024, 2024, "year"),
        ("2000 users", 2000, 2000, "user"),
    ],
)
def test_quantities(text, low, high, kind):
    assert quantities(text) == [Quantity(low, high, kind)]


def test_denied_amounts_and_versions_are_not_amounts():
    assert [q.low for q in quantities("costs ₹40,000, not ₹90,000")] == [40_000]
    assert quantities("release v2.5") == []


def test_extraction_separates_what_cannot_be_checked():
    claims, skipped = extract_claims(
        "- The service costs ₹40,000. Is it cheap? You should buy it. Yes. "
        "The service costs ₹40,000."
    )
    assert claims == ["The service costs ₹40,000."]
    assert skipped == ["Is it cheap?", "You should buy it.", "Yes."]


def test_negated_risk_is_not_a_risk():
    assert not matches("risks", "There is no risk of delay.")
    assert matches("risks", "There is a risk of delay.")
    assert matches("risks", "The team does not see the main risk.")
