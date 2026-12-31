"""Angles a question can be researched from, with the vocabulary that signals each one."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .claims import negated_terms
from .text import stem, terms


@dataclass(frozen=True, slots=True)
class Facet:
    title: str
    terms: frozenset[str]


def _facet(title: str, vocabulary: str) -> Facet:
    return Facet(title, frozenset(stem(word) for word in vocabulary.split()))


FACETS = {
    "costs": _facet(
        "Costs and budget",
        "cost price pricing budget expense fee spend investment capital salary rent subscription",
    ),
    "risks": _facet(
        "Risks and limitations",
        "risk threat limitation drawback problem challenge failure vulnerability liability "
        "penalty delay uncertain disadvantage danger loss",
    ),
    "benefits": _facet(
        "Benefits and opportunities",
        "benefit advantage opportunity profit revenue growth saving strength improvement margin",
    ),
    "requirements": _facet(
        "Requirements and dependencies",
        "requirement require prerequisite dependency skill resource license hardware staff",
    ),
    "demand": _facet("Demand and customers", "demand customer market client buyer audience"),
    "competition": _facet("Competition", "competitor competition rival incumbent alternative"),
}

ASSUMPTION_TERMS = frozenset(
    stem(w) for w in """assume assumption assuming expect estimate projected presumably""".split()
)

_MONEY = re.compile(
    r"(?:[$€£₹]|\b(?:rs\.?|inr|usd|eur|gbp)\s?)\s?\d|\b\d[\d,.]*\s?(?:rupees|dollars|euros|lakh|crore)\b",
    re.IGNORECASE,
)


def matches(facet: str, text: str) -> bool:
    """Vocabulary match. A word that is negated right before it, as in 'no risk', is ignored."""
    vocabulary = ASSUMPTION_TERMS if facet == "assumptions" else FACETS[facet].terms
    found = vocabulary & set(terms(text))
    if found and facet in ("risks", "benefits"):
        found -= negated_terms(text)
    return bool(found) or (facet == "costs" and _MONEY.search(text) is not None)
