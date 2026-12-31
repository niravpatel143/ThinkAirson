"""Deterministic question understanding.

Extracts only what the question says. Every constraint keeps the words it came from, and
anything inferred is listed under `assumptions`.
"""

from __future__ import annotations

import re

from .facets import FACETS
from .models import Constraint, QuestionType, QuestionUnderstanding
from .text import STOPWORDS, normalize, stem, terms, words

_FACET_TERMS = frozenset().union(*(facet.terms for facet in FACETS.values()))

_TYPES: tuple[tuple[QuestionType, re.Pattern[str]], ...] = (
    (
        QuestionType.COMPARISON,
        re.compile(r"\b(compar\w+|versus|vs\.?|differences? between)(?!\w)", re.I),
    ),
    (QuestionType.SUMMARY, re.compile(r"\b(summar\w+|overview|key points|tl;?dr)\b", re.I)),
    (
        QuestionType.DECISION,
        re.compile(
            r"\b(should (?:i|we)|which\b.{0,300}\b(?:best|better|choose|start|use|pick)"
            r"|recommend\w*|worth it|best \w+)\b",
            re.I,
        ),
    ),
    (QuestionType.HOW_TO, re.compile(r"\b(how (?:do|can|to|should)|steps to)\b", re.I)),
    (QuestionType.EXPLANATION, re.compile(r"\b(why|explain|what (?:is|are|causes?))\b", re.I)),
)

# Repeats are bounded, so that a hostile question cannot make matching slow.
_AMOUNT = r"\d[\d,]{0,30}(?:\.\d{1,10})?\s?(?:k|m|lakhs?|crores?|million|billion|thousand)?\b"
_BUDGET = re.compile(
    rf"(?:[$€£₹]\s?|\b(?:rs\.?|inr|usd|eur|gbp)\s?){_AMOUNT}"
    rf"|\b{_AMOUNT}\s?(?:rupees|dollars|euros|pounds|inr|usd|eur|gbp)\b",
    re.I,
)
_TIME = re.compile(
    r"\b(?:(?:with)?in|over|for|next|last|past|by|since|before|after|during)\s+(?:the\s+)?"
    r"(?:(?:next|last|past)\s+)?"
    r"((?:\d+|one|two|three|four|five|six|twelve)\s+(?:day|week|month|quarter|year)s?"
    r"|(?:19|20)\d{2}(?:\s?[-–]\s?(?:19|20)\d{2})?|(?:day|week|month|quarter|year))\b",
    re.I,
)
_PLACE = re.compile(
    r"\b(?:in|near|across|within|based in|for)\s+((?:[A-Z][\w.]+)(?:\s[A-Z][\w.]+)*)"
)
_COUNTRY = re.compile(
    r"\b(?:in|near|across|within|for)\s+(india|usa|us|uk|uae|canada|australia|germany|france|"
    r"singapore|japan|china|brazil|indonesia|nigeria|kenya|pakistan|bangladesh|nepal|"
    r"sri lanka|south africa|united states|united kingdom)\b",
    re.I,
)
_NOT_PLACES = frozenset(
    """january february march april may june july august september october november december
    monday tuesday wednesday thursday friday saturday sunday python java javascript
    typescript php rust go ruby kotlin swift laravel django react node ai api sql
    english hindi gujarati markdown json html pdf excel word""".split()
)
_FORMAT = re.compile(
    r"\b(?:as|in) (?:an? )?(table|bullet points|bullets|json|markdown|list|report)\b", re.I
)
_EXCLUDE = re.compile(r"\b(?:without|excluding|except|avoid(?:ing)?)\s+([^,.;?!]{2,60})", re.I)
_BETWEEN = re.compile(
    r"\bbetween\s+(.{1,200}?)\s+and\s+(.{1,200}?)(?:[?.!,;]|\s+(?:for|in|with)\b|$)", re.I
)
_VERSUS = re.compile(r"\s(?:vs\.?|versus)\s", re.I)
_CLAUSE_END = re.compile(r"[?.!,;:]|\s(?:for|in|with)\b", re.I)
_COMPARE = re.compile(
    r"\bcompare\s+(.{1,200}?)\s+(?:and|with|to|against)\s+(.{1,200}?)(?:[?.!;]|\s+(?:for|in|on|by)\b|$)",
    re.I,
)

# Words that describe the request rather than its topic.
_REQUEST_WORDS = frozenset(
    stem(w)
    for w in """compare comparison versus vs summarize summarise summary overview explain analyze
    analyse analysis research report recommend document documents file files these
    question answer difference between tell show find list key points steps""".split()
)


def understand(question: str) -> QuestionUnderstanding:
    question = normalize(question)
    question_type = next(
        (kind for kind, pattern in _TYPES if pattern.search(question)), QuestionType.GENERAL
    )
    keywords = list(
        dict.fromkeys(
            w
            for w in words(question)
            if w not in STOPWORDS and stem(w) not in _REQUEST_WORDS and (len(w) > 1 or w.isdigit())
        )
    )
    subjects = _subjects(question)
    constraints = _constraints(question)
    found = {c.kind for c in constraints}

    assumptions = []
    if question_type is QuestionType.GENERAL:
        assumptions.append("No specific request type was recognised; treated as an open question.")
    if "location" in found:
        assumptions.append("The location was detected from wording and may be misread.")

    missing = []
    if question_type is QuestionType.DECISION:
        missing = [
            text
            for kind, text in (
                ("budget", "No budget was stated."),
                ("time_period", "No time period was stated."),
                ("location", "No location was stated."),
            )
            if kind not in found
        ]
    elif question_type is QuestionType.COMPARISON and not subjects:
        missing = ["The options to compare were not named in the question."]

    return QuestionUnderstanding(
        question=question,
        question_type=question_type,
        keywords=keywords,
        subjects=subjects,
        constraints=constraints,
        assumptions=assumptions,
        missing_information=missing,
    )


def _subjects(question: str) -> list[str]:
    for find in (_BETWEEN.search, _versus, _COMPARE.search):
        if match := find(question):
            groups = match if isinstance(match, tuple) else match.groups()
            subjects = [normalize(group) for group in groups]
            # 'Compare the cost and risk of X' names angles, not options.
            return [] if set(terms(subjects[0])) <= _FACET_TERMS else subjects
    return []


def _versus(question: str) -> tuple[str, str] | None:
    """What stands on both sides of 'vs', within its clause."""
    match = _VERSUS.search(question)
    if match is None:
        return None
    left = re.split(r"[,;:?.!]", question[: match.start()])[-1].strip()
    left = re.sub(r"^(?:compare|is|are)\s+", "", left, flags=re.I)
    right = _CLAUSE_END.split(question[match.end() :], maxsplit=1)[0].strip()
    return (left, right) if left and right else None


def _constraints(question: str) -> list[Constraint]:
    found = [
        Constraint(kind="budget", value=normalize(m.group()), matched_text=m.group())
        for m in _BUDGET.finditer(question)
    ]
    for kind, pattern in (
        ("time_period", _TIME),
        ("output_format", _FORMAT),
        ("exclusion", _EXCLUDE),
    ):
        found += [
            Constraint(kind=kind, value=normalize(m.group(1)), matched_text=m.group())
            for m in pattern.finditer(question)
        ]
    for match in _PLACE.finditer(question):
        if match.group(1).split()[0].rstrip(".").lower() not in _NOT_PLACES:
            place = match.group(1).rstrip(".")
            found.append(Constraint(kind="location", value=place, matched_text=match.group()))
            return found
    if country := _COUNTRY.search(question):
        found.append(
            Constraint(kind="location", value=country.group(1), matched_text=country.group())
        )
    return found
