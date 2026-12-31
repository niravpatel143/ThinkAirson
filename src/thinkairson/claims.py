"""Rule-based comparison of a claim with a passage.

This compares wording, amounts, dates and negation. It does not understand meaning, so it is
deliberately reluctant: anything unclear is at most a partial match.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from typing import NamedTuple

from .text import STOPWORDS, normalize, sentences, stem, terms, words

# -- quantities ----------------------------------------------------------------------------

_CURRENCY = {
    "$": "usd", "usd": "usd", "dollar": "usd", "dollars": "usd",
    "€": "eur", "eur": "eur", "euro": "eur", "euros": "eur",
    "£": "gbp", "gbp": "gbp", "pound": "gbp", "pounds": "gbp",
    "₹": "inr", "rs": "inr", "inr": "inr", "rupee": "inr", "rupees": "inr",
}  # fmt: skip
_SCALE = {
    "k": 1e3, "thousand": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5,
    "m": 1e6, "mn": 1e6, "million": 1e6, "crore": 1e7, "crores": 1e7,
    "bn": 1e9, "billion": 1e9, "trillion": 1e12,
}  # fmt: skip
_NUMBER = re.compile(
    r"(?<![\w.,])(?:(?P<cur>[$€£₹]|(?:rs\.?|inr|usd|eur|gbp)(?=[\s\d]))\s?)?"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s?(?P<scale>thousand|lakhs?|lacs?|crores?|million|billion|trillion|mn|bn)\b"
    r"|(?P<short>[km])\b)?"
    r"(?:\s?(?P<pct>%|percent\b|per\s?cent\b)"
    r"|\s?(?P<cur2>rupees?|dollars?|euros?|pounds?|inr|usd|eur|gbp)\b)?",
    re.IGNORECASE,
)
_UNIT = re.compile(r"[\s-]?([^\W\d_]+)")
_JOIN = re.compile(r"\s*(?:-|\u2013|\u2014|to|and)\s*", re.I)
_BELOW = re.compile(
    r"\b(?:under|below|less than|fewer than|up to|at most|maximum(?: of)?|no more than"
    r"|not more than|within)\s*$",
    re.I,
)
_ABOVE = re.compile(
    r"\b(?:over|above|more than|at least|exceed(?:s|ed|ing)?|minimum(?: of)?|no less than"
    r"|starting (?:at|from)|starts at)\s*$",
    re.I,
)
_ABOUT = re.compile(
    r"(?:\b(?:about|around|approximately|approx\.?|roughly|nearly|almost)|~)\s*$", re.I
)
_DENIED = re.compile(r"\b(?:not|no longer|instead of|rather than)\s*$", re.I)
_YEAR_CUE = re.compile(
    r"\b(?:in|since|by|from|during|until|of|year|before|after|jan\w*|feb\w*|mar\w*|apr\w*|may"
    r"|june?|july?|aug\w*|sep\w*|oct\w*|nov\w*|dec\w*)\s*(?:\d{1,2},?\s*)?$",
    re.I,
)


class Quantity(NamedTuple):
    low: float
    high: float
    kind: str  # currency code, "%", "year", a unit word, or "" when unknown

    @property
    def midpoint(self) -> float | None:
        return None if math.isinf(self.low) or math.isinf(self.high) else (self.low + self.high) / 2

    def relation(self, other: Quantity) -> str | None:
        """How `other` (evidence) fits this one: match, overlap, disjoint; None: incomparable."""
        if self.kind != other.kind:
            exact = self.low == self.high == other.low == other.high
            return "match" if exact and not (self.kind and other.kind) else None
        if not self.kind and (self.low, self.high) != (other.low, other.high):
            return None  # bare numbers may count anything
        if self.low <= other.low and other.high <= self.high:
            return "match"
        if self.low <= other.high and other.low <= self.high:
            return "overlap"
        near = abs(self.low - other.low) <= 0.02 * max(abs(self.low), abs(other.low))
        return "overlap" if near and self.kind != "year" else "disjoint"


class _Raw(NamedTuple):
    start: int
    end: int
    value: float
    scaled: bool
    kind: str


def quantities(text: str) -> list[Quantity]:
    """Amounts with their unit, ranges and qualifiers. Amounts explicitly denied are left out."""
    raw = [_raw(text, m) for m in _NUMBER.finditer(text)]
    found: list[Quantity] = []
    index = 0
    while index < len(raw):
        first = raw[index]
        index += 1
        before = text[max(0, first.start - 24) : first.start]
        low = high = first.value
        kind = first.kind
        if index < len(raw):
            second = raw[index]
            joined = _JOIN.fullmatch(text[first.end : second.start])
            is_range = joined and (
                "and" not in joined.group().lower() or re.search(r"\bbetween\s*$", before, re.I)
            )
            compatible = not first.kind or not second.kind or first.kind == second.kind
            if is_range and compatible:
                if second.scaled and not first.scaled and first.value < second.value:
                    factor = second.value / _bare(text, second)
                    low = low * factor if low * factor <= second.value else low
                if low <= second.value:
                    found.append(Quantity(low, second.value, second.kind or first.kind))
                    index += 1
                    continue
                low = first.value
        after = text[first.end : first.end + 9].lower()
        if _DENIED.search(before):
            continue
        if _BELOW.search(before):
            low = -math.inf
        elif _ABOVE.search(before) or after.startswith(("+", " or more")):
            high = math.inf
        elif _ABOUT.search(before) and kind != "year":
            low, high = low * 0.9, high * 1.1
        found.append(Quantity(low, high, kind))
    return found


def _bare(text: str, item: _Raw) -> float:
    match = _NUMBER.match(text, item.start)
    return float(match["num"].replace(",", "")) if match else item.value


def _raw(text: str, m: re.Match[str]) -> _Raw:
    value = float(m["num"].replace(",", ""))
    scale = (m["scale"] or m["short"] or "").lower()
    currency = (m["cur"] or m["cur2"] or "").lower().rstrip(".")
    value *= _SCALE.get(scale, 1)
    if currency:
        kind = _CURRENCY[currency]
    elif m["pct"]:
        kind = "%"
    else:
        unit = _UNIT.match(text, m.end())
        word = unit.group(1).lower() if unit else ""
        content = bool(word) and word not in STOPWORDS
        looks_like_year = not scale and re.fullmatch(r"(?:19|20)\d\d", m["num"])
        if looks_like_year and (not content or _YEAR_CUE.search(text[: m.start()][-20:])):
            kind = "year"
        else:
            kind = stem(word) if content else ""
    return _Raw(m.start(), m.end(), value, bool(scale), kind)


# -- profiles ------------------------------------------------------------------------------

_NOT_CONTENT = frozenset(
    [stem(w) for w in (*_CURRENCY, *_SCALE, "percent", "cent", "approximately", "roughly")]
)
_SYNONYMS = {
    stem(word): stem(group.split()[0])
    for group in (
        "cost price priced fee charge expense",
        "launch start begin",
        "company firm business",
        "customer client",
        "buy purchase",
        "need require",
        "large big",
        "monthly month",
        "increase rise rose risen grow grew growth",
        "decrease fall fell fallen decline drop shrink",
        "yearly year annual annually",
    )
    for word in group.split()
}
_OPPOSITES: dict[str, frozenset[str]] = {}
for _pair in (
    "increase/decrease", "higher high/lower low", "cheap cheaper/expensive costly",
    "highest tallest largest biggest longest/lowest smallest shortest",
    "first/last", "best/worst", "public/proprietary private", "safe/unsafe dangerous",
    "legal/illegal", "allow permit/ban prohibit forbid", "profitable/unprofitable",
    "succeed success/fail failure", "include/exclude", "true/false", "fast faster/slow slower",
    "possible/impossible", "effective/ineffective", "open/closed", "gain/loss lose lost",
    "accept/reject", "strong/weak", "mandatory compulsory/optional voluntary",
):  # fmt: skip
    _left, _right = (
        frozenset(_SYNONYMS.get(stem(w), stem(w)) for w in side.split())
        for side in _pair.split("/")
    )
    _OPPOSITES |= dict.fromkeys(_left, _right) | dict.fromkeys(_right, _left)

_NEGATION = re.compile(
    r"\b(?:not(?! only\b)|no(?! (?:more|less|fewer|later) than\b)|never|without|cannot|neither|nor"
    r"|lacks?|fail(?:s|ed)? to)\b|n['\u2019]t\b",
    re.I,
)
_CONTRAST = re.compile(
    r"\b(?:unlike|instead of|rather than|except|formerly|no longer|whereas|in contrast"
    r"|compared (?:to|with)|versus|vs|than(?!\s*[$€£₹~\d]))\b",
    re.I,
)
_LINKING = {
    "be": re.compile(
        r"\b(?:is|are|was|were|be|been|being)\b"
        r"|\b(?:it|that|he|she|there|what|they|we)['\u2019](?:s|re)\b",
        re.I,
    ),
    "have": re.compile(r"\b(?:has|have|had|having|with)\b", re.I),
}
_FOOTNOTE = re.compile(r"\[(?:\d{1,4}|[a-z]|citation needed)\]")
_VERSIONED = re.compile(r"\b([A-Z]\w{2,})\s+(\d+(?:\.\d+)*)(?![\w%]|,\d|\s?%|\.\d)")
_CLAUSE = re.compile(r"[,;:.!?]|\b(?:but|and|because|although|while)\b", re.I)
_HEDGE = re.compile(
    r"\b(?:may|might|could|possibly|perhaps|if|unless|expect(?:s|ed)?|estimate[sd]?|projected"
    r"|allegedly|reportedly|myth|false(?:ly)?|incorrect(?:ly)?|untrue|rumou?r(?:s|ed)?|claims?"
    r"|claimed)\b"
)
_BASIS = re.compile(
    r"\b(monthly|yearly|annual(?:ly)?|daily|weekly|hourly)\b"
    r"|(?:\bper\s+|\ba\s+|\bevery\s+|/\s?)(month|year|annum|day|week|hour|user|unit|kw|kwh|page"
    r"|person|employee|customer|sq|kg|km|seat)\b",
    re.I,
)
_BASIS_NAMES = {
    "monthly": "month", "yearly": "year", "annual": "year", "annually": "year", "annum": "year",
    "daily": "day", "weekly": "week", "hourly": "hour",
}  # fmt: skip
_CAPITAL = re.compile(r"(?<![\w'\u2019])[A-Z][\w]+")
_LABEL = re.compile(r"\b([A-Za-z]{3,})[\s_]+([A-Z])\b(?!['\u2019.]\w)")
_NUMBERED = re.compile(
    r"\b(option|plan|phase|version|proposal|type|model|level|tier|stage|step|class|group|section"
    r"|chapter|unit|site|team|product)[\s_]+(\d{1,3}|[a-z])\b(?!\s+[a-z]+ing\b)",
    re.I,
)
_ONE_OFF = frozenset(
    stem(w)
    for w in """founded launched established born died opened released created incorporated signed
    invented built started""".split()
)
_CURRENT = re.compile(r"\b(?:current(?:ly)?|latest|today|now|nowadays|recent(?:ly)?)\b", re.I)


@dataclass(frozen=True, slots=True)
class Profile:
    """What the comparison looks at in one sentence."""

    terms: frozenset[str] = frozenset()
    amounts: tuple[Quantity, ...] = ()
    years: tuple[Quantity, ...] = ()
    negated: frozenset[str] = frozenset()
    names: tuple[str, ...] = ()
    sure_names: frozenset[str] = frozenset()  # capitalised, and not just the first word
    labels: frozenset[tuple[str, str]] = frozenset()
    basis: frozenset[str] = frozenset()
    hedged: bool = False
    order: tuple[str, ...] = field(default=(), repr=False)
    question: bool = False
    linking: frozenset[str] = frozenset()  # 'be' and/or 'have'
    turn: int | None = None  # content words before the first negation or contrast
    one_off: bool = False
    time_sensitive: bool = False


def _content(text: str) -> list[str]:
    return [
        _SYNONYMS.get(t, t)
        for t in terms(text)
        if not t[0].isdigit() and t not in _NOT_CONTENT and len(t) > 1
    ]


def basis(text: str) -> frozenset[str]:
    """What an amount is per: month, year, user and so on."""
    found = (next(g for g in m.groups() if g).lower() for m in _BASIS.finditer(text))
    return frozenset(_BASIS_NAMES.get(w, w) for w in found)


def negated_terms(text: str) -> frozenset[str]:
    """Stemmed words directly after 'no', 'not', 'without' and similar."""
    found: set[str] = set()
    for cue in _NEGATION.finditer(text):
        rest = text[cue.end() :]
        if stop := _CLAUSE.search(rest):
            rest = rest[: stop.start()]
        found.update(terms(rest)[:2])
    return frozenset(found)


def _negated(text: str) -> frozenset[str]:
    found: set[str] = set()
    for cue in _NEGATION.finditer(text):
        rest = text[cue.end() :]
        if stop := _CLAUSE.search(rest):
            rest = rest[: stop.start()]
        found.update(_content(rest)[:3])
    return frozenset(found)


def _versions(text: str) -> dict[tuple[str, str], tuple[int, int]]:
    """Numbers that belong to a name, as in 'Python 3.0', with their position."""
    found = {}
    for match in _VERSIONED.finditer(text):
        if match[1].lower() in STOPWORDS:
            continue
        alone = quantities(match[2] + text[match.end() : match.end() + 20])
        if alone and not alone[0].kind:  # not '5 days' or '5 million users'
            found[match[1].lower(), match[2]] = match.span(2)
    return found


@lru_cache(maxsize=20_000)
def profile(text: str) -> Profile:
    text = normalize(_FOOTNOTE.sub("", text))
    versions = _versions(text)
    turns = [m.start() for pattern in (_NEGATION, _CONTRAST) for m in pattern.finditer(text)]
    order = _content(text)
    plain = text
    for start, end in versions.values():  # "Python 3" is a name, not an amount
        plain = plain[:start] + "#" * (end - start) + plain[end:]
    values = quantities(plain)
    amounts = tuple(q for q in values if q.kind != "year")
    years = tuple(q for q in values if q.kind == "year")
    names = [t for m in _CAPITAL.finditer(text) for t in _content(m.group())]
    labels = {
        (head.lower(), label.lower())
        for head, label in [*_LABEL.findall(text), *_NUMBERED.findall(text)]
        if head.lower() not in STOPWORDS
    }
    return Profile(
        terms=frozenset(order),
        amounts=amounts,
        years=years,
        negated=_negated(text),
        names=tuple(dict.fromkeys(names)),
        sure_names=frozenset(t for m in _CAPITAL.finditer(text, 1) for t in _content(m.group())),
        labels=frozenset(labels) | versions.keys(),
        basis=basis(text),
        hedged=_HEDGE.search(text) is not None,
        order=tuple(order),
        linking=frozenset(
            name for name, pattern in _LINKING.items() if pattern.search(text) is not None
        ),
        question=text.rstrip("\"'\u201d\u2019)] ").endswith("?"),
        turn=len(_content(text[: min(turns)])) if turns else None,
        one_off=bool(_ONE_OFF & set(terms(text))),
        time_sensitive=not years
        and (
            _CURRENT.search(text) is not None
            or any(q.kind in (*_CURRENCY.values(), "%") for q in amounts)
        ),
    )


# -- judging -------------------------------------------------------------------------------


class Relation(StrEnum):
    SUPPORTS = "supports"
    PARTIAL = "partial"
    CONTRADICTS = "contradicts"
    UNRELATED = "unrelated"


class Judgement(NamedTuple):
    relation: Relation
    coverage: float
    reason: str
    confirms: bool = False  # it has every amount and year in the claim


_UNRELATED = Judgement(Relation.UNRELATED, 0.0, "")
_EMPTY = Profile()


def judge(
    claim: Profile, passage: Profile, context: Profile = _EMPTY, *, cited: bool = False
) -> Judgement:
    """Compare one claim with one sentence. `context` is the sentence's title and section.

    `cited` means the claim's author named this passage, so a small overlap still counts.
    """
    if not claim.terms or passage.question or _other_subject(claim, passage, context):
        return _UNRELATED
    around = passage.terms | context.terms
    opposed = {
        t for t in claim.terms - passage.terms if _OPPOSITES.get(t, frozenset()) & passage.terms
    }
    matched = (claim.terms & around) | opposed
    own = (claim.terms & passage.terms) | opposed
    coverage = len(matched) / len(claim.terms)
    if coverage < 0.5 or len(own) < 0.4 * len(claim.terms):
        return Judgement(Relation.UNRELATED, coverage, "")

    fits = [_best_relation(q, passage.amounts) for q in claim.amounts]
    if len(matched) < 2 and not cited and "match" not in fits:
        return Judgement(Relation.UNRELATED, coverage, "")
    # A word and its opposite agree again when exactly one of them is negated.
    against = {
        t for t in claim.terms & passage.terms if (t in claim.negated) != (t in passage.negated)
    } | {t for t in opposed if (t in claim.negated) == bool(_OPPOSITES[t] & passage.negated)}
    # Several reversals may cancel out, which rules cannot tell.
    reversed_meaning = len(against) == 1 or (bool(against) and not opposed)
    confirms = bool(claim.amounts or claim.years) and all(
        [*(f == "match" for f in fits), *(y in passage.years for y in claim.years)]
    )
    length, last = _window(passage.order, own - opposed | _opposites(opposed) & passage.terms)
    # Very short statements must match almost word for word.
    scattered = length > (len(own) if len(own) < 3 else len(own) + len(own) // 2)
    other_year = bool(claim.years and passage.years) and all(
        _best_relation(year, passage.years) == "disjoint" for year in claim.years
    )
    wrong_year = other_year and claim.one_off and passage.one_off and not claim.amounts
    clash = "disjoint" in fits or reversed_meaning or wrong_year

    missing = [name for name in claim.names if name not in around]
    if not cited and claim.sure_names & set(missing):
        return Judgement(Relation.UNRELATED, coverage, "")
    # A name found only in the title may not be what this sentence is about.
    distant = [n for n in claim.names if n in around and n not in own]
    labelled = bool(claim.labels & (passage.labels | context.labels))
    unlabelled = bool(claim.labels - passage.labels - context.labels)
    same_scope = (
        not missing
        and not unlabelled
        and not passage.labels - claim.labels
        and (not distant or labelled)
        and not scattered
        and (not reversed_meaning or len(passage.order) <= 3 * len(claim.terms) + 4)
        and not _reordered(claim, passage)
        and len(passage.years) < 2
        and claim.basis == passage.basis
        and (wrong_year or not other_year)
        and (len(matched) >= 2 or cited)
    )
    if clash:
        needed = 0.75 if reversed_meaning else 0.6
        if not same_scope or coverage < needed:
            return Judgement(Relation.UNRELATED, coverage, "")
        reason = (
            "the passage gives a different amount"
            if "disjoint" in fits
            else "the passage gives a different year"
            if wrong_year
            else "the passage says the opposite"
        )
        return Judgement(Relation.CONTRADICTS, coverage, reason)

    # Any two of these mean the sentence is probably about something else.
    loose = []
    if len(own) < len(claim.terms):  # one missing word can change everything
        loose.append("only part of the wording matches")
    if missing or unlabelled:
        loose.append("a name in the statement is missing from the passage")
    if distant:
        loose.append("a name in the statement appears only in the title or heading")
    if scattered:
        loose.append("the matching words are far apart in the passage")
    if _reordered(claim, passage):
        loose.append("the words appear in a different order")
    too_loose = len(loose) > 1 or len(own) < 0.75 * len(claim.terms)
    if too_loose and not cited and not (confirms and coverage >= 0.8):
        return Judgement(Relation.UNRELATED, coverage, "")

    doubts = list(loose)
    if claim.turn is None and passage.turn is not None and passage.turn <= last:
        doubts.append("the passage contains a negation or contrast")
    if claim.linking - passage.linking:
        doubts.append("the passage does not state it as a fact about the subject")
    if None in fits:
        doubts.append("an amount in the statement is missing from the passage")
    if "overlap" in fits:
        doubts.append("the amounts are close but not the same")
    if other_year or (claim.years and not passage.years):
        doubts.append("the year is not confirmed")
    if claim.basis - passage.basis or (claim.amounts and claim.basis != passage.basis):
        doubts.append("the amounts may cover different periods or units")
    if passage.hedged and not claim.hedged:
        doubts.append("the passage is less certain than the statement")
    if against:
        doubts.append("the wording is negated differently")
    if doubts:
        return Judgement(Relation.PARTIAL, coverage, "; ".join(doubts), confirms)
    return Judgement(
        Relation.SUPPORTS, coverage, "the passage says the same in similar words", confirms
    )


def _window(order: tuple[str, ...], wanted: set[str] | frozenset[str]) -> tuple[int, int]:
    """Length and last index of the shortest stretch of words containing every wanted one."""
    seen: dict[str, int] = {}
    best = (len(order) + 1, len(order))
    for index, term in enumerate(order):
        if term in wanted:
            seen[term] = index
            if len(seen) == len(wanted):
                best = min(best, (index - min(seen.values()) + 1, index))
    return best


def _opposites(words: set[str]) -> set[str]:
    return {o for w in words for o in _OPPOSITES[w]}


def _best_relation(wanted: Quantity, found: tuple[Quantity, ...]) -> str | None:
    relations = {wanted.relation(q) for q in found}
    return next((r for r in ("match", "overlap", "disjoint") if r in relations), None)


def _other_subject(claim: Profile, passage: Profile, context: Profile) -> bool:
    """'Proposal A' and 'Proposal B' share a word but are different things."""
    for head in {head for head, _ in claim.labels}:
        wanted = {label for h, label in claim.labels if h == head}
        near = {label for h, label in passage.labels if h == head}
        near = near or {label for h, label in context.labels if h == head}
        if near and not wanted & near:
            return True
    return False


def _reordered(claim: Profile, passage: Profile) -> bool:
    """Short statements, and names, depend on order: 'A bought B' is not 'B bought A'."""
    short = len(claim.terms) <= 3
    wanted = dict.fromkeys(claim.order if short else claim.names)
    shared = [w for w in wanted if w in passage.order]
    return len(shared) > 1 and shared != sorted(shared, key=passage.order.index)


# -- extraction ----------------------------------------------------------------------------

_ADVICE = re.compile(
    r"\b(?:should|ought to|recommend\w*|i think|we believe|in my opinion|consider)\b", re.I
)


def extract_claims(text: str) -> tuple[list[str], list[str]]:
    """Split text into (checkable statements, sentences that cannot be checked)."""
    checkable: list[str] = []
    skipped: list[str] = []
    for span in sentences(text):
        sentence = normalize(text[span.start : span.end]).lstrip("#-*+> ").strip()
        if not words(sentence):
            continue
        vague = len(terms(sentence)) < 2
        bad = sentence.endswith("?") or vague or _ADVICE.search(sentence)
        (skipped if bad else checkable).append(sentence)
    return list(dict.fromkeys(checkable)), list(dict.fromkeys(skipped))
