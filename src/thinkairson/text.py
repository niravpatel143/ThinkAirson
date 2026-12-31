"""Small, dependency-free text utilities. Offsets always refer to the original string."""

from __future__ import annotations

import re
from collections.abc import Iterator
from functools import lru_cache
from typing import NamedTuple

# Letters and digits, plus combining marks so Indic words are not split at vowel signs.
_TOKEN = re.compile(r"(?:[^\W_]|[\u0300-\u036f\u0900-\u0963\u0966-\u0dff])+")
_BOUNDARY = re.compile(
    r"[.!?\u0964]+[\"'\u201d\u2019)\]]*(?:\[[\w ]{1,16}\])*(?=\s)"  # sentence end, footnotes
    r"|\n(?=\s*(?:[-*+]|\d+[.)])\s)"  # next list item
    r"|\n(?=\s*\|)"  # next table row
    r"|\n\s*\n"  # paragraph
)
_ABBREVIATION = re.compile(
    r"^\s*\d+\.$"  # '1.' starting a list item, but not a sentence ending in a number
    r"|(?:^|[\s(])(?:rs|dr|mr|mrs|ms|prof|vs|etc|approx|no|fig|inc|ltd|e\.g|i\.e|[A-Z])\.$",
    re.IGNORECASE,
)

STOPWORDS = frozenset(
    """a about after all also am an and any are as at be because been before being best better
    both but by can could did do does doing down each few for from further get give had
    has have having he help her here him his how i if in into is it its just let like
    make many me more most much my need no nor not of off on once only or other our out
    over own please same she should so some such than that the their them then there
    these they this those through to too under until up us use using very want was we
    were what when where whether which while who whom why will with would you your""".split()
    # The same kind of words in Hindi and Gujarati, also as typed in English letters.
    + """है हैं था थी थे हो का की के को में से पर और या ये यह वह मेरा मेरी मेरे क्या कब कहाँ कहां कौन
    कैसे कितना कितनी कितने છે હતું હતી હતા નો ની નું ના ને માં થી પર અને કે આ તે મારો મારી મારું
    મારા શું ક્યારે ક્યાં કોણ કેવી કેટલો કેટલી કેટલું કેટલા
    hai hain ka ki ke ko mein mera meri mere kya kab kahan kaun kaise kitna kitni kitne
    chhe che maro mari maru mara shu kyare kyan kon ketlo ketli ketlu ketla""".split()
)


class Span(NamedTuple):
    start: int
    end: int


@lru_cache(maxsize=50_000)
def stem(word: str) -> str:
    """Light English suffix stripping, enough to match 'costs' with 'cost'."""
    if not (word.isascii() and word.isalpha()) or len(word) <= 3:
        return word
    for suffix, replacement in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + replacement
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lsz":
                word = word[:-1]  # planning -> plann -> plan
            break
    else:
        if word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def words(text: str) -> list[str]:
    return [m.group().lower() for m in _TOKEN.finditer(text)]


def terms(text: str) -> list[str]:
    """Stemmed content words, in order, with duplicates."""
    return [stem(w) for w in words(text) if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]


def normalize(text: str) -> str:
    return " ".join(text.split())


def _trim(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return Span(start, end)


def sentences(text: str, start: int = 0, end: int | None = None) -> Iterator[Span]:
    """Yield sentence spans within text[start:end]. Heuristic; tuned for prose and lists."""
    end = len(text) if end is None else end
    cursor = start
    for match in _BOUNDARY.finditer(text, start, end):
        if match.group().startswith(".") and _ABBREVIATION.search(
            text[max(cursor, match.end() - 12) : match.end()]
        ):
            continue
        span = _trim(text, cursor, match.end())
        if span.end > span.start:
            yield span
        cursor = match.end()
    span = _trim(text, cursor, end)
    if span.end > span.start:
        yield span
