"""What kind of source something is, judged only from its address, wording and date.

There is no trust score: these signals say who is probably speaking, not whether they are right.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from urllib.parse import urlsplit

from .models import Document, SourceCategory, SourceQuality, utcnow

_INSTITUTIONAL = re.compile(
    r"(?:^|\.)(?:gov|edu|mil|int)$|(?:^|\.)(?:gov|gob|gouv|nic|ac|edu|res|mil)\.[a-z]{2}$"
    r"|(?:^|\.)europa\.eu$"
)
_SELF_PUBLISHED = frozenset(
    """reddit.com quora.com medium.com substack.com blogspot.com wordpress.com tumblr.com
    facebook.com x.com twitter.com instagram.com linkedin.com youtube.com tiktok.com pinterest.com
    stackexchange.com stackoverflow.com github.io wixsite.com weebly.com""".split()
)
_SELLING = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        r"\bget (?:a |your )?(?:free |instant )?(?:quote|estimate)\b",
        r"\b(?:contact|call|whatsapp) us\b",
        r"\b(?:buy|shop|order|enquire|book) now\b",
        r"\bour (?:products|services|customers|clients|experts|solutions|offerings)\b",
        r"\b(?:free|book a|schedule a) (?:consultation|demo|site visit)\b",
        r"\brequest a (?:demo|quote|call)\b",
        r"\badd to cart\b",
        r"\bwhy choose us\b|\bwe offer\b|\bwe provide\b",
    )
)
_SELLING_NEEDED = 3


def _modified(document: Document) -> datetime | None:
    try:
        return datetime.fromisoformat(str(document.metadata.get("modified_at")))
    except ValueError:
        return None


def assess_source(
    document: Document, *, stale_after_days: int, now: datetime | None = None
) -> SourceQuality:
    host = (urlsplit(document.uri).hostname or "") if document.uri.startswith("http") else ""
    reasons = []
    if not host:
        category = SourceCategory.SUPPLIED
        reasons.append("You supplied this document; its origin was not judged.")
    elif _INSTITUTIONAL.search(host):
        category = SourceCategory.INSTITUTIONAL
        reasons.append(f"{host} is a government, academic or intergovernmental address.")
    elif any(host == site or host.endswith(f".{site}") for site in _SELF_PUBLISHED):
        category = SourceCategory.SELF_PUBLISHED
        reasons.append(f"Anyone can publish on {host}.")
    elif sum(bool(p.search(document.text)) for p in _SELLING) >= _SELLING_NEEDED:
        category = SourceCategory.PROMOTIONAL
        reasons.append("The page uses sales language, so its publisher may gain from its claims.")
    else:
        category = SourceCategory.GENERAL
        reasons.append("An ordinary website; nothing shows who stands behind it.")

    age = None
    dates = [d for d in (document.published_at, _modified(document)) if d is not None]
    if dates:
        latest = max(d if d.tzinfo else d.replace(tzinfo=UTC) for d in dates)
        age = max(0, ((now or utcnow()) - latest).days)
        reasons.append(f"Last dated {latest:%Y-%m-%d}.")
    elif host:
        reasons.append("No date was found.")
    return SourceQuality(
        category=category,
        age_days=age,
        stale=age is not None and age > stale_after_days,
        reasons=reasons,
    )


# Only used to order passages of similar relevance; never shown as a rating.
ORDER_WEIGHT = {
    SourceCategory.INSTITUTIONAL: 1.2,
    SourceCategory.SUPPLIED: 1.0,
    SourceCategory.GENERAL: 1.0,
    SourceCategory.SELF_PUBLISHED: 0.7,
    SourceCategory.PROMOTIONAL: 0.7,
}
WEAK = frozenset({SourceCategory.SELF_PUBLISHED, SourceCategory.PROMOTIONAL})
