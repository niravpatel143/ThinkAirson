"""Turning a fetched response into a Document."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any

from ..exceptions import DocumentProcessingError, RetrievalError
from ..formats import Check, TextBuilder, extract_pdf
from ..models import Document
from ..text import normalize
from .http import Response

_VOID = frozenset("area base br col embed hr img input link meta param source track wbr".split())
_NEVER = frozenset(
    "script style noscript template svg math iframe object canvas select button textarea "
    "dialog".split()
)
_BOILERPLATE = frozenset("nav footer aside form".split())
_BLOCK = frozenset(
    "address article aside blockquote body dd details div dl dt fieldset figcaption figure footer "
    "form header hr li main nav ol p pre section table tbody tfoot thead tr ul summary".split()
)
_IMPLIED_END = frozenset("p li dt dd tr td th option".split())
_HEADINGS = {f"h{level}": level for level in range(1, 7)}
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)
_META_CHARSET = re.compile(rb"<meta[^>]{0,200}?charset\s*=\s*[\"']?\s*([\w-]{2,40})", re.I)
_CHANGED_NAMES = frozenset(("article:modified_time", "og:updated_time", "datemodified"))
_DATE_NAMES = frozenset(
    ("article:published_time", "datepublished", "date", "dc.date", "dc.date.issued", "pubdate")
)
_MIN_MAIN_CHARS = 200


class _Page(HTMLParser):
    """Collects readable blocks as (section, inside main content, text)."""

    def __init__(self, *, keep_boilerplate: bool) -> None:
        super().__init__(convert_charrefs=True)
        self._keep_boilerplate = keep_boilerplate
        self._stack: list[tuple[str, bool, bool]] = []  # tag, starts skipping, starts main
        self._open: Counter[str] = Counter()
        self._skipping = 0
        self._main = 0
        self._text: list[str] = []
        self._heading: int | None = None
        self._trail: list[tuple[int, str]] = []
        self._capture: str | None = None  # "title" or "ld+json"
        self._captured: list[str] = []
        self.title = ""
        self.dates: list[str] = []
        self.changes: list[str] = []
        self.structured: list[str] = []
        self.blocks: list[tuple[str | None, bool, str]] = []

    def _flush(self) -> None:
        text = normalize("".join(self._text))
        self._text.clear()
        if not text:
            return
        if self._heading is not None:
            self._trail = [item for item in self._trail if item[0] < (self._heading or 0)]
            self._trail.append((self._heading, text[:200]))
            return
        section = " > ".join(name for _, name in self._trail) or None
        self.blocks.append((section, self._main > 0, text))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key: value or "" for key, value in attrs}
        if tag == "meta":
            name = values.get("property") or values.get("name") or values.get("itemprop") or ""
            if name.lower() in _DATE_NAMES:
                self.dates.append(values.get("content", ""))
            elif name.lower() in _CHANGED_NAMES:
                self.changes.append(values.get("content", ""))
            return
        if tag == "title" and not self.title and not self._skipping:
            self._capture = "title"
        elif tag == "script" and values.get("type", "").lower() == "application/ld+json":
            self._capture = "ld+json"
        if tag in _BLOCK or tag in _HEADINGS:
            self._flush()
        elif tag in ("br", "td", "th"):
            self._text.append(" ")
        if tag in _HEADINGS and not self._skipping:
            self._heading = _HEADINGS[tag]
        if tag in _VOID:
            return
        if tag in _IMPLIED_END and self._stack and self._stack[-1][0] == tag:
            self._pop()
        skip = (
            tag in _NEVER
            or (tag in _BOILERPLATE and not self._keep_boilerplate)
            # Text a human reader cannot see is a common place to hide instructions for models.
            or "hidden" in values
            or values.get("aria-hidden", "").lower() == "true"
            or _HIDDEN_STYLE.search(values.get("style", "")) is not None
        )
        main = tag in ("main", "article") or values.get("role", "").lower() == "main"
        self._stack.append((tag, skip, main))
        self._open[tag] += 1
        self._skipping += skip
        self._main += main

    def _pop(self) -> str:
        tag, skip, main = self._stack.pop()
        self._open[tag] -= 1
        self._skipping -= skip
        self._main -= main
        return tag

    def handle_endtag(self, tag: str) -> None:
        if self._capture:
            value = "".join(self._captured)
            if self._capture == "title":
                self.title = normalize(value)[:300]
            else:
                self.structured.append(value)
            self._capture = None
            self._captured.clear()
        if tag in _BLOCK or tag in _HEADINGS:
            self._flush()
            self._heading = None
        if self._open[tag]:
            while self._pop() != tag:
                pass

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._captured.append(data)
        elif not self._skipping:
            self._text.append(data)

    def finish(self) -> None:
        self.close()
        self._flush()


def _decode(response: Response) -> str:
    header = re.search(r"charset\s*=\s*[\"']?([\w-]+)", response.headers.get("content-type", ""))
    meta = _META_CHARSET.search(response.body[:4_096])
    names = [header.group(1)] if header else []
    if meta:
        names.append(meta.group(1).decode("ascii"))
    for name in [*names, "utf-8", "cp1252"]:
        try:
            return response.body.decode(name)
        except (LookupError, UnicodeError):
            continue
    return response.body.decode("utf-8", "replace")


def _parse_date(value: str) -> datetime | None:
    """Read an ISO date. A value without a time zone is taken as UTC."""
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _declared(page: _Page, meta: list[str], key: str) -> datetime | None:
    """A date the page itself declares. Never guessed from its text."""
    candidates = list(meta)
    for block in page.structured:
        try:
            data = json.loads(block)
        except (ValueError, RecursionError):
            continue
        items: list[Any] = data if isinstance(data, list) else [data]
        for item in list(items):
            if isinstance(item, dict) and isinstance(item.get("@graph"), list):
                items = [*items, *item["@graph"]]
        candidates += [
            item[key] for item in items if isinstance(item, dict) and isinstance(item.get(key), str)
        ]
    return next((date for value in candidates if (date := _parse_date(value))), None)


def _read_html(html: str) -> tuple[_Page, list[tuple[str | None, str]]]:
    page = _Page(keep_boilerplate=False)
    page.feed(html)
    page.finish()
    if not page.blocks:  # for example a page wrapped entirely in a form
        page = _Page(keep_boilerplate=True)
        page.feed(html)
        page.finish()
    main = [(section, text) for section, inside, text in page.blocks if inside]
    if sum(len(text) for _, text in main) >= _MIN_MAIN_CHARS:
        return page, main
    return page, [(section, text) for section, _, text in page.blocks]


def page_to_document(
    response: Response, *, max_chars: int, max_pages: int, check: Check = lambda: None
) -> Document:
    """Extract readable text. Scripts are never run."""
    kind = response.content_type
    title = ""
    published = modified = None
    metadata: dict[str, Any] = {"content_type": kind}
    try:
        if kind in ("text/html", "application/xhtml+xml"):
            page, blocks = _read_html(_decode(response))
            builder = TextBuilder(max_chars)
            for section, text in blocks:
                builder.add(text, end="\n\n", join=True, section=section)
            extracted = builder.result()
            title = page.title
            published = _declared(page, page.dates, "datePublished")
            modified = _declared(page, page.changes, "dateModified")
        elif kind == "application/pdf":
            extracted = extract_pdf(
                response.body, max_chars=max_chars, max_pages=max_pages, check=check
            )
            title = str(extracted.metadata.get("title", ""))
            metadata |= extracted.metadata
        elif kind in ("text/plain", "text/markdown"):
            builder = TextBuilder(max_chars)
            builder.add(_decode(response), end="")
            extracted = builder.result()
        else:
            raise RetrievalError(f"Unsupported content type {kind[:50] or '(none)'!r}")
    except DocumentProcessingError as exc:
        raise RetrievalError(str(exc)) from None
    if modified is not None:
        metadata["modified_at"] = modified.isoformat()
    if not extracted.text.strip():
        raise RetrievalError("Page has no readable text; it may need JavaScript")
    return Document(
        title=title or response.url,
        uri=response.url,
        text=extracted.text,
        sha256=hashlib.sha256(response.body).hexdigest(),
        source_type="web",
        published_at=published,
        segments=extracted.segments,
        metadata=metadata,
    )
