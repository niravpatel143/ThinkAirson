"""Safe local file loading and section-aware chunking."""

from __future__ import annotations

import bisect
import hashlib
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .config import ExecutionMode, ThinkAirsonConfig
from .exceptions import DocumentProcessingError
from .formats import Check, Extracted, extract_csv, extract_docx, extract_json, extract_pdf
from .models import Document, Segment
from .text import Span, sentences, terms

SUPPORTED_TYPES = {
    ".txt": "text",
    ".md": "markdown",
    ".markdown": "markdown",
    ".pdf": "pdf",
    ".docx": "docx",
    ".csv": "csv",
    ".tsv": "csv",
    ".json": "json",
}

_BOMS = (
    (b"\xef\xbb\xbf", "utf-8-sig"),
    (b"\xff\xfe", "utf-16"),
    (b"\xfe\xff", "utf-16"),
)
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(```+|~~~+)")


def load_document(
    path: str | Path, config: ThinkAirsonConfig, check: Check = lambda: None
) -> Document:
    """Read a file, enforcing type, size and directory limits.

    `check` is called during long extractions and may raise to stop them.
    """
    raw_path = os.fspath(path)
    name = Path(raw_path).name or raw_path
    if "\x00" in raw_path:
        raise DocumentProcessingError("Path contains a null byte")
    if config.mode is ExecutionMode.OFFLINE and is_unc(raw_path):
        # Merely opening a UNC path makes Windows contact (and authenticate to) that host.
        raise DocumentProcessingError(f"{name}: network paths are blocked in offline mode")
    try:
        resolved = Path(raw_path).resolve(strict=True)
    except (OSError, RuntimeError):
        raise DocumentProcessingError(f"{name}: file not found or not accessible") from None
    if config.allowed_directories is not None and not any(
        resolved.is_relative_to(root.resolve()) for root in config.allowed_directories
    ):
        raise DocumentProcessingError(f"{name}: outside the allowed directories")
    source_type = SUPPORTED_TYPES.get(resolved.suffix.lower())
    if source_type is None:
        raise DocumentProcessingError(
            f"{name}: unsupported type {resolved.suffix or '(none)'!r}; "
            f"supported: {', '.join(SUPPORTED_TYPES)}"
        )
    if not resolved.is_file():
        raise DocumentProcessingError(f"{name}: not a regular file")
    try:
        with resolved.open("rb") as handle:
            data = handle.read(config.max_document_bytes + 1)
    except OSError as exc:
        raise DocumentProcessingError(f"{name}: cannot be read ({exc.strerror})") from None
    if len(data) > config.max_document_bytes:
        raise DocumentProcessingError(f"{name}: larger than {config.max_document_bytes} bytes")

    try:
        text, segments, metadata = _extract(data, source_type, config, check)
    except DocumentProcessingError as exc:
        raise DocumentProcessingError(f"{name}: {exc}") from exc.__cause__
    if not text.strip():
        raise DocumentProcessingError(f"{name}: contains no text")
    return Document(
        title=resolved.name,
        uri=resolved.as_uri(),
        text=text,
        sha256=hashlib.sha256(data).hexdigest(),
        source_type=source_type,
        segments=segments,
        metadata={"bytes": len(data), **metadata},
    )


def _extract(data: bytes, source_type: str, config: ThinkAirsonConfig, check: Check) -> Extracted:
    limit = config.max_extracted_chars
    if source_type == "pdf":
        return extract_pdf(data, max_chars=limit, max_pages=config.max_pdf_pages, check=check)
    if source_type == "docx":
        return extract_docx(data, max_chars=limit, max_bytes=limit * 4, check=check)
    text, encoding = _decode(data)
    result = Extracted(text, [], {})
    if text.strip() and source_type == "csv":
        result = extract_csv(text, max_chars=limit, check=check)
    elif text.strip() and source_type == "json":
        result = extract_json(text, max_chars=limit, check=check)
    return result._replace(metadata={**result.metadata, "encoding": encoding})


def is_unc(path: str) -> bool:
    return path.startswith("\\\\") or (os.name == "nt" and path.replace("\\", "/")[:2] == "//")


def _decode(data: bytes) -> tuple[str, str]:
    encoding = next((enc for bom, enc in _BOMS if data.startswith(bom)), None)
    if encoding is None and b"\x00" in data:
        raise DocumentProcessingError("binary content in a text file")
    for candidate in (encoding,) if encoding else ("utf-8", "cp1252"):
        try:
            return data.decode(candidate), candidate
        except UnicodeDecodeError:
            continue
    raise DocumentProcessingError("unknown text encoding")


@dataclass(slots=True)
class Chunk:
    document: int  # index into the corpus
    span: Span
    section: str | None
    page: int | None
    record: str | None
    terms: list[str] = field(repr=False)


class LineIndex:
    """Maps character offsets to 1-based line numbers."""

    def __init__(self, text: str) -> None:
        self._starts = [0] + [m.end() for m in re.finditer("\n", text)]

    def line(self, offset: int) -> int:
        return bisect.bisect_right(self._starts, offset)


def _segments(document: Document) -> Iterable[Segment]:
    """Extractor segments, or Markdown split at headings, or the whole text."""
    text = document.text
    if document.source_type != "markdown":
        yield from document.segments or [Segment(start=0, end=len(text))]
        return
    trail: list[tuple[int, str]] = []
    title: str | None = None
    start = offset = 0
    fence: str | None = None
    for line in text.splitlines(keepends=True):
        marker = _FENCE.match(line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
        elif fence is None and (heading := _HEADING.match(line.rstrip("\r\n"))):
            yield Segment(start=start, end=offset, section=title)
            level = len(heading.group(1))
            trail = [item for item in trail if item[0] < level]
            trail.append((level, heading.group(2)))
            title = " > ".join(name for _, name in trail)
            start = offset + len(line)
        offset += len(line)
    yield Segment(start=start, end=offset, section=title)


def chunk_document(document: Document, index: int, max_chars: int) -> list[Chunk]:
    """Pack whole sentences into chunks that never cross a page, section or record."""
    chunks: list[Chunk] = []

    def emit(start: int, end: int, segment: Segment) -> None:
        body = terms(document.text[start:end])
        if body:
            # Section titles are searchable context but are never part of the quoted text.
            chunks.append(
                Chunk(
                    index,
                    Span(start, end),
                    segment.section,
                    segment.page,
                    segment.record,
                    body + terms(segment.section or ""),
                )
            )

    for segment in _segments(document):
        start: int | None = None
        end = segment.start
        for sentence in sentences(document.text, segment.start, segment.end):
            if start is not None and sentence.end - start > max_chars:
                emit(start, end, segment)
                start = None
            if start is None:
                start = sentence.start
            while sentence.end - start > max_chars:  # one oversized "sentence"
                emit(start, start + max_chars, segment)
                start += max_chars
            end = sentence.end
        if start is not None and end > start:
            emit(start, end, segment)
    return chunks
