"""Text extraction from PDF, DOCX, CSV and JSON.

Each extractor returns plain text plus segments that map parts of it back to a page, section
or record. Nothing here executes macros, scripts, links or embedded objects.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple
from xml.etree.ElementTree import Element, ParseError, TreeBuilder
from xml.parsers import expat

from .exceptions import DocumentProcessingError, ThinkAirsonError
from .models import Segment
from .text import normalize

Check = Callable[[], None]
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MAX_JSON_PATH = 300


class Extracted(NamedTuple):
    text: str
    segments: list[Segment]
    metadata: dict[str, Any]


class TextBuilder:
    """Accumulates text and the segments describing it."""

    def __init__(self, max_chars: int) -> None:
        self._parts: list[str] = []
        self._length = 0
        self._max = max_chars
        self.segments: list[Segment] = []

    def add(self, text: str, *, end: str, join: bool = False, **location: Any) -> None:
        """Append text. With `join`, extend the previous segment if its location is the same,
        so that neighbouring paragraphs are searched together."""
        if not text.strip():
            return
        start = self._length
        if start + len(text) + len(end) > self._max:
            raise DocumentProcessingError(f"extracted text exceeds {self._max} characters")
        self._parts += (text, end)
        self._length += len(text) + len(end)
        segment = Segment(start=start, end=start + len(text), **location)
        if join and self.segments:
            previous = self.segments[-1]
            if (
                segment.model_copy(update={"start": previous.start, "end": previous.end})
                == previous
            ):
                previous.end = segment.end
                return
        self.segments.append(segment)

    def result(self, **metadata: Any) -> Extracted:
        kept = {key: value for key, value in metadata.items() if value not in (None, "")}
        return Extracted("".join(self._parts), self.segments, kept)


def extract_pdf(data: bytes, *, max_chars: int, max_pages: int, check: Check) -> Extracted:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise DocumentProcessingError(
            'PDF support is not installed. Run: pip install "thinkairson[pdf]"'
        ) from None
    builder = TextBuilder(max_chars)
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentProcessingError("the PDF is password protected")
        pages = len(reader.pages)
        if pages > max_pages:
            raise DocumentProcessingError(f"has {pages} pages; the limit is {max_pages}")
        blank = 0
        for number, page in enumerate(reader.pages, start=1):
            check()
            text = page.extract_text()
            blank += not text.strip()
            builder.add(text, end="\n\n", page=number)
        info = reader.metadata
        metadata = {"title": info.title, "author": info.author} if info else {}
    except ThinkAirsonError:
        raise
    except Exception as exc:
        # pypdf raises many unrelated types on damaged files.
        raise DocumentProcessingError(f"damaged or unsupported PDF ({type(exc).__name__})") from exc
    if not builder.segments:
        raise DocumentProcessingError("no extractable text; scanned PDFs need OCR first")
    return builder.result(
        pages=pages,
        pages_without_text=blank or None,
        **{key: str(value) for key, value in metadata.items() if value},
    )


def extract_docx(data: bytes, *, max_chars: int, max_bytes: int, check: Check) -> Extracted:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            body = _xml(_member(archive, "word/document.xml", max_bytes)).find(f"{_W}body")
            names = set(archive.namelist())
            levels = (
                _heading_levels(_xml(_member(archive, "word/styles.xml", max_bytes)))
                if "word/styles.xml" in names
                else {}
            )
    except DocumentProcessingError:
        raise
    except (zipfile.BadZipFile, KeyError, ParseError, expat.ExpatError, ValueError) as exc:
        raise DocumentProcessingError(f"damaged DOCX ({type(exc).__name__})") from None
    except (RuntimeError, NotImplementedError, OSError, EOFError):
        raise DocumentProcessingError("encrypted or unsupported DOCX") from None
    if body is None:
        raise DocumentProcessingError("damaged DOCX (no body)")

    builder = TextBuilder(max_chars)
    trail: list[tuple[int, str]] = []
    section: str | None = None
    for block in _blocks(body):
        check()
        if block.tag == f"{_W}tbl":
            for row in block.iter(f"{_W}tr"):
                cells = [normalize(_run_text(cell)) for cell in row.iter(f"{_W}tc")]
                builder.add(" | ".join(cells), end="\n", section=section)
            continue
        text = _run_text(block).strip()
        style = block.find(f"{_W}pPr/{_W}pStyle")
        level = levels.get(style.get(f"{_W}val", "")) if style is not None else None
        if level is not None and text:
            trail = [item for item in trail if item[0] < level]
            trail.append((level, normalize(text)))
            section = " > ".join(name for _, name in trail)
        builder.add(text, end="\n\n", join=True, section=section)
    return builder.result()


def _member(archive: zipfile.ZipFile, name: str, limit: int) -> bytes:
    # Read with a hard cap: the size declared in a ZIP header can lie.
    with archive.open(name) as handle:
        content = handle.read(limit + 1)
    if len(content) > limit:
        raise DocumentProcessingError("DOCX content is too large when unpacked")
    return content


def _xml(content: bytes) -> Element:
    """Parse XML, refusing any DTD. This rules out entity expansion and external entities."""
    builder = TreeBuilder()
    parser = expat.ParserCreate(namespace_separator="}")

    def name(raw: str) -> str:
        return "{" + raw if "}" in raw else raw

    def refuse(*_: object) -> None:
        raise DocumentProcessingError("DOCX contains a DTD, which is not allowed")

    parser.StartDoctypeDeclHandler = refuse
    parser.StartElementHandler = lambda tag, attributes: builder.start(
        name(tag), {name(key): value for key, value in attributes.items()}
    )
    parser.EndElementHandler = lambda tag: builder.end(name(tag))
    parser.CharacterDataHandler = builder.data
    parser.Parse(content, True)
    return builder.close()


def _heading_levels(styles: Element) -> dict[str, int]:
    """Map style ids to heading levels by style name, since ids vary with Word's language."""
    levels = {}
    for style in styles.iter(f"{_W}style"):
        label = style.find(f"{_W}name")
        text = label.get(f"{_W}val", "").lower() if label is not None else ""
        if match := re.fullmatch(r"heading ([1-9])", text):
            levels[style.get(f"{_W}styleId", "")] = int(match.group(1))
        elif text == "title":
            levels[style.get(f"{_W}styleId", "")] = 0
    return levels


def _blocks(parent: Element) -> Iterator[Element]:
    """Top-level paragraphs and tables, looking through content controls."""
    stack = list(reversed(parent))
    while stack:
        node = stack.pop()
        if node.tag in (f"{_W}p", f"{_W}tbl"):
            yield node
        elif node.tag in (f"{_W}sdt", f"{_W}sdtContent", f"{_W}ins"):
            stack.extend(reversed(node))


def _run_text(element: Element) -> str:
    pieces = []
    for node in element.iter():
        if node.tag == f"{_W}t":
            pieces.append(node.text or "")
        elif node.tag in (f"{_W}tab", f"{_W}br", f"{_W}cr", f"{_W}p"):
            pieces.append(" ")
    return "".join(pieces)


def extract_csv(text: str, *, max_chars: int, check: Check) -> Extracted:
    """One line per record, as `header: value | header: value`. Row 1 must be the header."""
    try:
        dialect: Any = csv.Sniffer().sniff(text[:10_000], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    builder = TextBuilder(max_chars)
    count = 0
    try:
        reader = csv.reader(io.StringIO(text, newline=""), dialect)
        header = [normalize(cell) for cell in next(reader, [])]
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            count += 1
            if count % 1_000 == 1:
                check()
            fields = [
                f"{(header[i] if i < len(header) else '') or f'column {i + 1}'}: {normalize(cell)}"
                for i, cell in enumerate(row)
                if cell.strip()
            ]
            builder.add(" | ".join(fields), end="\n", record=f"row {count}")
    except csv.Error as exc:
        raise DocumentProcessingError(f"invalid CSV ({exc})") from None
    if not builder.segments:
        raise DocumentProcessingError("CSV has no data rows below its header")
    return builder.result(rows=count, columns=header)


def extract_json(text: str, *, max_chars: int, check: Check) -> Extracted:
    """One line per object, holding its simple values, labelled with its JSON path."""
    builder = TextBuilder(max_chars)
    try:
        data = json.loads(text)
        for count, (path, line) in enumerate(_json_lines(data, "$")):
            if count % 1_000 == 0:
                check()
            builder.add(line, end="\n", record=path)
    except (ValueError, RecursionError) as exc:
        raise DocumentProcessingError(f"invalid JSON ({type(exc).__name__})") from None
    if not builder.segments:
        raise DocumentProcessingError("JSON contains no values")
    return builder.result()


def _json_lines(value: Any, path: str) -> Iterator[tuple[str, str]]:
    if len(path) > _MAX_JSON_PATH:
        raise ValueError("nesting too deep")
    if isinstance(value, dict):
        simple = [
            f"{normalize(key)}: {_scalar(item)}"
            for key, item in value.items()
            if not isinstance(item, dict | list) and item is not None
        ]
        if simple:
            yield path, " | ".join(simple)
        for key, item in value.items():
            if isinstance(item, dict | list):
                yield from _json_lines(item, f"{path}.{normalize(key)}")
    elif isinstance(value, list):
        if value and not any(isinstance(item, dict | list) for item in value):
            name = path.rsplit(".", 1)[-1] if "." in path else "values"
            yield path, f"{name}: " + ", ".join(_scalar(item) for item in value)
            return
        for index, item in enumerate(value):
            yield from _json_lines(item, f"{path}[{index}]")
    elif value is not None:
        yield path, _scalar(value)


def _scalar(value: Any) -> str:
    return normalize(value) if isinstance(value, str) else json.dumps(value)
