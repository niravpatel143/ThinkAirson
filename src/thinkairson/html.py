"""The Markdown report as one self-contained HTML page.

This is not a general Markdown converter. It reads only what `report.py` writes, where text from
sources is already escaped, so both formats always say the same.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from html import escape

_INLINE = re.compile(
    r"\\(?P<char>.)"
    r"|\*\*(?P<bold>(?:\\.|[^\\*])+)\*\*"
    r"|`(?P<code>[^`]*)`"
    r"|(?P<url>https?://(?:\\.|[^\s\\,\"'()])+)"
)
_REFERENCE = re.compile(r"- S\d+: ")
_ITALIC = re.compile(r"_((?:\\.|[^\\_])+)_")
_CELL = re.compile(r"(?<!\\)\|")

# No scripts, no images, nothing loaded from anywhere, whatever a source contains.
CONTENT_POLICY = (
    "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
)

_STYLE = """
:root { color-scheme: light dark }
body { font: 16px/1.6 system-ui, "Nirmala UI", sans-serif; max-width: 52rem; margin: 2rem auto;
  padding: 0 1rem; overflow-wrap: anywhere }
h1 { font-size: 1.8rem } h2 { font-size: 1.25rem; margin-top: 2rem; border-bottom: 1px solid #8886 }
blockquote { margin: .5rem 0 1.25rem; padding: .25rem 1rem; border-left: 4px solid #4a7fd0 }
table { border-collapse: collapse } th, td { border: 1px solid #8886; padding: .35rem .6rem;
  text-align: left } .table { overflow-x: auto }
@media print { body { max-width: none; margin: 0; font-size: 11pt } h2 { break-after: avoid }
  blockquote, tr { break-inside: avoid } }
"""


def markdown_to_html(report: str, *, title: str) -> str:
    """Convert a report made by `render_markdown`."""
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{CONTENT_POLICY}">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(title)}</title>\n<style>{_STYLE}</style>\n</head>\n<body>\n"
        + "\n".join(_blocks(report.splitlines()))
        + "\n</body>\n</html>\n"
    )


def _blocks(lines: list[str]) -> Iterable[str]:
    index = 0
    while index < len(lines):
        line = lines[index]
        for mark, wrap in (("- ", _list), ("> ", _quote), ("|", _table)):
            if line.startswith(mark):
                end = index
                while end < len(lines) and lines[end].startswith(mark):
                    end += 1
                yield wrap(lines[index:end])
                index = end
                break
        else:
            index += 1
            if line.startswith("## "):
                yield f"<h2>{_inline(line[3:])}</h2>"
            elif line.startswith("# "):
                yield f"<h1>{_inline(line[2:])}</h1>"
            elif line and (whole := _ITALIC.fullmatch(line)):
                yield f"<p><em>{_inline(whole[1])}</em></p>"
            elif line:
                yield f"<p>{_inline(line)}</p>"


def _list(lines: list[str]) -> str:
    items = (_inline(line[2:], link=_REFERENCE.match(line) is not None) for line in lines)
    return "<ul>\n" + "\n".join(f"<li>{item}</li>" for item in items) + "\n</ul>"


def _quote(lines: list[str]) -> str:
    return "<blockquote>" + "<br>".join(_inline(line[2:]) for line in lines) + "</blockquote>"


def _table(lines: list[str]) -> str:
    rows = [[_inline(c.strip()) for c in _CELL.split(line)[1:-1]] for line in lines]
    head = "".join(f"<th>{cell}</th>" for cell in rows[0])
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>\n" for row in rows[2:]
    )
    return f'<div class="table"><table>\n<tr>{head}</tr>\n{body}</table></div>'


def _inline(text: str, *, link: bool = False) -> str:
    """Only the list of sources gets links, never the text quoted from them."""

    def replace(match: re.Match[str]) -> str:
        if match["char"]:
            return _text(match["char"])
        if match["bold"]:
            return f"<strong>{_inline(match['bold'])}</strong>"
        if match["url"]:
            url = _text(re.sub(r"\\(.)", r"\1", match["url"]))
            if not link:
                return url
            return f'<a href="{url}" rel="noopener noreferrer nofollow">{url}</a>'
        return f"<code>{_text(match['code'] or '')}</code>"

    out, last = [], 0
    for match in _INLINE.finditer(text):
        out += [_text(text[last : match.start()]), replace(match)]
        last = match.end()
    return "".join([*out, _text(text[last:])])


def _text(text: str) -> str:
    """Escape again without doubling what the report already escaped."""
    text = re.sub(r"&(?!(?:amp|lt|gt);)", "&amp;", text)
    return text.replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
