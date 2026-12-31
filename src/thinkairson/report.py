"""Report rendering. Quotations, generated text and assumptions stay in separate sections."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from .models import Comparison, Evidence, Finding, ResearchResult, StatementKind
from .text import normalize


def _safe(text: str) -> str:
    """Neutralise markup from untrusted text: no HTML, links, or auto-loading images."""
    text = normalize(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"([\\`*_\[\]|])", r"\\\1", text)
    return re.sub(r"^(\s*)(#|[-+]|\d+[.)])(?=\s)", r"\1\\\2", text)


def _bullets(items: Iterable[str], empty: str) -> list[str]:
    lines = [f"- {_safe(item)}" for item in items]
    return lines or [f"_{empty}_"]


def _findings(findings: Sequence[Finding], empty: str) -> list[str]:
    return [
        f"- {_safe(f.text)} ({', '.join(f.evidence_ids) or 'no evidence cited'})" for f in findings
    ] or [f"_{empty}_"]


def _location(item: Evidence) -> str:
    """Prefer a position in the original file; line numbers only mean that for plain text."""
    parts = []
    if item.page is not None:
        parts.append(f"page {item.page}")
    if item.record:
        parts.append(_safe(item.record))
    if item.section:
        parts.append(f"section “{_safe(item.section)}”")
    if not parts or (item.section and item.page is None and item.record is None):
        same = item.line_start == item.line_end
        parts.append(
            f"line {item.line_start}" if same else f"lines {item.line_start}-{item.line_end}"
        )
    return ", ".join(parts)


def _table(comparison: Comparison | None) -> list[str]:
    if comparison is None:
        return ["_No options were compared._"]
    names = [c.name for c in comparison.criteria]
    header = ["Option", *(_safe(n.replace("_", " ")) for n in names), "Total", "Rank"]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    details = []
    for option in comparison.options:
        row = [_safe(option.name)]
        for name in names:
            cell = comparison.cell(option.name, name)
            row.append(
                f"{cell.score:g} ({cell.method})" if cell.score is not None else "not scored"
            )
            cited = f" ({', '.join(cell.evidence_ids)})" if cell.evidence_ids else ""
            details.append(
                f"- {_safe(option.name)}, {_safe(name.replace('_', ' '))}: "
                f"{_safe(cell.explanation)}{cited}"
            )
        total = "" if option.total is None else f"{option.total:g}"
        note = " (over budget)" if option.over_budget else ""
        row += [total or "none", f"{option.rank or 'none'}{note}"]
        lines.append("| " + " | ".join(row) + " |")
    return [*lines, "", *details, "", _safe(comparison.methodology)]


def _advice(result: ResearchResult) -> list[str]:
    lines = []
    for item in result.recommendations:
        origin = "written by a model" if item.basis == "model" else "from the comparison scores"
        lines += [f"**{_safe(item.text)}** ({origin}; {', '.join(item.evidence_ids)})", ""]
        lines += [_safe(item.explanation), ""] if item.explanation else []
        for title, texts in (
            ("Alternatives", item.alternatives),
            ("Required resources", item.required_resources),
            ("Limitations", item.limitations),
        ):
            lines += [f"{title}:", "", *_bullets(texts, ""), ""] if texts else []
        for title, points in (("Pros", item.pros), ("Cons", item.cons)):
            lines += [f"{title}:", "", *_findings(points, ""), ""] if points else []
    return lines or ["_No recommendation._"]


def render_markdown(result: ResearchResult) -> str:
    understanding = result.understanding
    generated = [f for f in result.findings if f.kind is StatementKind.GENERATED]
    sourced = [f for f in result.findings if f.kind is StatementKind.SOURCED]
    titles = {s.id: s for s in result.sources}

    evidence: list[str] = []
    for item in result.evidence:
        evidence += [
            f"**{item.id}** from {item.source_id}, {_safe(titles[item.source_id].title)}, "
            f"{_location(item)}",
            "",
            f"> {_safe(item.quote)}",
            "",
        ]

    sections: list[tuple[str, list[str]]] = [
        ("Executive Summary", [_safe(line) for line in result.summary.splitlines() if line]),
        ("User Objective", [_safe(result.question)]),
        (
            "Constraints",
            _bullets((f"{c.kind}: {c.value}" for c in understanding.constraints), "None stated."),
        ),
        (
            "Research Method",
            _bullets(
                (
                    f"{key}: {result.metadata[key]}"
                    for key in (
                        "workflow",
                        "mode",
                        "depth",
                        "synthesis",
                        "provider",
                        "search_provider",
                        "web_pages_read",
                        "planner",
                        "verifier",
                    )
                    if result.metadata.get(key) is not None
                ),
                "Not recorded.",
            ),
        ),
        (
            "Research Plan",
            _bullets(
                (
                    f"{t.id} ({t.status}) {t.title}" + (f". {t.note}" if t.note else "")
                    for t in result.plan
                ),
                "No tasks.",
            ),
        ),
        ("Key Findings: Quoted From Sources", _findings(sourced, "None.")),
        (
            "Key Findings: Model-Generated",
            _findings(generated, "None. No model output is included."),
        ),
        (
            "Statement Checks",
            [
                f"- **{c.status}** ({c.strength} evidence, checked by {c.method}): "
                f"{_safe(c.text)} {_safe(c.explanation)}"
                + (f" For: {', '.join(c.supporting_ids)}." if c.supporting_ids else "")
                + (f" Against: {', '.join(c.contradicting_ids)}." if c.contradicting_ids else "")
                for c in result.claims
            ]
            or ["_There were no generated statements to check._"],
        ),
        (
            "Sources That Disagree",
            _bullets(
                (f"{' and '.join(c.evidence_ids)}: {c.explanation}" for c in result.conflicts),
                "None found.",
            ),
        ),
        ("Evidence and Citations", evidence or ["_No evidence._"]),
        ("Comparison", _table(result.comparison)),
        ("Risks Mentioned in Sources", _findings(result.risks, "None found.")),
        ("Recommendation", _advice(result)),
        (
            "Implementation Roadmap",
            _bullets(
                (
                    f"{a.when.replace('_', ' ')}: {a.text}"
                    + (" (suggested by a model)" if a.kind == "model" else "")
                    for a in result.action_plan
                ),
                "No next steps.",
            ),
        ),
        ("Assumptions", _bullets(result.assumptions, "None.")),
        ("Limitations", _bullets(result.limitations, "None recorded.")),
        (
            "Errors",
            _bullets((f"{e.stage}: {e.error_type}: {e.message}" for e in result.errors), "None."),
        ),
        ("Unanswered Questions", _bullets(result.unanswered_questions, "None recorded.")),
        (
            "References",
            _bullets(
                (
                    f"{s.id}: {s.title}, {s.uri}, "
                    + (f"published {s.published_at:%Y-%m-%d}, " if s.published_at else "")
                    + f"retrieved {s.retrieved_at:%Y-%m-%d %H:%M} UTC, "
                    + (f"type {s.quality.category}, " if s.quality else "")
                    + ("old, " if s.quality and s.quality.stale else "")
                    + f"SHA-256 {s.sha256[:16]}"
                    for s in result.sources
                ),
                "No sources.",
            ),
        ),
    ]
    out = ["# Research Report", "", f"Status: **{result.status}** · ID: `{result.id}`", ""]
    for title, body in sections:
        out += [f"## {title}", "", *body, ""]
    return "\n".join(out).rstrip() + "\n"
