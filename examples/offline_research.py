"""Offline research over in-memory documents. Needs no model, network or configuration.

Run: python examples/offline_research.py
"""

import sys

from thinkairson import Document, ThinkAirson

DOCUMENTS = [
    Document.from_text(
        "# Proposal A\n\n## Pricing\n\nDocument processing costs 40,000 rupees to launch.\n\n"
        "## Risks\n\nThe main risk is slow customer adoption.\n",
        title="Proposal A (example data)",
        source_type="markdown",
    ),
    Document.from_text(
        "# Proposal B\n\n## Pricing\n\nThe chatbot agency needs an investment of 90,000 rupees.\n\n"
        "## Benefits\n\nSupport contracts bring recurring revenue.\n",
        title="Proposal B (example data)",
        source_type="markdown",
    ),
]

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tw = ThinkAirson()
    result = tw.research(
        "Compare the cost and risk of these proposals.",
        documents=DOCUMENTS,
        on_progress=lambda e: print(f"[{e.completed}/{e.total}] {e.message}"),
    )
    print(f"\n{result.status}\n{result.answer}\n")
    print(tw.get_report(result.id))
