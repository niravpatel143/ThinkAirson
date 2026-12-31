"""Check statements and compare options. Needs no model or network.

Run: python examples/check_and_compare.py
"""

import sys

from thinkairson import Document, ThinkAirson

DOCUMENTS = [
    Document.from_text("Document processing costs 40,000 rupees to launch.", title="Proposal A"),
    Document.from_text("The chatbot agency costs 90,000 rupees to launch.", title="Proposal B"),
]

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    tw = ThinkAirson()
    report = tw.verify(
        ["Document processing costs 40,000 rupees.", "The chatbot agency costs 50,000 rupees."],
        documents=DOCUMENTS,
    )
    for claim in report.claims:
        print(f"{claim.status}: {claim.text} {claim.explanation}")
    result = tw.compare(
        ["Proposal A", "Proposal B"], ["cost"], documents=DOCUMENTS, budget="50,000 rupees"
    )
    for option in result.comparison.options:
        print(f"#{option.rank} {option.name}: {option.total} (over budget: {option.over_budget})")
    print(result.recommendations[0].text)
