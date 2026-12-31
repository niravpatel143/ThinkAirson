"""A LangGraph workflow: research, and look deeper once if the first try finds nothing.

Needs LangGraph: pip install "thinkairson[langgraph]"
Run: python examples/langgraph_workflow.py
"""

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from thinkairson import Document, ThinkAirson
from thinkairson.integrations.langgraph import research_node


class State(TypedDict, total=False):
    question: str
    documents: list[Any]
    research: dict[str, Any]


def found_something(state: State) -> str:
    return END if state["research"]["status"] == "completed" else "deep"


if __name__ == "__main__":
    tw = ThinkAirson()
    builder = StateGraph(State)
    builder.add_node("quick", research_node(tw, depth="quick"))
    builder.add_node("deep", research_node(tw, depth="deep"))
    builder.add_edge(START, "quick")
    builder.add_conditional_edges("quick", found_something)
    builder.add_edge("deep", END)
    offer = Document.from_text("Hosting costs 40 dollars per month.", title="Offer")
    done = builder.compile().invoke({"question": "What does hosting cost?", "documents": [offer]})
    print(done["research"]["answer"])
