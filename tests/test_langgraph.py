"""The graph steps, alone and inside a real LangGraph graph."""

from __future__ import annotations

import json
from typing import Any, TypedDict

import pytest

from thinkairson import InputError, ThinkAirson
from thinkairson.integrations.langgraph import research_node, verify_node


def test_nodes_are_plain_functions(proposals):
    tw = ThinkAirson()
    state = {"question": "What are the main risks?", "documents": proposals}
    update = research_node(tw)(state)
    assert update["research"]["status"] == "completed"
    json.dumps(update)
    checked = verify_node(tw)({"claims": ["Hosting is free."], "documents": proposals})
    assert checked["verification"]["claims"]
    with pytest.raises(InputError, match="question"):
        research_node(tw)({})


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_in_a_real_graph(proposals):
    graph = pytest.importorskip("langgraph.graph", exc_type=ImportError)

    class State(TypedDict, total=False):
        question: str
        documents: list[Any]
        claims: list[str]
        research: dict[str, Any]
        verification: dict[str, Any]

    tw = ThinkAirson()
    builder = graph.StateGraph(State)
    builder.add_node("study", research_node(tw))
    builder.add_node("check", verify_node(tw))
    builder.add_edge(graph.START, "study")
    builder.add_conditional_edges(
        "study", lambda s: "check" if s["research"]["status"] == "completed" else graph.END
    )
    builder.add_edge("check", graph.END)
    app = builder.compile()
    done = app.invoke(
        {"question": "What are the main risks?", "documents": proposals, "claims": ["It is free."]}
    )
    assert done["verification"]["claims"]
    stopped = app.invoke({"question": "zebra?", "documents": proposals, "claims": ["x y"]})
    assert "verification" not in stopped
