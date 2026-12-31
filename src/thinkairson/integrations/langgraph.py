"""Use ThinkAirson as steps in a LangGraph graph.

A LangGraph node is a plain function from state to changed state, so nothing here imports
LangGraph, and ThinkAirson never needs it. See examples/langgraph_workflow.py.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..engine import ThinkAirson
from ..exceptions import InputError
from ..models import Depth

Node = Callable[[Mapping[str, Any]], dict[str, Any]]


def research_node(
    engine: ThinkAirson,
    *,
    question: str = "question",
    documents: str = "documents",
    result: str = "research",
    depth: Depth | str = Depth.STANDARD,
) -> Node:
    """A node that researches `state[question]` and stores the result as plain values.

    The first three arguments are the names of state keys. `documents` may be missing from the
    state; the engine's own collection is used then. A run that did not finish does not raise:
    check `state[result]["status"]`, for example to choose the next step.
    """

    def node(state: Mapping[str, Any]) -> dict[str, Any]:
        found = engine.research(_get(state, question), documents=state.get(documents), depth=depth)
        return {result: found.model_dump(mode="json")}

    return node


def verify_node(
    engine: ThinkAirson,
    *,
    claims: str = "claims",
    documents: str = "documents",
    result: str = "verification",
) -> Node:
    """A node that checks `state[claims]`, a text or a list of statements."""

    def node(state: Mapping[str, Any]) -> dict[str, Any]:
        report = engine.verify(_get(state, claims), documents=state.get(documents))
        return {result: report.model_dump(mode="json")}

    return node


def _get(state: Mapping[str, Any], key: str) -> Any:
    if key not in state:
        raise InputError(f"The graph state has no {key!r}")
    return state[key]
