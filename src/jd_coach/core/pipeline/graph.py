"""LangGraph pipeline composition for jd-coach.

builds and compiles the top-level StateGraph that wires the three nodes:
  routing -> extracting -> scoring

the compiled graph is the single entry point the CLI (and any future
interface, e.g. a FastAPI server) uses to run a full analysis.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from jd_coach.core.models import GraphState
from jd_coach.core.pipeline.extracting import run_extracting
from jd_coach.core.pipeline.routing import run_routing
from jd_coach.core.pipeline.scoring import run_scoring

# node name constants — keeps wiring readable and typo-safe
_ROUTING = "routing"
_EXTRACTING = "extracting"
_SCORING = "scoring"


def build_graph() -> StateGraph:
    """Build and compile the jd-coach analysis pipeline.

    returns a compiled LangGraph StateGraph ready to invoke with
    GraphState as input.
    """
    graph = StateGraph(GraphState)

    graph.add_node(_ROUTING, run_routing)
    graph.add_node(_EXTRACTING, run_extracting)
    graph.add_node(_SCORING, run_scoring)

    graph.set_entry_point(_ROUTING)
    graph.add_edge(_ROUTING, _EXTRACTING)
    graph.add_edge(_EXTRACTING, _SCORING)
    graph.add_edge(_SCORING, END)

    return graph.compile()
