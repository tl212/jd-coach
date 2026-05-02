"""LangGraph pipeline for jd-coach.

Each subgraph (routing, extracting, scoring) lives in its own module
and is composed into the top-level graph via build_graph().
"""

from jd_coach.core.pipeline.graph import build_graph

__all__ = ["build_graph"]
