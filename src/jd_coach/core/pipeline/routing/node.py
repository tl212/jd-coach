"""Routing node — classify the role type from the raw JD text.

uses keyword matching against the raw text to assign a RoleType.
deterministic and LLM-free; intended to be replaced or augmented with
a structured LLM call in the next phase.
"""

from __future__ import annotations

import re

from jd_coach.core.models import GraphState, RoleType

# keyword sets ordered from most-specific to most-generic so the first
# match wins without ambiguity
_ROLE_KEYWORDS: list[tuple[RoleType, list[str]]] = [
    (
        RoleType.DATA_SCIENCE,
        ["data scientist", "machine learning", "ml engineer", "deep learning", "nlp", "data science"],
    ),
    (
        RoleType.DEVOPS,
        ["devops", "site reliability", "sre", "platform engineer", "infrastructure engineer", "cloud engineer"],
    ),
    (
        RoleType.PRODUCT,
        ["product manager", "product owner", "program manager", "pm "],
    ),
    (
        RoleType.DESIGN,
        ["ux designer", "ui designer", "product designer", "visual designer", "interaction designer"],
    ),
    (
        RoleType.SWE,
        [
            "software engineer",
            "software developer",
            "backend engineer",
            "frontend engineer",
            "full stack",
            "fullstack",
            "full-stack",
            "mobile engineer",
            "ios engineer",
            "android engineer",
        ],
    ),
]


def _classify_role(text: str) -> RoleType:
    """Return the first matching RoleType or OTHER if nothing matches."""
    lowered = text.lower()
    for role_type, keywords in _ROLE_KEYWORDS:
        if any(re.search(re.escape(kw), lowered) for kw in keywords):
            return role_type
    return RoleType.OTHER


def run_routing(state: GraphState) -> GraphState:
    """Routing node entry point — writes role_type into jd_fields."""
    role_type = _classify_role(state.raw_jd)
    updated_fields = state.jd_fields.model_copy(update={"role_type": role_type})
    return state.model_copy(update={"jd_fields": updated_fields})
