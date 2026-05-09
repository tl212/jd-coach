"""Shared Pydantic schemas for jd-coach."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from jd_coach.core.llm.base import LLMClient


# ---------------------------------------------------------------------------
# role classification
# ---------------------------------------------------------------------------


class RoleType(str, Enum):
    """Broad role category detected from the job description."""

    SWE = "swe"
    DATA_SCIENCE = "data_science"
    DEVOPS = "devops"
    PRODUCT = "product"
    DESIGN = "design"
    OTHER = "other"


# ---------------------------------------------------------------------------
# extracted jd fields
# ---------------------------------------------------------------------------


class JDFields(BaseModel):
    """Structured fields pulled from the raw job description text."""

    title: str = ""
    company: str = ""
    role_type: RoleType = RoleType.OTHER
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    # none means the value was not found in the text
    min_yoe: int | None = None
    location: str = ""
    remote: bool | None = None
    comp_low: int | None = None
    comp_high: int | None = None


# ---------------------------------------------------------------------------
# user profile
# ---------------------------------------------------------------------------


class UserProfile(BaseModel):
    """User profile loaded from ~/.config/jd-coach/profile.yml."""

    name: str = ""
    skills: list[str] = Field(default_factory=list)
    years_of_experience: int = 0
    preferred_roles: list[RoleType] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)
    remote_only: bool = False
    target_comp_min: int | None = None


# ---------------------------------------------------------------------------
# scoring output
# ---------------------------------------------------------------------------


class SkillGap(BaseModel):
    """A single required skill and whether the user has it."""

    skill: str
    matched: bool


class ScoringOutput(BaseModel):
    """Final scoring results produced by the scoring node."""

    # 0-100 composite score
    match_score: Annotated[int, Field(ge=0, le=100)] = 0
    skill_gaps: list[SkillGap] = Field(default_factory=list)
    # human-readable bullet points to use in cover letters / interviews
    talking_points: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# langgraph state container
# ---------------------------------------------------------------------------


class GraphState(BaseModel):
    """Typed state threaded through every node in the pipeline."""

    model_config = {"arbitrary_types_allowed": True}

    # input
    raw_jd: str = ""
    profile: UserProfile = Field(default_factory=UserProfile)

    # optional LLM client — when set, nodes use LLM-enhanced paths
    llm: Any = Field(default=None, exclude=True)

    # populated by extracting node
    jd_fields: JDFields = Field(default_factory=JDFields)

    # populated by scoring node
    scoring: ScoringOutput = Field(default_factory=ScoringOutput)


__all__ = [
    "RoleType",
    "JDFields",
    "UserProfile",
    "SkillGap",
    "ScoringOutput",
    "GraphState",
]
