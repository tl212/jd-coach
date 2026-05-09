"""Extracting node — pull structured fields from the raw JD text.

when an LLM client is available on the graph state, uses a structured
chat call for high-accuracy extraction. falls back to regex and
heuristics when no LLM is configured.
"""

from __future__ import annotations

import re

from jd_coach.core.models import GraphState, JDFields, RoleType

# ---------------------------------------------------------------------------
# comp extraction
# ---------------------------------------------------------------------------

_COMP_RE = re.compile(
    r"\$\s*(\d{2,3})[kK]?\s*[-–—to]+\s*\$?\s*(\d{2,3})[kK]?",
    re.IGNORECASE,
)

_SINGLE_COMP_RE = re.compile(
    r"\$\s*(\d{2,3})[kK]",
    re.IGNORECASE,
)


def _extract_comp(text: str) -> tuple[int | None, int | None]:
    m = _COMP_RE.search(text)
    if m:
        low, high = int(m.group(1)), int(m.group(2))
        # normalise bare numbers like 120 to thousands
        if low < 500:
            low *= 1000
        if high < 500:
            high *= 1000
        return low, high
    m = _SINGLE_COMP_RE.search(text)
    if m:
        val = int(m.group(1))
        if val < 500:
            val *= 1000
        return val, None
    return None, None


# ---------------------------------------------------------------------------
# yoe extraction
# ---------------------------------------------------------------------------

_YOE_RE = re.compile(
    r"(\d+)\+?\s*(?:or more\s*)?years?\s+(?:of\s+)?(?:professional\s+)?experience",
    re.IGNORECASE,
)


def _extract_yoe(text: str) -> int | None:
    m = _YOE_RE.search(text)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# remote flag
# ---------------------------------------------------------------------------

_REMOTE_POSITIVE = re.compile(r"\b(remote|fully remote|100%\s*remote|work from home|wfh)\b", re.IGNORECASE)
_REMOTE_NEGATIVE = re.compile(r"\b(on-?site|in-?office|hybrid|on location)\b", re.IGNORECASE)


def _extract_remote(text: str) -> bool | None:
    if _REMOTE_POSITIVE.search(text):
        return True
    if _REMOTE_NEGATIVE.search(text):
        return False
    return None


# ---------------------------------------------------------------------------
# skills extraction
# ---------------------------------------------------------------------------

# common tech skills to scan for; grows over time
_SKILL_TOKENS = [
    "python", "javascript", "typescript", "go", "golang", "java", "c\\+\\+", "c#", "rust", "ruby",
    "react", "next\\.js", "vue", "angular", "svelte",
    "node\\.js", "fastapi", "django", "flask", "express",
    "postgresql", "mysql", "sqlite", "mongodb", "redis", "elasticsearch",
    "docker", "kubernetes", "terraform", "ansible",
    "aws", "gcp", "azure",
    "langgraph", "langchain", "openai", "anthropic",
    "git", "github", "gitlab", "ci/cd",
    "rest", "graphql", "grpc",
    "pandas", "numpy", "pytorch", "tensorflow", "scikit-learn",
    "sql", "nosql",
]

_REQUIRED_SECTION_RE = re.compile(
    r"(required|must.have|minimum qualifications?|basic qualifications?)(.*?)"
    r"(preferred|nice.to.have|bonus|plus|$)",
    re.IGNORECASE | re.DOTALL,
)

_PREFERRED_SECTION_RE = re.compile(
    r"(preferred|nice.to.have|bonus|plus)(.*?)$",
    re.IGNORECASE | re.DOTALL,
)


def _find_skills(text: str) -> list[str]:
    found = []
    for token in _SKILL_TOKENS:
        if re.search(rf"\b{token}\b", text, re.IGNORECASE):
            # normalise display name
            found.append(re.sub(r"\\", "", token))
    return found


def _extract_skills(text: str) -> tuple[list[str], list[str]]:
    req_match = _REQUIRED_SECTION_RE.search(text)
    pref_match = _PREFERRED_SECTION_RE.search(text)

    req_text = req_match.group(2) if req_match else text
    pref_text = pref_match.group(2) if pref_match else ""

    required = _find_skills(req_text)
    preferred = _find_skills(pref_text)

    # remove preferred items already captured as required
    preferred = [s for s in preferred if s not in required]
    return required, preferred


# ---------------------------------------------------------------------------
# title / company (best-effort first-line heuristic)
# ---------------------------------------------------------------------------

def _extract_title_company(text: str) -> tuple[str, str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    title = lines[0] if lines else ""
    # look for "at <Company>" or "<Company> is hiring" patterns
    company = ""
    at_match = re.search(r"\bat\s+([A-Z][A-Za-z0-9 &,\.]+)", text)
    if at_match:
        company = at_match.group(1).strip()
    return title, company


# ---------------------------------------------------------------------------
# LLM-enhanced extraction
# ---------------------------------------------------------------------------

_EXTRACT_PROMPT = """extract structured fields from the following job description.
return every field you can find. leave fields as their default when the
information is not present in the text.

job description:
---
{raw_jd}
---"""


def _extract_with_llm(state: GraphState) -> GraphState:
    """Use the LLM client to extract JDFields from the raw JD."""
    prompt = _EXTRACT_PROMPT.format(raw_jd=state.raw_jd)
    fields: JDFields = state.llm.structured_chat(prompt, JDFields)

    # preserve role_type already set by routing node
    if state.jd_fields.role_type != RoleType.OTHER:
        fields = fields.model_copy(update={"role_type": state.jd_fields.role_type})

    return state.model_copy(update={"jd_fields": fields})


# ---------------------------------------------------------------------------
# heuristic extraction (fallback)
# ---------------------------------------------------------------------------


def _extract_with_heuristics(state: GraphState) -> GraphState:
    """Regex / keyword fallback when no LLM is available."""
    text = state.raw_jd
    title, company = _extract_title_company(text)
    required_skills, preferred_skills = _extract_skills(text)
    comp_low, comp_high = _extract_comp(text)
    yoe = _extract_yoe(text)
    remote = _extract_remote(text)

    # preserve role_type already set by routing node
    updated_fields = state.jd_fields.model_copy(
        update={
            "title": title,
            "company": company,
            "required_skills": required_skills,
            "preferred_skills": preferred_skills,
            "min_yoe": yoe,
            "remote": remote,
            "comp_low": comp_low,
            "comp_high": comp_high,
        }
    )
    return state.model_copy(update={"jd_fields": updated_fields})


# ---------------------------------------------------------------------------
# node entry point
# ---------------------------------------------------------------------------


def run_extracting(state: GraphState) -> GraphState:
    """Extracting node entry point — populates jd_fields from raw_jd."""
    if state.llm is not None:
        return _extract_with_llm(state)
    return _extract_with_heuristics(state)
