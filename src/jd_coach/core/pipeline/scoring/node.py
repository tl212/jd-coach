"""Scoring node — compute match score, skill gaps, talking points, and flags.

score is a weighted composite of four signals:
  - skill match    (50 pts) — fraction of required skills the user has
  - yoe match      (20 pts) — whether the user meets the min YOE requirement
  - comp match     (15 pts) — whether the role comp floor meets the user's target
  - remote match   (15 pts) — whether the remote signal aligns with user pref

talking points are generated from matched skills and positive role signals.
flags surface mismatches the user should be aware of before applying.
"""

from __future__ import annotations

from jd_coach.core.models import GraphState, SkillGap, ScoringOutput


# ---------------------------------------------------------------------------
# scoring helpers
# ---------------------------------------------------------------------------


def _score_skills(
    required: list[str],
    user_skills: list[str],
) -> tuple[int, list[SkillGap]]:
    """Return (points_0_to_50, skill_gap_list)."""
    if not required:
        return 50, []

    user_lower = {s.lower() for s in user_skills}
    gaps: list[SkillGap] = []
    matched = 0

    for skill in required:
        hit = skill.lower() in user_lower
        gaps.append(SkillGap(skill=skill, matched=hit))
        if hit:
            matched += 1

    ratio = matched / len(required)
    return round(ratio * 50), gaps


def _score_yoe(min_yoe: int | None, user_yoe: int) -> int:
    """Return 0-20 points based on yoe match."""
    if min_yoe is None:
        return 20  # no requirement stated — full points
    return 20 if user_yoe >= min_yoe else round((user_yoe / min_yoe) * 20)


def _score_comp(
    comp_low: int | None,
    target_min: int | None,
) -> int:
    """Return 0 or 15 points based on comp alignment."""
    if comp_low is None or target_min is None:
        return 15  # no data — give benefit of the doubt
    return 15 if comp_low >= target_min else 0


def _score_remote(remote: bool | None, remote_only: bool) -> int:
    """Return 0 or 15 points based on remote alignment."""
    if not remote_only:
        return 15  # user has no remote requirement
    if remote is True:
        return 15
    if remote is None:
        return 8  # unknown — partial credit
    return 0


# ---------------------------------------------------------------------------
# talking points and flags
# ---------------------------------------------------------------------------


def _build_talking_points(
    matched_skills: list[str],
    role_title: str,
    company: str,
) -> list[str]:
    points: list[str] = []
    if matched_skills:
        skills_str = ", ".join(matched_skills[:5])
        points.append(f"highlight hands-on experience with {skills_str}")
    if company:
        points.append(f"research {company}'s product and reference it in your cover letter")
    if role_title:
        points.append(f"frame past projects in terms of the '{role_title}' scope")
    return points


def _build_flags(
    skill_gaps: list[SkillGap],
    min_yoe: int | None,
    user_yoe: int,
    remote: bool | None,
    remote_only: bool,
    comp_low: int | None,
    target_min: int | None,
) -> list[str]:
    flags: list[str] = []

    missing = [g.skill for g in skill_gaps if not g.matched]
    if missing:
        flags.append(f"missing required skills: {', '.join(missing)}")

    if min_yoe is not None and user_yoe < min_yoe:
        flags.append(f"role requires {min_yoe} YOE — you have {user_yoe}")

    if remote_only and remote is False:
        flags.append("role appears to be on-site or hybrid — conflicts with remote-only preference")

    if comp_low is not None and target_min is not None and comp_low < target_min:
        flags.append(
            f"comp floor ${comp_low:,} is below your target minimum ${target_min:,}"
        )

    return flags


# ---------------------------------------------------------------------------
# node entry point
# ---------------------------------------------------------------------------


def run_scoring(state: GraphState) -> GraphState:
    """Scoring node entry point — writes scoring into state."""
    fields = state.jd_fields
    profile = state.profile

    skill_pts, skill_gaps = _score_skills(fields.required_skills, profile.skills)
    yoe_pts = _score_yoe(fields.min_yoe, profile.years_of_experience)
    comp_pts = _score_comp(fields.comp_low, profile.target_comp_min)
    remote_pts = _score_remote(fields.remote, profile.remote_only)

    match_score = skill_pts + yoe_pts + comp_pts + remote_pts

    matched_skills = [g.skill for g in skill_gaps if g.matched]
    talking_points = _build_talking_points(matched_skills, fields.title, fields.company)
    flags = _build_flags(
        skill_gaps,
        fields.min_yoe,
        profile.years_of_experience,
        fields.remote,
        profile.remote_only,
        fields.comp_low,
        profile.target_comp_min,
    )

    scoring = ScoringOutput(
        match_score=match_score,
        skill_gaps=skill_gaps,
        talking_points=talking_points,
        flags=flags,
    )
    return state.model_copy(update={"scoring": scoring})
