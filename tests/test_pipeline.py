"""Pipeline tests — deterministic, no network access required.

covers: models, profile loader, routing/extracting/scoring nodes,
compiled graph execution, and CLI analyze command via Typer's CliRunner.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from jd_coach.core.models import (
    GraphState,
    JDFields,
    RoleType,
    ScoringOutput,
    SkillGap,
    UserProfile,
)
from jd_coach.core.pipeline import build_graph
from jd_coach.core.pipeline.extracting import run_extracting
from jd_coach.core.pipeline.routing import run_routing
from jd_coach.core.pipeline.scoring import run_scoring
from jd_coach.core.profile import load_profile

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

SWE_JD = """
Senior Software Engineer at Acme Corp

We are looking for a full stack software engineer with 5+ years of experience.

Required
- Python
- React
- PostgreSQL
- Docker
- AWS

Preferred
- TypeScript
- Redis

Salary: $130k - $160k. Fully remote.
"""

DS_JD = """
Data Scientist at DataCo
Machine learning engineer with deep learning experience. 3+ years experience.
Required: Python, PyTorch, SQL
On-site in New York.
"""

DEVOPS_JD = """
Platform Engineer at CloudInc
DevOps / site reliability engineer. Terraform, Kubernetes, AWS. 4+ years experience.
Remote.
"""


@pytest.fixture()
def swe_profile() -> UserProfile:
    return UserProfile(
        name="Test User",
        skills=["python", "react", "docker"],
        years_of_experience=6,
        preferred_roles=[RoleType.SWE],
        remote_only=True,
        target_comp_min=120_000,
    )


@pytest.fixture()
def blank_state() -> GraphState:
    return GraphState(raw_jd=SWE_JD)


@pytest.fixture()
def swe_state(swe_profile: UserProfile) -> GraphState:
    return GraphState(raw_jd=SWE_JD, profile=swe_profile)


# ---------------------------------------------------------------------------
# model tests
# ---------------------------------------------------------------------------


class TestModels:
    def test_graph_state_defaults(self) -> None:
        state = GraphState()
        assert state.raw_jd == ""
        assert isinstance(state.profile, UserProfile)
        assert isinstance(state.jd_fields, JDFields)
        assert isinstance(state.scoring, ScoringOutput)

    def test_scoring_output_score_bounds(self) -> None:
        with pytest.raises(Exception):
            ScoringOutput(match_score=101)
        with pytest.raises(Exception):
            ScoringOutput(match_score=-1)

    def test_role_type_values(self) -> None:
        assert RoleType.SWE.value == "swe"
        assert RoleType.DATA_SCIENCE.value == "data_science"

    def test_user_profile_defaults(self) -> None:
        p = UserProfile()
        assert p.skills == []
        assert p.remote_only is False
        assert p.target_comp_min is None


# ---------------------------------------------------------------------------
# profile loader tests
# ---------------------------------------------------------------------------


class TestProfileLoader:
    def test_missing_file_returns_default(self, tmp_path: Path) -> None:
        profile = load_profile(tmp_path / "nonexistent.yml")
        assert isinstance(profile, UserProfile)
        assert profile.skills == []

    def test_valid_profile_loads(self, tmp_path: Path) -> None:
        data = {
            "name": "Jane",
            "skills": ["python", "go"],
            "years_of_experience": 4,
            "remote_only": True,
            "target_comp_min": 130000,
        }
        f = tmp_path / "profile.yml"
        f.write_text(yaml.dump(data), encoding="utf-8")
        profile = load_profile(f)
        assert profile.name == "Jane"
        assert "python" in profile.skills
        assert profile.remote_only is True
        assert profile.target_comp_min == 130000

    def test_malformed_yaml_returns_default(self, tmp_path: Path) -> None:
        f = tmp_path / "bad.yml"
        f.write_text("}{invalid yaml{{", encoding="utf-8")
        profile = load_profile(f)
        assert isinstance(profile, UserProfile)

    def test_non_mapping_yaml_returns_default(self, tmp_path: Path) -> None:
        f = tmp_path / "list.yml"
        f.write_text("- item1\n- item2\n", encoding="utf-8")
        profile = load_profile(f)
        assert isinstance(profile, UserProfile)

    def test_invalid_schema_returns_default(self, tmp_path: Path) -> None:
        f = tmp_path / "invalid_schema.yml"
        f.write_text("years_of_experience: not_a_number\n", encoding="utf-8")
        profile = load_profile(f)
        assert isinstance(profile, UserProfile)


# ---------------------------------------------------------------------------
# routing node tests
# ---------------------------------------------------------------------------


class TestRoutingNode:
    def test_swe_classification(self) -> None:
        state = run_routing(GraphState(raw_jd=SWE_JD))
        assert state.jd_fields.role_type == RoleType.SWE

    def test_data_science_classification(self) -> None:
        state = run_routing(GraphState(raw_jd=DS_JD))
        assert state.jd_fields.role_type == RoleType.DATA_SCIENCE

    def test_devops_classification(self) -> None:
        state = run_routing(GraphState(raw_jd=DEVOPS_JD))
        assert state.jd_fields.role_type == RoleType.DEVOPS

    def test_unknown_defaults_to_other(self) -> None:
        state = run_routing(GraphState(raw_jd="We are hiring a chef."))
        assert state.jd_fields.role_type == RoleType.OTHER

    def test_routing_does_not_clear_existing_fields(self, swe_state: GraphState) -> None:
        # routing should only write role_type, leaving other fields intact
        after = run_routing(swe_state)
        assert after.profile == swe_state.profile


# ---------------------------------------------------------------------------
# extracting node tests
# ---------------------------------------------------------------------------


class TestExtractingNode:
    def test_extracts_comp_range(self) -> None:
        state = run_routing(GraphState(raw_jd=SWE_JD))
        state = run_extracting(state)
        assert state.jd_fields.comp_low == 130_000
        assert state.jd_fields.comp_high == 160_000

    def test_extracts_yoe(self) -> None:
        state = run_routing(GraphState(raw_jd=SWE_JD))
        state = run_extracting(state)
        assert state.jd_fields.min_yoe == 5

    def test_extracts_remote_true(self) -> None:
        state = run_routing(GraphState(raw_jd=SWE_JD))
        state = run_extracting(state)
        assert state.jd_fields.remote is True

    def test_extracts_remote_false(self) -> None:
        state = run_routing(GraphState(raw_jd=DS_JD))
        state = run_extracting(state)
        assert state.jd_fields.remote is False

    def test_extracts_required_skills(self) -> None:
        state = run_routing(GraphState(raw_jd=SWE_JD))
        state = run_extracting(state)
        skills = [s.lower() for s in state.jd_fields.required_skills]
        assert "python" in skills
        assert "react" in skills

    def test_preserves_role_type_from_routing(self) -> None:
        state = run_routing(GraphState(raw_jd=SWE_JD))
        state = run_extracting(state)
        assert state.jd_fields.role_type == RoleType.SWE


# ---------------------------------------------------------------------------
# scoring node tests
# ---------------------------------------------------------------------------


class TestScoringNode:
    def test_perfect_skill_match_gives_50_skill_pts(self) -> None:
        profile = UserProfile(skills=["python", "react", "postgresql", "docker", "aws"])
        state = run_routing(GraphState(raw_jd=SWE_JD, profile=profile))
        state = run_extracting(state)
        state = run_scoring(state)
        skill_pts = sum(1 for g in state.scoring.skill_gaps if g.matched)
        assert skill_pts == len(state.jd_fields.required_skills)

    def test_zero_skill_match(self) -> None:
        profile = UserProfile(skills=["cobol"])
        state = run_routing(GraphState(raw_jd=SWE_JD, profile=profile))
        state = run_extracting(state)
        state = run_scoring(state)
        matched = sum(1 for g in state.scoring.skill_gaps if g.matched)
        assert matched == 0

    def test_score_bounded_0_to_100(self, swe_state: GraphState) -> None:
        state = run_routing(swe_state)
        state = run_extracting(state)
        state = run_scoring(state)
        assert 0 <= state.scoring.match_score <= 100

    def test_remote_mismatch_generates_flag(self) -> None:
        profile = UserProfile(remote_only=True)
        state = run_routing(GraphState(raw_jd=DS_JD, profile=profile))  # on-site JD
        state = run_extracting(state)
        state = run_scoring(state)
        assert any("on-site" in f or "hybrid" in f for f in state.scoring.flags)

    def test_missing_skills_in_flags(self, swe_state: GraphState) -> None:
        state = run_routing(swe_state)
        state = run_extracting(state)
        state = run_scoring(state)
        # swe_profile has python, react, docker but not postgresql or aws
        assert any("missing" in f for f in state.scoring.flags)

    def test_talking_points_generated_for_matches(self, swe_state: GraphState) -> None:
        state = run_routing(swe_state)
        state = run_extracting(state)
        state = run_scoring(state)
        assert len(state.scoring.talking_points) > 0


# ---------------------------------------------------------------------------
# full graph tests
# ---------------------------------------------------------------------------


class TestGraph:
    def test_full_pipeline_runs_without_error(self, swe_state: GraphState) -> None:
        graph = build_graph()
        raw = graph.invoke(swe_state)
        result = GraphState.model_validate(raw)
        assert result.scoring.match_score >= 0

    def test_pipeline_with_blank_profile(self) -> None:
        graph = build_graph()
        raw = graph.invoke(GraphState(raw_jd=SWE_JD))
        result = GraphState.model_validate(raw)
        # blank profile should still produce a valid score (all non-skill signals full credit)
        assert result.scoring.match_score >= 0

    def test_pipeline_result_has_all_fields(self, swe_state: GraphState) -> None:
        graph = build_graph()
        result = GraphState.model_validate(graph.invoke(swe_state))
        assert result.jd_fields.role_type != RoleType.OTHER
        assert isinstance(result.scoring.skill_gaps, list)
        assert isinstance(result.scoring.talking_points, list)


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


class TestCLI:
    def test_analyze_file_rich_output(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner
        from jd_coach.cli.main import app

        jd_file = tmp_path / "job.txt"
        jd_file.write_text(SWE_JD, encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(app, ["analyze", str(jd_file)])
        assert result.exit_code == 0
        assert "jd-coach analysis" in result.output

    def test_analyze_file_json_output(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner
        from jd_coach.cli.main import app

        jd_file = tmp_path / "job.txt"
        jd_file.write_text(SWE_JD, encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(app, ["analyze", str(jd_file), "--json"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert "match_score" in data
        assert "skill_gaps" in data
        assert "talking_points" in data

    def test_analyze_missing_file_exits_1(self) -> None:
        from typer.testing import CliRunner
        from jd_coach.cli.main import app

        runner = CliRunner()
        result = runner.invoke(app, ["analyze", "/nonexistent/job.txt"])
        assert result.exit_code == 1

    def test_analyze_with_custom_profile(self, tmp_path: Path) -> None:
        from typer.testing import CliRunner
        from jd_coach.cli.main import app

        jd_file = tmp_path / "job.txt"
        jd_file.write_text(SWE_JD, encoding="utf-8")

        profile_file = tmp_path / "profile.yml"
        profile_file.write_text(
            yaml.dump({"name": "Test", "skills": ["python", "react"], "years_of_experience": 7}),
            encoding="utf-8",
        )

        runner = CliRunner()
        result = runner.invoke(app, ["analyze", str(jd_file), "--json", "--profile", str(profile_file)])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["match_score"] > 0
