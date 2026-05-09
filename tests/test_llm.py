"""LLM client tests — providers, factory, and LLM-enhanced extraction.

all tests are deterministic and network-free. provider SDK calls are
mocked so openai / anthropic packages are never actually invoked.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from jd_coach.core.models import (
    GraphState,
    JDFields,
    RoleType,
    UserProfile,
)
from jd_coach.core.pipeline.extracting import run_extracting
from jd_coach.core.pipeline.routing import run_routing


# ---------------------------------------------------------------------------
# fake LLM client for node-level tests
# ---------------------------------------------------------------------------


class FakeLLMClient:
    """Minimal LLMClient that returns a canned JDFields response."""

    def __init__(self, response: JDFields) -> None:
        self._response = response
        self.calls: list[tuple[str, type]] = []

    def structured_chat(self, prompt: str, response_model: type) -> JDFields:
        self.calls.append((prompt, response_model))
        return self._response


# ---------------------------------------------------------------------------
# factory tests
# ---------------------------------------------------------------------------


class TestFactory:
    def test_explicit_openai(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        with patch("jd_coach.core.llm.openai.OpenAIClient") as mock_cls:
            from jd_coach.core.llm.factory import create_llm_client
            create_llm_client("openai")
            mock_cls.assert_called_once()

    def test_explicit_anthropic(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        with patch("jd_coach.core.llm.anthropic.AnthropicClient") as mock_cls:
            from jd_coach.core.llm.factory import create_llm_client
            create_llm_client("anthropic")
            mock_cls.assert_called_once()

    def test_auto_detect_openai(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with patch("jd_coach.core.llm.openai.OpenAIClient") as mock_cls:
            from jd_coach.core.llm.factory import create_llm_client
            create_llm_client()
            mock_cls.assert_called_once()

    def test_auto_detect_anthropic(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        with patch("jd_coach.core.llm.anthropic.AnthropicClient") as mock_cls:
            from jd_coach.core.llm.factory import create_llm_client
            create_llm_client()
            mock_cls.assert_called_once()

    def test_auto_detect_no_keys_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        from jd_coach.core.llm.factory import create_llm_client
        with pytest.raises(RuntimeError, match="no LLM provider could be auto-detected"):
            create_llm_client()

    def test_unknown_provider_raises(self) -> None:
        from jd_coach.core.llm.factory import create_llm_client
        with pytest.raises(ValueError, match="unknown LLM provider"):
            create_llm_client("gemini")


# ---------------------------------------------------------------------------
# LLM-enhanced extracting node tests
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


class TestLLMExtractingNode:
    def test_llm_path_is_used_when_client_set(self) -> None:
        """When state.llm is set, the LLM path should be taken."""
        canned = JDFields(
            title="Senior Software Engineer",
            company="Acme Corp",
            role_type=RoleType.SWE,
            required_skills=["Python", "React", "PostgreSQL", "Docker", "AWS"],
            preferred_skills=["TypeScript", "Redis"],
            min_yoe=5,
            remote=True,
            comp_low=130_000,
            comp_high=160_000,
        )
        fake = FakeLLMClient(canned)

        state = GraphState(raw_jd=SWE_JD, llm=fake)
        state = run_routing(state)
        result = run_extracting(state)

        # verify the LLM was actually called
        assert len(fake.calls) == 1
        assert fake.calls[0][1] is JDFields

        # verify the canned response landed in state
        assert result.jd_fields.title == "Senior Software Engineer"
        assert result.jd_fields.company == "Acme Corp"
        assert result.jd_fields.comp_low == 130_000
        assert result.jd_fields.comp_high == 160_000
        assert result.jd_fields.remote is True

    def test_llm_path_preserves_routing_role_type(self) -> None:
        """Role type from routing should override whatever the LLM returns."""
        canned = JDFields(
            title="Data Scientist",
            role_type=RoleType.OTHER,  # LLM returns OTHER
        )
        fake = FakeLLMClient(canned)

        state = GraphState(raw_jd=SWE_JD, llm=fake)
        state = run_routing(state)  # routing sets SWE
        result = run_extracting(state)

        # routing's SWE should win over the LLM's OTHER
        assert result.jd_fields.role_type == RoleType.SWE

    def test_heuristic_fallback_when_no_llm(self) -> None:
        """When state.llm is None, regex/heuristic path should run."""
        state = GraphState(raw_jd=SWE_JD)
        state = run_routing(state)
        result = run_extracting(state)

        # heuristic path still works
        assert result.jd_fields.comp_low == 130_000
        assert result.jd_fields.min_yoe == 5
        assert result.jd_fields.remote is True

    def test_llm_fields_flow_through_scoring(self) -> None:
        """Full pipeline: LLM extraction -> scoring should produce valid output."""
        from jd_coach.core.pipeline.scoring import run_scoring

        canned = JDFields(
            title="Senior Software Engineer",
            company="Acme Corp",
            required_skills=["Python", "React", "PostgreSQL"],
            min_yoe=5,
            remote=True,
            comp_low=130_000,
            comp_high=160_000,
        )
        fake = FakeLLMClient(canned)
        profile = UserProfile(
            name="Test",
            skills=["python", "react"],
            years_of_experience=6,
            remote_only=True,
            target_comp_min=120_000,
        )

        state = GraphState(raw_jd=SWE_JD, profile=profile, llm=fake)
        state = run_routing(state)
        state = run_extracting(state)
        state = run_scoring(state)

        assert 0 <= state.scoring.match_score <= 100
        assert len(state.scoring.skill_gaps) > 0
        assert any("missing" in f for f in state.scoring.flags)

    def test_graph_state_llm_excluded_from_serialization(self) -> None:
        """The llm field should not appear in model_dump output."""
        fake = FakeLLMClient(JDFields())
        state = GraphState(raw_jd="test", llm=fake)
        dumped = state.model_dump()
        assert "llm" not in dumped
