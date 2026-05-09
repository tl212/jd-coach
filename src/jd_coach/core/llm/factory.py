"""Factory for creating LLM client instances.

resolves the provider from an explicit name or by auto-detecting which
API key is present in the environment. keeps the CLI and pipeline code
decoupled from any specific provider import.
"""

from __future__ import annotations

import os

from jd_coach.core.llm.base import LLMClient


def create_llm_client(
    provider: str | None = None,
    **kwargs: object,
) -> LLMClient:
    """Return an LLMClient for the requested (or auto-detected) provider.

    provider values: ``"openai"``, ``"anthropic"``, ``"auto"`` (default
    when *provider* is ``None``).

    auto-detect order: OPENAI_API_KEY → ANTHROPIC_API_KEY.

    raises ``RuntimeError`` if no provider can be resolved.
    """
    resolved = provider or "auto"

    if resolved == "auto":
        if os.environ.get("OPENAI_API_KEY"):
            resolved = "openai"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            resolved = "anthropic"
        else:
            raise RuntimeError(
                "no LLM provider could be auto-detected. "
                "set OPENAI_API_KEY or ANTHROPIC_API_KEY, "
                "or pass --provider explicitly."
            )

    if resolved == "openai":
        from jd_coach.core.llm.openai import OpenAIClient
        return OpenAIClient(**kwargs)

    if resolved == "anthropic":
        from jd_coach.core.llm.anthropic import AnthropicClient
        return AnthropicClient(**kwargs)

    raise ValueError(f"unknown LLM provider: {resolved!r}")
