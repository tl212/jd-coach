"""Provider-agnostic LLM client protocol.

Concrete implementations (e.g. OpenAI, Anthropic, local models) live in
sibling modules and are deferred until v0.0.2 so the provider choice does
not block scaffolding.
"""

from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    """Minimal interface every LLM provider implementation must satisfy."""

    def structured_chat(
        self,
        prompt: str,
        response_model: type[T],
    ) -> T:
        """Run a chat completion that returns a Pydantic-typed response."""
        ...
