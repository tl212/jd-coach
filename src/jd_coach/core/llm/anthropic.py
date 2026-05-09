"""Anthropic implementation of LLMClient.

wraps the anthropic SDK with instructor to return Pydantic models directly
from message calls. requires the ``llm`` optional dependency group
(``pip install jd-coach[llm]``) and ``ANTHROPIC_API_KEY`` in the environment.
"""

from __future__ import annotations

from typing import TypeVar

import instructor
from anthropic import Anthropic
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# default model — balanced cost / quality for structured extraction
DEFAULT_MODEL = "claude-sonnet-4-20250514"


class AnthropicClient:
    """LLMClient backed by the Anthropic API."""

    def __init__(self, model: str = DEFAULT_MODEL, **kwargs: object) -> None:
        self._client = instructor.from_anthropic(Anthropic(**kwargs))
        self._model = model

    def structured_chat(
        self,
        prompt: str,
        response_model: type[T],
    ) -> T:
        """Run a message call and return a validated Pydantic instance."""
        return self._client.messages.create(
            model=self._model,
            response_model=response_model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
