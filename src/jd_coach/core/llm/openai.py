"""OpenAI implementation of LLMClient.

wraps the openai SDK with instructor to return Pydantic models directly
from chat completion calls. requires the ``llm`` optional dependency group
(``pip install jd-coach[llm]``) and ``OPENAI_API_KEY`` in the environment.
"""

from __future__ import annotations

from typing import TypeVar

import instructor
from openai import OpenAI
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# default model — cheap, fast, good enough for structured extraction
DEFAULT_MODEL = "gpt-4o-mini"


class OpenAIClient:
    """LLMClient backed by the OpenAI API."""

    def __init__(self, model: str = DEFAULT_MODEL, **kwargs: object) -> None:
        # instructor patches the client so .chat.completions.create accepts
        # response_model and returns a validated Pydantic instance
        self._client = instructor.from_openai(OpenAI(**kwargs))
        self._model = model

    def structured_chat(
        self,
        prompt: str,
        response_model: type[T],
    ) -> T:
        """Run a chat completion and return a validated Pydantic instance."""
        return self._client.chat.completions.create(
            model=self._model,
            response_model=response_model,
            messages=[{"role": "user", "content": prompt}],
        )
