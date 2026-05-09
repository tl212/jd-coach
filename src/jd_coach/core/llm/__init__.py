"""Provider-agnostic LLM client interface."""

from jd_coach.core.llm.base import LLMClient
from jd_coach.core.llm.factory import create_llm_client

__all__ = ["LLMClient", "create_llm_client"]
