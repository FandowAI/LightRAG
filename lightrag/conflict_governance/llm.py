"""Optional OpenAI-compatible completion for governance writing and debate."""

import asyncio
import os
from weakref import WeakValueDictionary

from lightrag.utils import get_env_value

_LIMITERS = WeakValueDictionary()


def structured_options():
    """Opt in only on a provider that supports direct JSON without reasoning."""
    if get_env_value("KNOWLEDGE_DIRECT_JSON", False, bool):
        return {"extra_body": {"thinking": {"type": "disabled"}}}
    return {}


def _provider_request(retries):
    # The existing adapter owns retry classification, client cleanup and
    # truncated-response handling. OpenAI is optional with both roles off.
    from tenacity import stop_after_attempt

    from lightrag.llm.openai import openai_complete_if_cache

    return openai_complete_if_cache.retry_with(stop=stop_after_attempt(retries + 1))


class GovernanceCompletion:
    def __init__(self):
        self.rewrite = get_env_value("KNOWLEDGE_REWRITE_LLM_ENABLED", False, bool)
        self.debate = get_env_value("KNOWLEDGE_DEBATE_LLM_ENABLED", False, bool)
        if not (self.rewrite or self.debate):
            return

        self.base_url = self._required("BASE_URL")
        self.model = self._required("MODEL")
        self._api_key = self._required("API_KEY")
        self.concurrency = get_env_value("KNOWLEDGE_GOVERNANCE_LLM_MAX_ASYNC", 2, int)
        self.timeout = get_env_value("KNOWLEDGE_GOVERNANCE_LLM_TIMEOUT", 120, int)
        retries = get_env_value("KNOWLEDGE_GOVERNANCE_LLM_MAX_RETRIES", 1, int)
        if self.concurrency < 1 or self.timeout < 1 or retries < 0:
            raise ValueError(
                "Governance LLM concurrency and timeout must be positive and retries nonnegative"
            )
        self._request = _provider_request(retries)

    @staticmethod
    def _required(suffix):
        name = f"KNOWLEDGE_GOVERNANCE_LLM_{suffix}"
        value = os.getenv(name, "").strip()
        if not value:
            raise ValueError(f"{name} is required when the governance model is enabled")
        return value

    async def complete(self, prompt, *, max_tokens=None):
        # Each API worker runs one event loop. Workspaces using the same
        # endpoint on that worker share slots; idle loops are not retained.
        key = (asyncio.get_running_loop(), self.base_url.rstrip("/"), self.concurrency)
        slots = _LIMITERS.get(key)
        if slots is None:
            slots = _LIMITERS[key] = asyncio.Semaphore(self.concurrency)
        async with slots:
            return await self._request(
                self.model,
                prompt,
                base_url=self.base_url,
                api_key=self._api_key,
                timeout=self.timeout,
                stream=False,
                **(structured_options() if max_tokens is not None else {}),
                **({"max_tokens": max_tokens} if max_tokens is not None else {}),
            )
