"""Optional OpenAI-compatible completion for governance writing and debate."""

import asyncio
import os
import time
from weakref import WeakValueDictionary

from lightrag.utils import get_env_value, logger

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


class _BailianSlots:
    """Bound one worker's load; durable per-attempt limits live in provider admission."""

    def __init__(self, maximum):
        self.maximum = maximum
        self.limit = min(64, maximum)
        self.active = self.successes = 0
        self.condition = asyncio.Condition()
        self.cooldown = 0.0

    async def __aenter__(self):
        async with self.condition:
            await self.condition.wait_for(lambda: self.active < self.limit)
            self.active += 1

    async def __aexit__(self, exc_type, exc, tb):
        async with self.condition:
            self.active -= 1
            if exc_type is None and time.monotonic() >= self.cooldown:
                self.successes += 1
                if self.successes >= self.limit:
                    self.successes = 0
                    self.limit = min(self.maximum, self.limit + 8)
            self.condition.notify_all()

    async def before_attempt(self, state):
        while self.cooldown > time.monotonic():
            await asyncio.sleep(self.cooldown - time.monotonic())

    def retry_wait(self, state):
        delay = min(60, 6 * 2 ** (state.attempt_number - 1))
        error = state.outcome.exception()
        if getattr(error, "status_code", None) == 429:
            retry_after = error.response.headers.get("retry-after", "")
            if retry_after.isdecimal():
                delay = max(delay, int(retry_after))
            now = time.monotonic()
            if now >= self.cooldown:
                self.limit = max(1, self.limit // 2)
                self.successes = 0
                logger.warning(
                    "Bailian throttle: concurrency=%d delay=%ds", self.limit, delay
                )
            self.cooldown = max(self.cooldown, now + delay)
        return delay


class GovernanceCompletion:
    def __init__(self):
        self.bailian = get_env_value("KNOWLEDGE_BAILIAN_GOVERNANCE", False, bool)
        self.paused = get_env_value("KNOWLEDGE_BAILIAN_PAUSED", False, bool)
        self.rewrite = get_env_value("KNOWLEDGE_REWRITE_LLM_ENABLED", False, bool)
        self.debate = get_env_value("KNOWLEDGE_DEBATE_LLM_ENABLED", False, bool)
        if self.paused:
            if not self.bailian:
                raise ValueError("Cannot pause an unconfigured Bailian route")
            self.concurrency = 0
            return
        if not (self.rewrite or self.debate or self.bailian):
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
        if self.bailian:
            self._slots = _BailianSlots(self.concurrency)
            self._request = self._request.retry_with(
                before=self._slots.before_attempt, wait=self._slots.retry_wait
            )
            logger.info(
                "Bailian governance model=%s initial=%d maximum=%d timeout=%d retries=%d",
                self.model,
                self._slots.limit,
                self.concurrency,
                self.timeout,
                retries,
            )

    @staticmethod
    def _required(suffix):
        name = f"KNOWLEDGE_GOVERNANCE_LLM_{suffix}"
        value = os.getenv(name, "").strip()
        if not value:
            raise ValueError(f"{name} is required when the governance model is enabled")
        return value

    async def complete(self, prompt, *, max_tokens=None):
        if self.paused:
            raise RuntimeError("Bailian governance is paused")
        # Each API worker runs one event loop. Workspaces using the same
        # endpoint on that worker share slots; idle loops are not retained.
        if self.bailian:
            slots = self._slots
            options = {"extra_body": {"enable_thinking": False}}
        else:
            key = (
                asyncio.get_running_loop(),
                self.base_url.rstrip("/"),
                self.concurrency,
            )
            slots = _LIMITERS.get(key)
            if slots is None:
                slots = _LIMITERS[key] = asyncio.Semaphore(self.concurrency)
            options = structured_options() if max_tokens is not None else {}
        async with slots:
            return await self._request(
                self.model,
                prompt,
                base_url=self.base_url,
                api_key=self._api_key,
                timeout=self.timeout,
                stream=False,
                **options,
                **({"max_tokens": max_tokens} if max_tokens is not None else {}),
            )
