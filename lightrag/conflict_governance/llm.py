"""Optional OpenAI-compatible completion for governance writing and debate."""

import asyncio
import os
import re
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar
from weakref import WeakValueDictionary

from lightrag.utils import get_env_value, logger

_LIMITERS = WeakValueDictionary()
_thinking = ContextVar("governance_thinking", default=False)


class _OutputLimit(ValueError):
    pass


def complex_topic(title, rows):
    if re.search(
        r"冲突|矛盾|争议|版本|新旧|沿革|变更|生效|废止|最终决|执行口径|先后", title
    ):
        return True
    if len({r["subject"] for r in rows if r.get("subject")}) > 1:
        return True
    if len(rows) >= 8 and len({r.get("file_path") for r in rows}) > 1:
        return True
    values = {str(r.get("value") or r.get("quote") or "") for r in rows}
    numbers = {tuple(re.findall(r"\d+(?:\.\d+)?%?", v)) for v in values}
    return len(numbers - {()}) > 1 or (
        len(values) > 1
        and any(re.search(r"禁止|不得|取消|不再|无须|无需|未通过", v) for v in values)
    )


class LocalSlots:
    """One admission controller shared by the private batch's governance roles."""

    def __init__(self):
        self.condition = asyncio.Condition()
        self.active = [0, 0]
        self.limit = 96
        self.successes = 0
        self.next_raise = 0

    @asynccontextmanager
    async def reserve(self, thinking):
        async with self.condition:
            await self.condition.wait_for(
                lambda: (
                    sum(self.active) < self.limit
                    and self.active[thinking]
                    < (
                        min(64, self.limit - 64)
                        if thinking
                        else min(96, self.limit - 32)
                    )
                )
            )
            self.active[thinking] += 1
        try:
            yield
        finally:
            async with self.condition:
                self.active[thinking] -= 1
                self.condition.notify_all()

    def observe(self, success):
        now = time.monotonic()
        if not success:
            self.limit = max(72, int(self.limit * 0.75))
            self.next_raise = now + 60
            self.successes = 0
        elif now >= self.next_raise and self.limit < 128:
            self.successes += 1
            if self.successes >= self.limit:
                self.limit = min(128, self.limit + 8)
                self.successes = 0
                self.next_raise = now + 30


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
        self.local = get_env_value("KNOWLEDGE_LOCAL_GOVERNANCE", False, bool)
        self.bailian = get_env_value("KNOWLEDGE_BAILIAN_GOVERNANCE", False, bool)
        self.paused = get_env_value("KNOWLEDGE_BAILIAN_PAUSED", False, bool)
        local_paused = get_env_value("KNOWLEDGE_LOCAL_PAUSED", False, bool)
        if local_paused and not self.local:
            raise ValueError("Cannot pause an unconfigured local route")
        self.rewrite = get_env_value("KNOWLEDGE_REWRITE_LLM_ENABLED", False, bool)
        self.debate = get_env_value("KNOWLEDGE_DEBATE_LLM_ENABLED", False, bool)
        if self.local:
            if self.bailian or self.paused:
                raise ValueError("Conflicting governance routes")
            self.rewrite = self.debate = True
            if local_paused:
                self.paused = True
                self.concurrency = 0
                return
            self.concurrency = 128
            self._slots = LocalSlots()
            self._request = self._local_request
            logger.info("Local hybrid governance ready: 29733, initial=96 maximum=128")
            return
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

    @property
    def dedicated(self):
        return self.local or self.bailian

    async def validated(self, operation, *, thinking=False):
        """Upgrade a pure generation operation once, before persistence."""
        if not self.local:
            return await operation()
        token = _thinking.set(thinking)
        try:
            try:
                return await operation()
            except ValueError as exc:
                from .incremental_writer import PromptBudgetExceeded

                if thinking or isinstance(exc, PromptBudgetExceeded):
                    raise
                logger.info("Local governance validation retry with thinking")
                _thinking.set(True)
                return await operation()
        finally:
            _thinking.reset(token)

    async def _local_request(self, prompt, *, thinking, max_tokens, timeout):
        import httpx

        payload = dict(
            model="qwen38-flash-next-29733",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6,
            top_p=0.95,
            max_tokens=max_tokens,
            chat_template_kwargs={"enable_thinking": thinking},
        )
        async with httpx.AsyncClient(trust_env=False, timeout=timeout) as client:
            for attempt in range(4):
                try:
                    response = await client.post(
                        "http://127.0.0.1:29733/v1/chat/completions",
                        json=payload,
                        headers={"Authorization": "Bearer EMPTY"},
                    )
                    response.raise_for_status()
                    break
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    if (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code < 500
                        and exc.response.status_code != 429
                    ):
                        raise
                    self._slots.observe(False)
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2**attempt)
        obj = response.json()
        choice = obj["choices"][0]
        logger.info(
            "Local governance thinking=%s limit=%d finish=%s tokens=%s",
            thinking,
            self._slots.limit,
            choice["finish_reason"],
            obj.get("usage", {}).get("completion_tokens"),
        )
        self._slots.observe(True)
        text = choice["message"].get("content")
        if choice["finish_reason"] == "length":
            raise _OutputLimit("Local governance token limit reached")
        if (
            choice["finish_reason"] != "stop"
            or not text
            or "<think>" in text
            or "</think>" in text
        ):
            raise ValueError("Incomplete local governance response")
        return text

    async def complete(self, prompt, *, max_tokens=None, thinking=False):
        if self.paused:
            raise RuntimeError("Dedicated governance is paused")
        if self.local:
            thinking = thinking or _thinking.get()
            async with self._slots.reserve(thinking):
                options = dict(
                    thinking=thinking,
                    max_tokens=8192 if thinking else 4096,
                    timeout=300 if thinking else 180,
                )
                try:
                    return await self._request(prompt, **options)
                except _OutputLimit:
                    if not thinking:
                        raise
                    return await self._request(
                        "上次输出超长。请精简分析，保持全部证据和规定结构，直接给出紧凑的完整 JSON。\n"
                        + prompt,
                        **options,
                    )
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
