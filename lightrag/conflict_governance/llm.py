"""Optional OpenAI-compatible completion for governance writing and debate."""

import asyncio
import json
import os
import re
import time
from collections import Counter
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from functools import wraps
from weakref import WeakValueDictionary

from lightrag.utils import get_env_value, logger

_LIMITERS = WeakValueDictionary()
LOCAL_BASE = "http://127.0.0.1:29733/v1"
LOCAL_MODEL = "qwen38-flash-next-29733"
PROBE_INTERVAL = 300
_thinking = ContextVar("governance_thinking", default=False)
_stage = ContextVar("governance_stage", default="rewrite")
stage_metrics = ContextVar("governance_stage_metrics", default=None)


@contextmanager
def _metric(kind, **fields):
    start = time.monotonic()
    error = None
    try:
        yield fields
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        logger.info(
            "GovernancePerf %s",
            json.dumps(
                dict(
                    ts=time.time(),
                    stage=_stage.get(),
                    kind=kind,
                    elapsed_ms=round((time.monotonic() - start) * 1000, 2),
                    error=error,
                    **fields,
                ),
                separators=(",", ":"),
            ),
        )


@contextmanager
def stage(name):
    token = _stage.set(name)
    try:
        with _metric(
            "stage",
            ledger_calls=0,
            ledger_wait_ms=0,
            ledger_work_ms=0,
            ledger_errors=Counter(),
        ) as fields:
            previous = stage_metrics.set(fields)
            try:
                yield fields
            finally:
                stage_metrics.reset(previous)
    finally:
        _stage.reset(token)


def measured(name):
    def decorate(fn):
        @wraps(fn)
        async def wrapped(*args, **kwargs):
            if not get_env_value("KNOWLEDGE_LOCAL_GOVERNANCE", False, bool):
                return await fn(*args, **kwargs)
            with stage(name) as fields:
                result = await fn(*args, **kwargs)
                if isinstance(result, bool):
                    fields["result"] = result
                return result

        return wrapped

    return decorate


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

    weights = {"claims": 16, "discovery": 24, "rewrite": 88}

    def __init__(self):
        self.active = [0, 0]
        self.by_stage = Counter()
        self.waiting = {}
        self.limit = 96
        self.successes = 0
        self.next_raise = 0

    def _dispatch(self):
        # One event loop; no await between choosing a waiter and booking its slot.
        # FIFO for ties. An idle stage never holds capacity away from other work.
        while self.waiting and sum(self.active) < self.limit:
            eligible = (
                future
                for future, (_, mode) in self.waiting.items()
                if not future.done() and self.active[mode] < (64 if mode else 96)
            )

            def load(future):
                lane, mode = self.waiting[future]
                return (
                    self.by_stage[lane] / self.weights[lane],
                    self.active[mode] / (32 if mode else 64),
                )

            future = min(eligible, key=load, default=None)
            if future is None:
                return
            lane, mode = self.waiting.pop(future)
            self.active[mode] += 1
            self.by_stage[lane] += 1
            future.set_result(None)

    @asynccontextmanager
    async def reserve(self, thinking, stage="rewrite"):
        lane = stage if stage in self.weights else "rewrite"
        future = asyncio.get_running_loop().create_future()
        self.waiting[future] = (lane, thinking)
        self._dispatch()
        try:
            await future
            yield
        finally:
            if self.waiting.pop(future, None) is None:
                self.active[thinking] -= 1
                self.by_stage[lane] -= 1
            self._dispatch()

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


async def probe_local():
    """Verify the serving contract without depending on the checkpoint path."""
    import httpx

    async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
        models = await client.get(LOCAL_BASE + "/models")
        models.raise_for_status()
        if not any(m["id"] == LOCAL_MODEL for m in models.json()["data"]):
            raise ValueError("Local alias unavailable")
        response = await client.post(
            LOCAL_BASE + "/chat/completions",
            headers={"Authorization": "Bearer EMPTY"},
            json={
                "model": LOCAL_MODEL,
                "messages": [{"role": "user", "content": "Reply only OK"}],
                "temperature": 0,
                "max_tokens": 12,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if (
            choice["finish_reason"] != "stop"
            or str(choice["message"]["content"]).strip() != "OK"
        ):
            raise ValueError("Local inference check failed")


class GovernanceCompletion:
    def __init__(self):
        self.local = get_env_value("KNOWLEDGE_LOCAL_GOVERNANCE", False, bool)
        self.bailian = get_env_value("KNOWLEDGE_BAILIAN_GOVERNANCE", False, bool)
        self.tokenhub = get_env_value("KNOWLEDGE_POST_IMPORT_TOKENHUB", False, bool)
        self.paused = get_env_value("KNOWLEDGE_BAILIAN_PAUSED", False, bool)
        local_paused = get_env_value("KNOWLEDGE_LOCAL_PAUSED", False, bool)
        if local_paused and not self.local:
            raise ValueError("Cannot pause an unconfigured local route")
        self.rewrite = get_env_value("KNOWLEDGE_REWRITE_LLM_ENABLED", False, bool)
        self.debate = get_env_value("KNOWLEDGE_DEBATE_LLM_ENABLED", False, bool)
        if self.tokenhub and (self.local or self.bailian or not self.rewrite):
            raise ValueError("Invalid post-import TokenHub governance route")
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
            self._probe_lock = asyncio.Lock()
            self._available = False
            self._epoch = 0
            self._health_until = 0.0
            self._retry_at = 0.0
            self._last_outage = -1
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
        return self.local or self.bailian or self.tokenhub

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
                with _metric("upgrade", reason=type(exc).__name__):
                    pass
                _thinking.set(True)
                return await operation()
        finally:
            _thinking.reset(token)

    async def wait_ready(self):
        """One cancellable probe loop shared by all background consumers."""
        if not self.local or self.paused or self._available:
            return
        import httpx

        async with self._probe_lock:
            while not self._available:
                delay = self._retry_at - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                try:
                    async with self._slots.reserve(False):
                        await asyncio.wait_for(probe_local(), 45)
                except (
                    httpx.HTTPError,
                    asyncio.TimeoutError,
                    ValueError,
                    KeyError,
                    IndexError,
                    TypeError,
                ) as exc:
                    self._last_outage = self._epoch
                    self._retry_at = time.monotonic() + PROBE_INTERVAL
                    logger.warning(
                        "Local governance waiting on 29733 (%s); retry in %ss",
                        type(exc).__name__,
                        PROBE_INTERVAL,
                    )
                else:
                    self._epoch += 1
                    self._available = True
                    logger.info(
                        "Local governance inference verified; resuming on 29733"
                    )

    async def _check_failure(self, client, epoch, exc):
        """A slow generation alone is not evidence that the service went away."""
        import httpx

        status = (
            exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        )
        async with self._probe_lock:
            if epoch != self._epoch or not self._available:
                return
            # Coalesce bursts of slow requests, but never mask a refused
            # connection or a missing endpoint with a previous health result.
            hard_failure = isinstance(exc, httpx.ConnectError) or status in (
                404,
                502,
                503,
            )
            if not hard_failure and time.monotonic() < self._health_until:
                return
            self._slots.observe(False)
            if not hard_failure:
                self._health_until = time.monotonic() + 10
                if status == 429:
                    return
                try:
                    health = await client.get(
                        "http://127.0.0.1:29733/health", timeout=5
                    )
                    health.raise_for_status()
                except httpx.HTTPError:
                    pass
                else:
                    return
            self._available = False
            self._health_until = 0.0
            logger.warning(
                "Local governance checking 29733 after %s", type(exc).__name__
            )

    async def _local_request(self, prompt, *, thinking, max_tokens, timeout):
        import httpx

        payload = dict(
            model=LOCAL_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6,
            top_p=0.95,
            max_tokens=max_tokens,
            chat_template_kwargs={"enable_thinking": thinking},
        )
        async with httpx.AsyncClient(trust_env=False, timeout=timeout) as client:
            attempt = 0
            while True:
                await self.wait_ready()
                try:
                    start = time.monotonic()
                    async with self._slots.reserve(thinking, _stage.get()):
                        if not self._available:
                            continue
                        epoch = self._epoch
                        with _metric(
                            "call",
                            thinking=thinking,
                            attempt=attempt + 1,
                            wait_ms=round((time.monotonic() - start) * 1000, 2),
                            active=sum(self._slots.active),
                            limit=self._slots.limit,
                            waiting=len(self._slots.waiting),
                        ) as stats:
                            response = await client.post(
                                LOCAL_BASE + "/chat/completions",
                                json=payload,
                                headers={"Authorization": "Bearer EMPTY"},
                            )
                            stats["admission_ms"] = response.request.extensions.get(
                                "provider_wait_ms"
                            )
                            stats["status"] = response.status_code
                            response.raise_for_status()
                            self._slots.observe(True)
                            return self._local_content(response.json(), stats)
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    if (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code < 500
                        and exc.response.status_code not in (404, 429)
                    ):
                        raise
                    await self._check_failure(client, epoch, exc)
                    await self.wait_ready()
                    if epoch <= self._last_outage:
                        # Downtime must not consume the job's retry budget.
                        continue
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2**attempt)
                    attempt += 1

    def _local_content(self, obj, stats):
        usage = obj.get("usage") or {}
        stats.update(
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
        choice = obj["choices"][0]
        stats["finish"] = choice["finish_reason"]
        logger.info(
            "Local governance thinking=%s limit=%d finish=%s tokens=%s",
            stats["thinking"],
            self._slots.limit,
            choice["finish_reason"],
            usage.get("completion_tokens"),
        )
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
            with _metric("completion", thinking=thinking):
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
