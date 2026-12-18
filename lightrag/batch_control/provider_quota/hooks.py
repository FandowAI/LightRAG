"""Admit each provider attempt and retain its slot until the response is closed."""

import asyncio
import json
import time
from contextlib import nullcontext
from contextvars import ContextVar
from weakref import WeakValueDictionary

if __package__:
    from .core import QuotaError, QuotaStore, embedding_backend, endpoint, is_embedding
else:
    from core import QuotaError, QuotaStore, embedding_backend, endpoint, is_embedding

TASK = ContextVar("provider_admission_task", default=None)


def httpx_spec():
    import httpx

    return getattr(httpx.AsyncClient._send_single_request, "_provider_admission", None)


class Usage:
    def __init__(self, streaming=False):
        self.streaming, self.buffer, self.tokens, self.overflow = (
            streaming,
            b"",
            None,
            False,
        )

    def document(self, value):
        usage = value.get("usage") if isinstance(value, dict) else None
        if not isinstance(usage, dict):
            return
        total = usage.get("total_tokens")
        if total is None:
            prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
            completion = usage.get("completion_tokens", usage.get("output_tokens", 0))
            if (
                type(prompt) is int
                and type(completion) is int
                and prompt >= 0
                and completion >= 0
            ):
                total = prompt + completion
        if type(total) is int and total >= 0:
            self.tokens = total

    def feed(self, chunk):
        if self.overflow and not self.streaming:
            return
        self.buffer += chunk
        if self.streaming:
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                if line.startswith(b"data:"):
                    try:
                        self.document(json.loads(line[5:].strip()))
                    except (ValueError, UnicodeError):
                        pass
        if len(self.buffer) > 1024 * 1024:
            self.buffer, self.overflow = b"", True

    def finish(self):
        if not self.streaming and not self.overflow:
            try:
                self.document(json.loads(self.buffer))
            except (ValueError, UnicodeError):
                pass
        return self.tokens


class Admission:
    def __init__(self, spec):
        self.spec = spec
        self.store = QuotaStore(spec["registry"])
        settings = self.store.ready()
        self.endpoints = {endpoint(value) for value in spec["endpoints"]}
        self.short_windows = {
            url
            for url in self.endpoints
            if settings["endpoints"]
            .get(url, settings["defaults"])
            .get("tokens_per_6_seconds")
        }
        self.embedding_backends = {embedding_backend(url) for url in self.endpoints}
        self.embedding_only = spec.get("embedding_only", False)

    def owns(self, url):
        if is_embedding(url):
            return embedding_backend(url) in self.embedding_backends
        if self.embedding_only:
            return False
        return endpoint(url) in self.endpoints

    def prepare(self, url, headers, content):
        known = self.owns(url)
        if self.embedding_only and not known:
            return None
        try:
            payload = json.loads(content)
        except (ValueError, UnicodeError, TypeError):
            if known:
                raise QuotaError(
                    "Shared provider admission requires a JSON model request"
                ) from None
            return None
        if not known:
            if (
                isinstance(payload, dict)
                and "model" in payload
                and any(
                    key in payload
                    for key in ("messages", "input", "prompt", "contents")
                )
            ):
                raise QuotaError(
                    "Model endpoint is outside the owned provider admission routes"
                )
            return None
        if not isinstance(payload, dict):
            raise QuotaError("Model request must be an object")
        policy = self.store.limits(url)
        embedding = is_embedding(url)
        output = 0
        changed = False
        if not embedding:
            limits = [
                payload[key]
                for key in ("max_tokens", "max_completion_tokens", "max_output_tokens")
                if key in payload and payload[key] is not None
            ]
            if any(type(value) is not int or value < 1 for value in limits):
                raise QuotaError("Model output token limits must be positive integers")
            if limits:
                output = max(limits)
            else:
                output = policy.default_output_tokens
                if policy.tokens_per_minute or policy.tokens_per_6_seconds:
                    payload[
                        "max_output_tokens"
                        if str(url).rstrip("/").endswith("/responses")
                        else "max_tokens"
                    ] = output
                    changed = True
            candidates = payload.get("n", 1)
            if type(candidates) is not int or candidates < 1:
                raise QuotaError("Model completion count must be a positive integer")
            output *= candidates
        raw = (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            if changed
            else content
        )
        authentication = (
            headers.get("authorization")
            or headers.get("api-key")
            or headers.get("x-api-key")
            or ""
        )
        if authentication.lower().startswith("bearer "):
            authentication = authentication[7:].strip()
        identity = self.store.enqueue(
            url,
            authentication,
            self.spec["batch_id"],
            TASK.get() or self.spec.get("task_id"),
            len(raw) + 512 + output,
        )
        return identity, raw

    def decision(self, identity):
        row = self.store.poll(identity)
        if row["state"] not in {"queued", "granted"}:
            raise QuotaError(row["reason"] or "Provider admission was cancelled")
        return row["state"] == "granted"

    async def wait_async(self, identity):
        try:
            while not self.decision(identity):
                await asyncio.sleep(0.05)
        except BaseException:
            self.store.finish(identity, reason="Admission ended before sending")
            raise

    def wait(self, identity):
        try:
            while not self.decision(identity):
                time.sleep(0.05)
        except BaseException:
            self.store.finish(identity, reason="Admission ended before sending")
            raise


def rejection(httpx, request, error):
    # Both the SDK and LightRAG's outer retry owner must fail before a replay.
    return httpx.Response(
        429,
        request=request,
        headers={"x-should-retry": "false", "x-lightrag-admission": "rejected"},
        json={
            "error": {
                "code": "budget_exceeded",
                "type": "shared_provider_admission",
                "message": "Local shared provider admission: "
                + str(error)
                + ". No upstream request was sent.",
            }
        },
    )


def install_httpx(spec):
    import httpx

    previous = httpx.AsyncClient._send_single_request
    installed = getattr(previous, "_provider_admission", None)
    if installed is not None:
        if installed != spec:
            raise QuotaError("A process cannot change its provider admission owner")
        return spec
    admission = Admission(spec)
    waiters = WeakValueDictionary()
    # httpx marks Response.is_closed before it awaits the stream close. Keep
    # repairs alive even if that response is discarded or closed a second time.
    repairs = set()

    class Stream(httpx.AsyncByteStream):
        def __init__(self, inner, identity, headers):
            self.inner, self.identity = inner, identity
            self.usage = Usage(
                headers.get("content-type", "").startswith("text/event-stream")
            )
            self.transport_closed = False
            self.ledger_finished = False
            self.closed = False
            self.close_lock = asyncio.Lock()
            self.repairing = False

        async def __aiter__(self):
            async for chunk in self.inner:
                self.usage.feed(chunk)
                yield chunk

        async def _finish(self):
            async with self.close_lock:
                if self.ledger_finished:
                    return
                if not self.transport_closed:
                    await self.inner.aclose()
                    self.transport_closed = True
                await asyncio.to_thread(
                    admission.store.finish, self.identity, tokens=self.usage.finish()
                )
                self.ledger_finished = self.closed = True

        async def _repair(self):
            delay = 0.25
            while not self.closed:
                await asyncio.sleep(delay)
                try:
                    await self._finish()
                except Exception:  # noqa: BLE001 - httpx transports can raise custom close errors
                    # Retain the slot until the transport and the ledger
                    # acknowledge completion. Never replay the provider call.
                    delay = min(30, delay * 2)

        async def aclose(self):
            if self.ledger_finished:
                return
            cancelled = False
            pending = asyncio.create_task(self._finish())
            try:
                while not pending.done():
                    try:
                        await asyncio.shield(pending)
                    except asyncio.CancelledError:
                        cancelled = True
                pending.result()
            except (Exception, asyncio.CancelledError):
                if not self.repairing:
                    self.repairing = True
                    repair = asyncio.create_task(self._repair())
                    repairs.add(repair)
                    repair.add_done_callback(repairs.discard)
                raise
            if cancelled:
                raise asyncio.CancelledError

    async def send(client, request):
        if request.method != "POST":
            return await previous(client, request)
        known = admission.owns(str(request.url))
        if admission.embedding_only and not known:
            return await previous(client, request)
        if not known and "application/json" not in request.headers.get(
            "content-type", ""
        ):
            return await previous(client, request)
        identity = None
        try:
            # Only the head of a burst needs to poll the cross-process ledger.
            # Release this gate before transport so responses remain concurrent.
            gate = nullcontext()
            if known and endpoint(request.url) in admission.short_windows:
                # Usage sees the raw stream, before HTTPX's content decoder.
                request.headers["Accept-Encoding"] = "identity"
                key = (
                    asyncio.get_running_loop(),
                    endpoint(request.url),
                    request.headers.get("authorization")
                    or request.headers.get("api-key")
                    or request.headers.get("x-api-key"),
                )
                gate = waiters.setdefault(key, asyncio.Lock())
            wait_start = time.monotonic()
            async with gate:
                prepared = admission.prepare(
                    str(request.url), request.headers, await request.aread()
                )
                if prepared is not None:
                    identity, raw = prepared
                    await admission.wait_async(identity)
                    request.extensions["provider_wait_ms"] = round(
                        (time.monotonic() - wait_start) * 1000, 2
                    )
            if prepared is None:
                return await previous(client, request)
            if raw != request.content:
                request._content = raw
                request.stream = httpx.ByteStream(raw)
                request.headers["Content-Length"] = str(len(raw))
                request.headers.pop("Transfer-Encoding", None)
            response = await previous(client, request)
            if response.is_closed:
                usage = Usage(
                    response.headers.get("content-type", "").startswith(
                        "text/event-stream"
                    )
                )
                try:
                    usage.feed(response.content)
                except httpx.ResponseNotRead:
                    pass
                admission.store.finish(identity, tokens=usage.finish())
                return response
            response.stream = Stream(response.stream, identity, response.headers)
            return response
        except QuotaError as exc:
            if identity:
                admission.store.finish(
                    identity, reason="Local provider admission rejected"
                )
            return rejection(httpx, request, exc)
        except BaseException:
            if identity:
                admission.store.finish(
                    identity, reason="Transport outcome unknown; reservation retained"
                )
            raise

    send._provider_admission = spec
    httpx.AsyncClient._send_single_request = send
    return spec


def install_requests(spec):
    import requests

    previous = requests.Session.send
    installed = getattr(previous, "_provider_admission", None)
    if installed is not None:
        if installed != spec:
            raise QuotaError("A process cannot change its provider admission owner")
        return spec
    admission = Admission(spec)

    def send(session, request, **kwargs):
        if request.method != "POST":
            return previous(session, request, **kwargs)
        known = admission.owns(request.url)
        if not known and "application/json" not in request.headers.get(
            "content-type", ""
        ):
            return previous(session, request, **kwargs)
        content = (
            request.body.encode() if isinstance(request.body, str) else request.body
        )
        prepared = admission.prepare(request.url, request.headers, content)
        if prepared is None:
            return previous(session, request, **kwargs)
        identity, raw = prepared
        try:
            if kwargs.get("stream"):
                raise QuotaError(
                    "The workflow adapter requires non-streaming responses"
                )
            admission.wait(identity)
            request.body = raw
            request.headers["Content-Length"] = str(len(raw))
            request.headers.pop("Transfer-Encoding", None)
            follow = kwargs.pop("allow_redirects", True)
            response = previous(session, request, allow_redirects=False, **kwargs)
            usage = Usage()
            usage.feed(response.content)
            admission.store.finish(identity, tokens=usage.finish())
            if follow:
                history = list(session.resolve_redirects(response, request, **kwargs))
                if history:
                    history.insert(0, response)
                    response = history.pop()
                    response.history = history
            return response
        except BaseException:
            admission.store.finish(
                identity, reason="Transport outcome unknown; reservation retained"
            )
            raise

    send._provider_admission = spec
    requests.Session.send = send
    return spec
