"""Exact, optional worker-local acceleration backed by a disposable Redis socket."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from time import monotonic

import numpy as np

from lightrag.constants import DEFAULT_QUERY_PRIORITY, DEFAULT_PROCESSING_PRIORITY
from lightrag.utils import logger


def install_cache(rag, settings: dict) -> None:
    from redis.asyncio import Redis
    from redis.asyncio.retry import Retry
    from redis.backoff import NoBackoff

    client = Redis(
        unix_socket_path=settings["socket"],
        socket_connect_timeout=0.25,
        socket_timeout=0.5,
        retry=Retry(NoBackoff(), 0),
        protocol=2,
    )
    space = [settings["batch"], settings["revision"], settings["space"]]
    EmbeddingCache(rag, client, space).install()


class EmbeddingCache:
    """Wrap the worker's existing queue. Only misses consume inference slots."""

    def __init__(self, rag, client, space):
        self.rag = rag
        self.client = client
        self.embed = rag.embedding_func
        self.provider = self.embed.func
        self.batch_size = rag.embedding_batch_num
        self.dim = self.embed.embedding_dim
        self.scope = [
            space,
            rag.workspace,
            self.embed.model_name,
            self.dim,
            self.embed.max_token_size,
            self.embed.supports_asymmetric,
        ]
        self.inflight: dict[bytes, tuple[asyncio.Task, int]] = {}
        self.local = ContextVar("merge_vectors", default=None)
        self.preparations = asyncio.Semaphore(max(1, rag.embedding_func_max_async - 1))
        self.stats = Counter()
        self.retry_at = 0.0

    def install(self) -> None:
        # The server creates one private EmbeddingFunc shared by its chunker
        # and four Milvus adapters. Preserve queue introspection and shutdown.
        @wraps(self.provider)
        async def cached(texts, *args, **kwargs):
            if args or not isinstance(texts, (tuple, list)) or not texts:
                return await self.provider(texts, *args, **kwargs)
            return await self.lookup(texts, kwargs)

        async def shutdown(*args, **kwargs):
            try:
                await self.provider.shutdown(*args, **kwargs)
            finally:
                await self.client.aclose()

        cached.shutdown = shutdown
        self.embed.func = cached

        @wraps(cached)
        async def indexed(*args, **kwargs):
            # Commit outstanding writes before starting more semantic chunks.
            if self.local.get() is None:
                kwargs.setdefault("_priority", DEFAULT_PROCESSING_PRIORITY - 2)
            return await cached(*args, **kwargs)

        for storage in (
            self.rag.entities_vdb,
            self.rag.relationships_vdb,
            self.rag.chunks_vdb,
        ):
            storage.embedding_func = replace(self.embed, func=indexed)
        self.rag.entity_merge.vector_cache = self
        logger.info(
            "Embedding cache enabled workspace=%s dim=%s asymmetric=%s",
            self.rag.workspace,
            self.dim,
            self.embed.supports_asymmetric,
        )

    @contextmanager
    def pin(self):
        """Keep a merge's vectors usable through publication, even after eviction."""
        pinned = {}
        token = self.local.set(pinned)
        try:
            yield
        finally:
            self.local.reset(token)
            pinned.clear()
            logger.info("Embedding cache totals %s", dict(self.stats))

    async def prepare(self, names: set[str], check_cancel=None) -> None:
        contexts = (
            ("document", "query") if self.embed.supports_asymmetric else ("document",)
        )
        ordered = sorted(names)
        async with self.preparations:
            if check_cancel:
                await check_cancel()
            for context in contexts:
                # Compact misses across type boundaries and across partially
                # cached batches. lookup still bounds each remote call.
                window = 4 * self.batch_size
                for start in range(0, len(ordered), window):
                    await self.embed(
                        ordered[start : start + window],
                        context=context,
                        _priority=DEFAULT_PROCESSING_PRIORITY - 1,
                    )
                    if check_cancel:
                        await check_cancel()

    def unavailable(self, error: Exception) -> None:
        self.stats["redis_errors"] += 1
        if monotonic() >= self.retry_at:
            logger.warning("Embedding cache bypass for 10s: %s", type(error).__name__)
            self.retry_at = monotonic() + 10

    async def read(self, keys: list[bytes]) -> dict:
        if not keys or monotonic() < self.retry_at:
            return {}
        try:
            values = await self.client.mget(keys)
        except Exception as error:
            self.unavailable(error)
            return {}
        hits = {}
        for key, value in zip(keys, values, strict=True):
            if not isinstance(value, bytes) or len(value) != self.dim * 4:
                continue
            vector = np.frombuffer(value, dtype="<f4")
            if np.isfinite(vector).all():
                hits[key] = vector
        self.stats["redis_hits"] += len(hits)
        return hits

    async def compute(self, keys, texts, kwargs):
        try:
            self.stats["remote_batches"] += 1
            self.stats["remote_inputs"] += len(keys)
            vectors = np.asarray(await self.provider(texts, **kwargs), dtype="<f4")
            if vectors.shape != (len(keys), self.dim) or not np.isfinite(vectors).all():
                raise ValueError(f"Invalid embedding batch: shape {vectors.shape}")
            if monotonic() >= self.retry_at:
                try:
                    pipe = self.client.pipeline(transaction=False)
                    for key, row in zip(keys, vectors, strict=True):
                        pipe.set(key, row.tobytes(), ex=30 * 86400)
                    await pipe.execute()
                except Exception as error:
                    self.unavailable(error)
            return vectors
        finally:
            for key in keys:
                self.inflight.pop(key, None)

    async def lookup(self, texts, kwargs):
        # EmbeddingFunc already strips context for symmetric providers.
        # Scheduling arguments never alter the model input.
        options = {
            k: v
            for k, v in kwargs.items()
            if k not in ("_priority", "_timeout", "_queue_timeout")
        }
        prefix = json.dumps([self.scope, options], sort_keys=True).encode() + b"\0"
        keys = [
            b"lr:v1:" + hashlib.blake2b(prefix + text.encode(), digest_size=24).digest()
            for text in texts
        ]
        unique = dict(zip(keys, texts, strict=True))
        pinned = self.local.get()
        rows = {} if pinned is None else pinned
        missing = [key for key in unique if key not in rows]
        self.stats["local_hits"] += len(keys) - len(missing)
        rows.update(await self.read(missing))
        missing = [key for key in missing if key not in rows]
        if pinned is not None:
            kwargs.setdefault("_priority", DEFAULT_QUERY_PRIORITY + 1)
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            # No await between checking ownership and publishing the shared task.
            owned = [key for key in batch if key not in self.inflight]
            self.stats["shared_hits"] += len(batch) - len(owned)
            if owned:
                task = asyncio.create_task(
                    self.compute(owned, [unique[k] for k in owned], kwargs)
                )
                # A disconnected sole waiter must not leak an unobserved error.
                task.add_done_callback(
                    lambda done: None if done.cancelled() else done.exception()
                )
                for index, key in enumerate(owned):
                    self.inflight[key] = task, index
            waiting = [(key, *self.inflight[key]) for key in batch]
            for key, task, index in waiting:
                rows[key] = (await asyncio.shield(task))[index]
        return np.stack([rows[key] for key in keys])
