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
        socket_connect_timeout=1,
        socket_timeout=2,
        health_check_interval=30,
        retry=Retry(NoBackoff(), 0),
        protocol=2,
    )
    space = [settings["batch"], settings["revision"], settings["space"]]
    replica = settings.get("embedding_replica") or {}
    if replica.get("url", "").strip() and replica.get("qwen_gguf_tokenizer"):
        space.extend(["qwen-gguf-mixed-v1", replica])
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
        self.inflight: dict[bytes, asyncio.Future] = {}
        self.local = ContextVar("merge_vectors", default=None)
        self.preparations = asyncio.Semaphore(max(1, rag.embedding_func_max_async - 1))
        self.stats = Counter()
        self.pending = {}
        self.flushing = set()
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
                if self.flushing:
                    await asyncio.gather(*tuple(self.flushing), return_exceptions=True)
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

    async def directions(self, names):
        """Use the same pinned vectors as the COSINE name index, in both directions."""

        async def unit(context):
            matrix = await self.embed(list(names), context=context)
            norm = np.linalg.norm(matrix, axis=1, keepdims=True)
            if not np.all(np.isfinite(norm) & (norm > 0)):
                raise ValueError("Invalid name embedding norm")
            return matrix / norm

        documents = await unit("document")
        queries = await unit("query") if self.embed.supports_asymmetric else documents
        return documents, queries

    async def warm_publication(self, rows, check_cancel):
        texts = sorted({row["content"] for row in rows})
        for i in range(0, len(texts), self.batch_size * 4):
            await check_cancel()
            await self.embed(
                texts[i : i + self.batch_size * 4],
                context="document",
                _priority=DEFAULT_PROCESSING_PRIORITY - 1,
            )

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

    async def _dispatch(self, group, batch, kwargs):
        # A shared miss belongs to the queue, not the first (cancellable) waiter.
        try:
            if len(batch) < self.batch_size:
                await asyncio.sleep(0.004)
            if self.pending.get(group) is batch:
                del self.pending[group]
            keys, texts, futures = zip(*batch)
            vectors = await self.compute(keys, list(texts), kwargs)
            for future, vector in zip(futures, vectors, strict=True):
                future.set_result(vector)
        except BaseException as exc:
            for key, _, future in batch:
                if self.inflight.get(key) is future:
                    self.inflight.pop(key)
                if not future.done():
                    future.set_exception(exc)
            if not isinstance(exc, Exception):
                raise

    def _submit(self, key, text, group, kwargs):
        if key in self.inflight:
            self.stats["shared_hits"] += 1
            return self.inflight[key]
        future = asyncio.get_running_loop().create_future()
        future.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        self.inflight[key] = future
        batch = self.pending.setdefault(group, [])
        batch.append((key, text, future))
        if len(batch) == 1:
            task = asyncio.create_task(self._dispatch(group, batch, kwargs))
            self.flushing.add(task)
            task.add_done_callback(self.flushing.discard)
        if len(batch) == self.batch_size:
            self.pending.pop(group)
        return future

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
        group = json.dumps(kwargs, sort_keys=True)
        waiting = [(k, self._submit(k, unique[k], group, kwargs)) for k in missing]
        for key, future in waiting:
            rows[key] = await asyncio.shield(future)
        return np.stack([rows[key] for key in keys])
