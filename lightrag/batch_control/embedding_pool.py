"""Dispatch each admitted cache-miss batch to one compatible embedding server."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import wraps
from time import monotonic
from typing import Callable

import numpy as np
from openai import APIConnectionError, InternalServerError

from lightrag.utils import EmbeddingFunc, logger


@dataclass
class _Server:
    name: str
    provider: Callable
    limit: int
    running: int = 0
    completed: int = 0
    failures: int = 0
    retry_at: float = 0


class EmbeddingPool:
    """One event loop, one upstream priority queue, two independent slot limits."""

    def __init__(
        self, primary, replica, primary_limit: int, replica_limit: int, dim: int
    ):
        if min(primary_limit, replica_limit) < 1:
            raise ValueError("Both embedding servers require positive capacity")
        self.servers = (
            _Server("primary", primary, primary_limit),
            _Server("replica", replica, replica_limit),
        )
        self.dim = dim
        self.changed = asyncio.Event()
        self.last = None

    def stats(self) -> dict:
        return {
            s.name: dict(
                max_async=s.limit,
                running=s.running,
                completed=s.completed,
                failures=s.failures,
                cooling_down=s.retry_at > monotonic(),
            )
            for s in self.servers
        }

    async def _request(self, server: _Server, texts, **kwargs) -> np.ndarray:
        vectors = np.asarray(await server.provider(texts, **kwargs), dtype=np.float32)
        if vectors.shape != (len(texts), self.dim) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid embedding response from {server.name}")
        return vectors

    async def verify(self) -> None:
        """Compare uncached probe vectors before allowing either route to populate the cache."""
        texts = ["Project milestones and delivery dates", "会议纪要：本季度销售目标"]
        for context in ("document", "query"):
            a, b = await asyncio.gather(
                *(self._request(s, texts, context=context) for s in self.servers)
            )
            norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            if not np.all((norms > 0) & (np.sum(a * b, axis=1) >= 0.999 * norms)):
                raise ValueError("Embedding replica failed the vector-space comparison")

    async def _acquire(self, exclude: _Server | None) -> _Server:
        while True:
            now = monotonic()
            available = [
                s
                for s in self.servers
                if s is not exclude and s.running < s.limit and s.retry_at <= now
            ]
            if available:
                # No await between selection and reservation. Break ties in
                # round-robin order, even when both servers are otherwise idle.
                server = min(
                    available, key=lambda s: (s.running / s.limit, s is self.last)
                )
                server.running += 1
                self.last = server
                return server
            self.changed.clear()
            delays = [
                s.retry_at - now
                for s in self.servers
                if s is not exclude and s.retry_at > now
            ]
            try:
                await asyncio.wait_for(self.changed.wait(), min(delays, default=None))
            except asyncio.TimeoutError:
                continue

    async def embed(self, texts, **kwargs) -> np.ndarray:
        failed = None
        while True:
            server = await self._acquire(failed)
            try:
                vectors = await self._request(server, texts, **kwargs)
                server.completed += 1
                return vectors
            except Exception as exc:
                server.failures += 1
                # Local quota refusals, bad inputs and corrupt vectors must
                # surface to the caller, never be replayed on another server.
                if not isinstance(
                    exc, (APIConnectionError, InternalServerError, TimeoutError)
                ):
                    raise
                server.retry_at = monotonic() + 30
                logger.warning(
                    "Embedding %s temporarily unavailable: %s",
                    server.name,
                    type(exc).__name__,
                )
                if failed is not None:
                    raise
                failed = server
            finally:
                server.running -= 1
                self.changed.set()


def create_embedding_pool(embedding: EmbeddingFunc, args, route: dict) -> EmbeddingPool:
    """Wrap the raw binding before LightRAG installs priority scheduling and caching."""
    from lightrag.llm.openai import openai_embed

    primary = embedding.func

    async def replica(texts, context="document", embedding_dim=None):
        return await openai_embed.func(
            texts,
            model=route["model"],
            base_url=route["url"],
            endpoint_url=route["url"],
            api_key="local-embedding",
            client_configs={"timeout": args.embedding_timeout},
            truncate_prompt_tokens=route["truncate_prompt_tokens"],
            context=context,
            query_prefix=args.embedding_query_prefix
            if embedding.supports_asymmetric
            else None,
            document_prefix=args.embedding_document_prefix
            if embedding.supports_asymmetric
            else None,
        )

    pool = EmbeddingPool(
        primary,
        replica,
        args.embedding_func_max_async - route["max_async"],
        route["max_async"],
        embedding.embedding_dim,
    )

    @wraps(primary)
    async def dispatch(texts, **kwargs):
        return await pool.embed(texts, **kwargs)

    embedding.func = dispatch
    return pool
