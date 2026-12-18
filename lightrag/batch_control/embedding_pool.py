"""Dispatch each admitted cache-miss batch to one compatible embedding server."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import wraps
from time import monotonic
from typing import Callable

import numpy as np
from openai import APIConnectionError, InternalServerError
from tenacity import RetryError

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
        self,
        primary,
        replica,
        primary_limit: int,
        replica_limit: int,
        dim: int,
        *,
        qwen_gguf: bool = False,
    ):
        if min(primary_limit, replica_limit) < 1:
            raise ValueError("Both embedding servers require positive capacity")
        self.servers = (
            _Server("primary", primary, primary_limit),
            _Server("replica", replica, replica_limit),
        )
        self.dim = dim
        self.qwen_gguf = qwen_gguf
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
        threshold = 0.999
        if self.qwen_gguf:
            threshold = 0.97
            texts.extend(["上海", "项目经理", "测试向量检索。" * 380])
        for context in ("document", "query"):
            a, b = await asyncio.gather(
                *(self._request(s, texts, context=context) for s in self.servers)
            )
            norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            if not np.all((norms > 0) & (np.sum(a * b, axis=1) >= threshold * norms)):
                raise ValueError("Embedding replica failed the vector-space comparison")
            logger.info(
                "Embedding replica verified context=%s min_cosine=%.5f",
                context,
                np.min(np.sum(a * b, axis=1) / norms),
            )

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
                # openai_embed wraps exhausted provider retries in RetryError.
                # Classify only its final failure; preserve the original traceback.
                failure = exc
                if isinstance(exc, RetryError) and exc.last_attempt.failed:
                    failure = exc.last_attempt.exception()
                # Local quota refusals, bad inputs and corrupt vectors must
                # surface to the caller, never be replayed on another server.
                if not isinstance(
                    failure, (APIConnectionError, InternalServerError, TimeoutError)
                ):
                    raise
                server.retry_at = monotonic() + 30
                logger.warning(
                    "Embedding %s temporarily unavailable: %s",
                    server.name,
                    type(failure).__name__,
                )
                if failed is not None:
                    raise
                failed = server
            finally:
                server.running -= 1
                self.changed.set()


def _qwen_encoder(path: str, limit: int):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(path)
    eos = tokenizer.token_to_id("<|endoftext|>")
    if eos != 151643:
        raise ValueError("Unexpected Qwen embedding tokenizer")

    def encode(texts: list[str], prefix: str) -> list[list[int]]:
        # The GGUF endpoint accepts token arrays verbatim, but ignores the
        # server-side truncation option. Match the primary's final pooling token.
        rows = []
        for text in texts:
            prompt = (
                "<|im_start|>system\nRepresent the user's input.<|im_end|>\n"
                f"<|im_start|>user\n{prefix}{text}<|im_end|>\n<|im_start|>assistant\n"
            )
            ids = tokenizer.encode(prompt, add_special_tokens=False).ids
            rows.append(ids[: limit - 1] + [eos])
        return rows

    return encode


def create_embedding_pool(embedding: EmbeddingFunc, args, route: dict) -> EmbeddingPool:
    """Wrap the raw binding before LightRAG installs priority scheduling and caching."""
    from lightrag.llm.openai import openai_embed

    primary = embedding.func
    encoder = None
    if path := route.get("qwen_gguf_tokenizer"):
        encoder = _qwen_encoder(path, route["truncate_prompt_tokens"])

    async def replica(texts, context="document", embedding_dim=None):
        query = args.embedding_query_prefix if embedding.supports_asymmetric else None
        document = (
            args.embedding_document_prefix if embedding.supports_asymmetric else None
        )
        if encoder:
            prefix = query if context == "query" else document
            texts = await asyncio.to_thread(encoder, texts, prefix or "")
            query = document = None
        return await openai_embed.func(
            texts,
            model=route["model"],
            base_url=route["url"],
            endpoint_url=route["url"],
            api_key="local-embedding",
            client_configs={"timeout": args.embedding_timeout},
            truncate_prompt_tokens=route["truncate_prompt_tokens"],
            context=context,
            query_prefix=query,
            document_prefix=document,
        )

    pool = EmbeddingPool(
        primary,
        replica,
        args.embedding_func_max_async - route["max_async"],
        route["max_async"],
        embedding.embedding_dim,
        qwen_gguf=encoder is not None,
    )

    @wraps(primary)
    async def dispatch(texts, **kwargs):
        return await pool.embed(texts, **kwargs)

    embedding.func = dispatch
    return pool
