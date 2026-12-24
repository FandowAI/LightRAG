"""Dispatch each admitted cache-miss batch to one compatible embedding server."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import wraps
from time import monotonic

import numpy as np
from openai import APIConnectionError, InternalServerError
from tenacity import RetryError

from lightrag.utils import EmbeddingFunc, logger


def _transient(exc: Exception) -> bool:
    # openai_embed wraps exhausted provider retries. Never replay quota
    # refusals, bad inputs or corrupt vectors on the other route.
    if isinstance(exc, RetryError) and exc.last_attempt.failed:
        exc = exc.last_attempt.exception()
    return isinstance(exc, (APIConnectionError, InternalServerError, TimeoutError))


@dataclass
class _Server:
    name: str
    provider: Callable
    limit: int
    running: int = 0
    completed: int = 0
    failures: int = 0
    retry_at: float = 0
    reference: dict[str, np.ndarray] | None = None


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
            s.name: {
                "max_async": s.limit,
                "running": s.running,
                "completed": s.completed,
                "failures": s.failures,
                "cooling_down": bool(s.retry_at),
            }
            for s in self.servers
        }

    async def _request(self, server: _Server, texts, **kwargs) -> np.ndarray:
        vectors = np.asarray(await server.provider(texts, **kwargs), dtype=np.float32)
        if vectors.shape != (len(texts), self.dim) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid embedding response from {server.name}")
        return vectors

    async def _probe(self, server: _Server) -> dict[str, np.ndarray]:
        texts = ["Project milestones and delivery dates", "会议纪要：本季度销售目标"]
        if self.qwen_gguf:
            texts.extend(["上海", "项目经理", "测试向量检索。" * 380])
        return {
            context: await self._request(server, texts, context=context)
            for context in ("document", "query")
        }

    def _compare(self, live: dict, reference: dict, *, same_route: bool = False):
        threshold = 0.97 if self.qwen_gguf and not same_route else 0.999
        for context, a in live.items():
            b = np.asarray(reference[context], dtype=np.float32)
            if a.shape != b.shape or not np.isfinite(b).all():
                raise ValueError("Invalid embedding probe reference")
            norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            dots = np.sum(a * b, axis=1)
            if not np.all(
                np.isfinite(norms) & (norms > 0) & (dots >= threshold * norms)
            ):
                raise ValueError("Embedding replica failed the vector-space comparison")
            logger.info(
                "Embedding replica verified context=%s min_cosine=%.5f",
                context,
                np.min(dots / norms),
            )

    async def verify(self, *, replica_reference: dict | None = None) -> None:
        """Require live comparison or a pinned, independently verified replica."""
        primary, replica = self.servers
        vectors = await self._probe(replica)
        if replica_reference is not None:
            self._compare(vectors, replica_reference, same_route=True)
        try:
            live = await asyncio.wait_for(
                self._probe(primary), 15 if replica_reference is not None else None
            )
        except Exception as exc:
            if replica_reference is None or not _transient(exc):
                raise
            primary.retry_at = monotonic() + 30
            logger.warning("Embedding primary unavailable; using verified replica")
        else:
            try:
                self._compare(live, vectors)
            except ValueError:
                if replica_reference is None:
                    raise
                primary.retry_at = monotonic() + 30
                logger.warning(
                    "Embedding primary failed vector comparison; using verified replica"
                )
            else:
                primary.retry_at = 0
        primary.reference = vectors
        replica.reference = (
            replica_reference if replica_reference is not None else vectors
        )

    async def recover(self) -> None:
        """Probe quarantined servers without spending a business request on them."""
        for server in self.servers:
            if not server.retry_at or server.retry_at > monotonic() or server.running:
                continue
            server.running += 1
            try:
                live = await asyncio.wait_for(self._probe(server), 15)
                self._compare(
                    live, server.reference, same_route=server is self.servers[1]
                )
            except Exception as exc:  # noqa: BLE001 - a failed probe must stay isolated
                server.retry_at = monotonic() + 30
                logger.warning(
                    "Embedding %s probe failed: %s; retry in 30s",
                    server.name,
                    type(exc).__name__,
                )
            else:
                server.retry_at = 0
                logger.info("Embedding %s verified; resuming traffic", server.name)
            finally:
                server.running -= 1
                self.changed.set()

    @asynccontextmanager
    async def monitor(self):
        """Run on the owning worker's event loop, independently of ingestion."""

        async def watch():
            while True:
                await self.recover()
                await asyncio.sleep(1)

        task = asyncio.create_task(watch(), name="embedding-recovery")
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _acquire(self, exclude: _Server | None) -> _Server:
        while True:
            available = [
                s
                for s in self.servers
                if s is not exclude and s.running < s.limit and not s.retry_at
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
            if all(s is exclude or s.retry_at for s in self.servers):
                raise RuntimeError("No verified embedding server available")
            self.changed.clear()
            await self.changed.wait()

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
                if not _transient(exc):
                    raise
                server.retry_at = monotonic() + 30
                logger.warning(
                    "Embedding %s temporarily unavailable: %s",
                    server.name,
                    type(exc).__name__,
                )
                if failed is not None or all(s.retry_at for s in self.servers):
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
