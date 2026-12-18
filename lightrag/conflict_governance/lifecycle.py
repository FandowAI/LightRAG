"""Locate and retire governed evidence even when new extraction is switched off."""

import asyncio
import hashlib
import os
import time
from contextvars import copy_context
from functools import partial
from pathlib import Path

from lightrag.kg.shared_storage import run_to_completion

from .llm import stage_metrics


class EvidenceNotReady(RuntimeError):
    """The retrieved sources still need evidence processing before QA can use them."""


class LedgerIO:
    """Keep background PostgreSQL work off the ingestion executor."""

    def __init__(self, store):
        self.pg = getattr(store, "postgres", None)

    async def _dispatch(self, executor, method, *args, **kwargs):
        call = partial(method, *args, **kwargs)
        stats = stage_metrics.get()
        if stats is None:
            return await self._submit(executor, call)
        queued = time.monotonic()
        timings = []

        def timed():
            timings.append(time.monotonic())
            try:
                return call()
            finally:
                timings.append(time.monotonic())

        try:
            return await self._submit(executor, timed)
        except Exception as exc:
            stats["ledger_errors"][type(exc).__name__] += 1
            raise
        finally:
            # Aggregate only on the event loop. Cancelled reads can outlive
            # their caller, in which case we don't have a complete timing.
            if len(timings) == 2:
                start, end = timings
                stats["ledger_calls"] += 1
                stats["ledger_wait_ms"] += round((start - queued) * 1000, 2)
                stats["ledger_work_ms"] += round((end - start) * 1000, 2)

    @staticmethod
    async def _submit(executor, call):
        if executor is None:
            return await asyncio.to_thread(call)
        return await asyncio.get_running_loop().run_in_executor(
            executor, copy_context().run, call
        )

    async def run(self, method, *args, **kwargs):
        return await self._dispatch(
            self.pg.workers if self.pg else None, method, *args, **kwargs
        )

    async def write(self, method, *args, **kwargs):
        """Drain idempotent writes before releasing a reservation or a lease."""
        executor = self.pg.writers if self.pg else None
        return await run_to_completion(
            partial(self._dispatch, executor, method, *args, **kwargs)
        )

    async def capture(self, method, *args, **kwargs):
        """Bypass background work while the pipeline holds graph or source locks."""
        executor = self.pg.capture if self.pg else None
        return await run_to_completion(
            partial(self._dispatch, executor, method, *args, **kwargs)
        )


def ledger_path(working_dir: str, workspace: str) -> Path:
    key = hashlib.sha256(workspace.encode("utf-8")).hexdigest()
    return Path(working_dir) / "knowledge_conflicts" / f"{key}.sqlite3"


async def withdraw_evidence(
    rag, doc_id: str | None = None, *, staged_chunks: list[str] | None = None
) -> None:
    directory = getattr(rag, "working_dir", None)
    if not isinstance(directory, (str, os.PathLike)):
        return
    path = ledger_path(directory, rag.workspace)

    def withdraw():
        if not (
            path.is_file()
            or path.with_suffix(".pg.json").exists()
            or os.getenv("KNOWLEDGE_REQUIRE_PG") == "1"
        ):
            return
        from .store import GovernanceStore

        active = getattr(rag, "_knowledge_rewrite_store", None)
        store = (
            active
            if isinstance(active, GovernanceStore) and active.path == path
            else GovernanceStore(path)
        )
        try:
            if doc_id is None:
                store.clear()
            elif staged_chunks is not None:
                store.discard_staged(doc_id, staged_chunks)
            else:
                store.remove_document(doc_id)
        finally:
            if store is not active and store.postgres:
                store.postgres.close()

    await LedgerIO(getattr(rag, "_knowledge_rewrite_store", None)).write(withdraw)
