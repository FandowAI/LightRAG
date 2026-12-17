"""Locate and retire governed evidence even when new extraction is switched off."""

import asyncio
import hashlib
import os
from functools import partial
from pathlib import Path

from lightrag.kg.shared_storage import run_to_completion


class EvidenceNotReady(RuntimeError):
    """The retrieved sources still need evidence processing before QA can use them."""


async def write_ledger(method, *args, **kwargs):
    """Drain a short idempotent write before releasing a pipeline reservation."""
    return await run_to_completion(partial(asyncio.to_thread, method, *args, **kwargs))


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

    await write_ledger(withdraw)
