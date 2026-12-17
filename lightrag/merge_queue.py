"""Bounded local scheduling over durable, revision-scoped extraction checkpoints.

Only documents admitted by the normal doc-status scheduler can be replayed.
An unfinished journal entry is not permission to ingest a failed or deleted doc.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
import zlib
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Awaitable

from lightrag.enterprise_identity import normalize_name
from lightrag.operate import collect_kg_merge_candidates
from lightrag.utils import logger, run_in_storage_io


@dataclass
class MergeTicket:
    doc_id: str
    names: frozenset[str]
    publish: Callable[[], Awaitable[None]]
    queued: float
    large: bool
    bypassed: int = 0


class MergeQueue(asyncio.Queue):
    """Prefer disjoint names, but bypass the oldest ticket at most eight times."""

    def __init__(self, capacity, *, rolling=False):
        super().__init__(maxsize=capacity)
        self.active = Counter()
        self.demand = Counter()
        self.large_active = 0
        self.hot = Counter()
        self.high = max(1, capacity * 3 // 5) if rolling else capacity
        self.low = self.high // 3 if rolling else capacity - 1
        self.room = asyncio.Event()
        self.room.set()

    async def submit(self, doc_id, names, publish, *, chunks=0, relations=0):
        ticket = MergeTicket(
            doc_id,
            frozenset(normalize_name(n) for n in names),
            publish,
            time.monotonic(),
            chunks >= 30 or len(names) + relations >= 350,
        )
        await self.put(ticket)
        if self.qsize() >= self.high:
            self.room.clear()
        logger.info("Extraction queued doc_id=%s depth=%d", doc_id, self.qsize())

    async def wait_for_room(self, ctx):
        while not self.room.is_set() and not ctx.pipeline_cancel_event.is_set():
            try:
                await asyncio.wait_for(self.room.wait(), 0.5)
            except asyncio.TimeoutError:
                pass

    def _put(self, item):
        super()._put(item)
        self.demand.update(item.names)

    def _get(self):
        oldest = self._queue[0]
        if self.active and oldest.bypassed < 8:
            # Leave the oldest ticket a clear path as its blockers finish.
            # Otherwise even a disjoint bypass can introduce a new blocker
            # just before the fairness limit forces it into the running set.
            protected = oldest.names if oldest.bypassed else frozenset()

            def cost(ticket):
                risk = sum(
                    self.active[n] * (self.demand[n].bit_length() + self.hot[n])
                    for n in ticket.names
                    if n in self.active
                )
                extend = ticket is not oldest and not protected.isdisjoint(ticket.names)
                # A soft share: fill up to two long slots, then lend either
                # class all spare capacity. Age breaks ties within a class.
                mismatch = ticket.large != (self.large_active < 2)
                return risk, extend, mismatch, ticket.queued

            best = min(self._queue, key=cost)
            if best is not oldest:
                oldest.bypassed += 1
                self._queue.remove(best)
                self._queue.appendleft(best)
        item = super()._get()
        for name in item.names:
            self.demand[name] -= 1
            if not self.demand[name]:
                del self.demand[name]
        if self.qsize() <= self.low:
            self.room.set()
        self.large_active += item.large
        # Remember recent collisions only. These are hints, never identities.
        self.hot.update(item.names.intersection(self.active))
        if len(self.hot) > 1024:
            self.hot = Counter(
                {k: v // 2 for k, v in self.hot.most_common(512) if v > 1}
            )
        self.active.update(item.names)
        return item

    def finish(self, item):
        self.large_active -= item.large
        self.active.subtract(item.names)
        self.active = +self.active
        self.task_done()

    async def consume(self, ctx):
        while True:
            item = await self.get()
            try:
                logger.info(
                    "Merge dequeued doc_id=%s depth=%d wait=%.2fs",
                    item.doc_id,
                    self.qsize(),
                    time.monotonic() - item.queued,
                )
                await item.publish()
            except Exception as exc:
                # The per-document handler already owns ordinary failures. If
                # its own terminal write failed, propagate the abort to peers.
                logger.exception("Merge worker failed for %s", item.doc_id)
                async with ctx.pipeline_status_lock:
                    ctx.pipeline_status.update(
                        cancellation_requested=True,
                        cancellation_reason="internal_error",
                        cancellation_detail=str(exc),
                    )
            finally:
                self.finish(item)
                del item


def scheduling_names(results, manager):
    names, _ = collect_kg_merge_candidates(results)
    registry = getattr(getattr(manager, "enterprise", None), "registry", None)
    for nodes, _ in results:
        for name, rows in nodes.items():
            if registry:
                names.update(
                    entry["canonical_name"]
                    for entry in registry.index.get(normalize_name(name), ())
                )
            for row in rows:
                names.update(a for a in row.get("aliases") or () if isinstance(a, str))
    return names


class ExtractionJournal:
    namespace = "pending_extractions"
    rolling = False

    def __init__(
        self, path: Path, revision: str, *, workers=6, capacity=500, workspace=""
    ):
        if not 1 <= workers <= 8 or not 1 <= capacity <= 500:
            raise ValueError("Invalid merge queue limits")
        self.path = path
        self.revision = revision
        self.workers = workers
        self.capacity = capacity
        self.workspace = workspace
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS extractions(doc_id TEXT PRIMARY KEY, signature TEXT NOT NULL, payload BLOB NOT NULL)"
            )

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def signature(self, rag, doc, path, created):
        source = {
            k: v
            for k, v in doc.items()
            if k not in ("_id", "create_time", "update_time")
        }
        contract = [
            1,
            self.revision,
            rag.workspace,
            path,
            str(created),
            source,
            rag.llm_model_name,
            rag.get_llm_role_config("extract"),
            rag._entity_extraction_prompt_profile,
            rag.entity_extract_max_records,
            rag.entity_extract_max_entities,
            rag.entity_extraction_use_json,
            rag.chunk_token_size,
            rag.chunk_overlap_token_size,
            rag.entity_extract_max_gleaning,
            rag.addon_params,
        ]
        return hashlib.blake2b(
            json.dumps(contract, sort_keys=True, ensure_ascii=False).encode(),
            digest_size=24,
        ).hexdigest()

    def _save(self, doc_id, signature, chunks, results, meta, truncation):
        # JSON cannot represent tuple keys. Store pairs explicitly; source
        # order inside the document matters for enterprise identity resolution.
        rows = [
            (nodes, [(src, tgt, edges) for (src, tgt), edges in relations.items()])
            for nodes, relations in results
        ]
        payload = zlib.compress(
            json.dumps(
                [chunks, rows, meta, truncation],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode(),
            1,
        )
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO extractions VALUES(?,?,?)",
                (doc_id, signature, payload),
            )

    async def save(self, *args):
        await run_in_storage_io(self._save, *args)

    def _load(self, doc_id, signature):
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT signature,payload FROM extractions WHERE doc_id=?", (doc_id,)
            ).fetchone()
        if not row or (signature is not None and row[0] != signature):
            return None
        chunks, rows, meta, truncation = json.loads(zlib.decompress(row[1]))
        results = [
            (nodes, {(s, t): edges for s, t, edges in relations})
            for nodes, relations in rows
        ]
        return chunks, results, meta, truncation

    async def load(self, doc_id, signature=None):
        return await run_in_storage_io(self._load, doc_id, signature)

    def _delete(self, doc_id):
        with closing(self._connect()) as db, db:
            if doc_id is None:
                db.execute("DELETE FROM extractions")
            else:
                db.execute("DELETE FROM extractions WHERE doc_id=?", (doc_id,))

    async def delete(self, doc_id):
        await run_in_storage_io(self._delete, doc_id)

    async def drop(self):
        await run_in_storage_io(self._delete, None)
        return {"status": "success", "message": "Cleared extraction journal"}
