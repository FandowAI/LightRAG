"""Optional name-only entity resolution for graph ingestion.

The name index is separate from the regular entity vector collection. A
candidate is always checked against the graph before it can be selected, so a
stale index entry cannot cause a merge after an interrupted deletion.
See ``docs/design/EntityNameMergeContract.md`` for the cross-store residue.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
from collections import defaultdict
from contextvars import ContextVar
from contextlib import asynccontextmanager, closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from lightrag.base import BaseGraphStorage
from lightrag.enterprise_identity import enabled as enterprise_enabled
from lightrag.enterprise_merge import EnterpriseResolver
from lightrag.kg.shared_storage import get_storage_keyed_lock
from lightrag.operate import (
    _normalize_and_validate_entity_type,
    collect_kg_merge_candidates,
)
from lightrag.utils import compute_mdhash_id, logger

_GRAPH_READ_BATCH_SIZE = 512
_RETRY_GRACE_SECONDS = 5.0
_PUBLICATION_WINDOW_SECONDS = 30.0


@dataclass(frozen=True)
class EntityMergeSettings:
    enabled: bool = True
    similarity_threshold: float = 0.90
    margin_threshold: float = 0.05
    top_k: int = 20


class StaleEntityMergeRevision(ValueError):
    pass


@contextmanager
def _measure_stage(timings: dict[str, float], stage: str):
    started = perf_counter()
    try:
        yield
    finally:
        timings[stage] = perf_counter() - started


class EntityMergeManager:
    batch_merge = False
    fine_identity = False
    reserve_plans = False
    _max_plans = 3

    def __init__(self, rag: Any, working_dir: str, workspace: str):
        self.rag = rag
        self.workspace = workspace or "default"
        self.path = Path(working_dir) / "entity_merge_settings.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.name_vdb = rag.vector_db_storage_cls(
            namespace="name_entities",
            workspace=rag.workspace,
            embedding_func=rag.embedding_func,
            meta_fields={"entity_name", "entity_type", "content"},
        )
        if self.name_vdb.index_config.metric_type.upper() != "COSINE":
            raise ValueError("Entity name resolution requires a COSINE Milvus index")
        # The query collection's 0.2 radius must not silently override the
        # threshold selected in the entity-merge settings.
        self.name_vdb.cosine_better_than_threshold = -1.0
        with closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS entity_merge_settings ("
                "workspace TEXT PRIMARY KEY, revision INTEGER NOT NULL, "
                "enabled INTEGER NOT NULL, similarity_threshold REAL NOT NULL, "
                "margin_threshold REAL NOT NULL, top_k INTEGER NOT NULL)"
            )

        self.enterprise = EnterpriseResolver(self) if enterprise_enabled() else None
        self.configure_planners(self._max_plans)

    def configure_planners(self, count: int) -> None:
        """Set before starting the first pipeline in this worker."""
        self._max_plans = count
        self._planning_slots = asyncio.Semaphore(count)
        self._publication_turns = {}
        self._exclusive_turn = asyncio.Lock()
        self._batch_completions: set[asyncio.Future[None]] = set()
        self._identity_changed = asyncio.Condition()
        self._publishing = {}
        self._preparing = {}
        self._summary_requests = {}
        self._candidate_limit = asyncio.Semaphore(4)
        self._candidate_view = ContextVar("name_candidates", default=None)
        self._candidate_epoch = 0
        self._active_writers = 0

    @contextmanager
    def candidate_view(self):
        """Cache only Milvus hits for one attempt. Never cache graph verification."""
        token = self._candidate_view.set({})
        try:
            yield
        finally:
            self._candidate_view.reset(token)

    @contextmanager
    def changing_candidates(self):
        self._candidate_epoch += 1
        self._active_writers += 1
        try:
            yield
        finally:
            self._active_writers -= 1
            self._candidate_epoch += 1

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout = 10000")
        return db

    def snapshot(self) -> dict[str, Any]:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT * FROM entity_merge_settings WHERE workspace = ?",
                (self.workspace,),
            ).fetchone()
        settings = (
            EntityMergeSettings(
                enabled=bool(row["enabled"]),
                similarity_threshold=row["similarity_threshold"],
                margin_threshold=row["margin_threshold"],
                top_k=row["top_k"],
            )
            if row
            else EntityMergeSettings()
        )
        return {
            "identity_verification": {
                "enabled": False,
                "method": "vector_similarity",
                "uncertain_policy": "keep_separate",
                "registry": self.enterprise.registry.public_snapshot()
                if getattr(self, "enterprise", None)
                else None,
            },
            "workspace": self.workspace,
            "revision": row["revision"] if row else 0,
            "settings": asdict(settings),
            "embedding_model": getattr(self.rag.embedding_func, "model_name", None),
            "embedding_dim": self.rag.embedding_func.embedding_dim,
        }

    def save(self, revision: int, settings: EntityMergeSettings) -> dict[str, Any]:
        if not 0 <= settings.similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be between 0 and 1")
        if not 0 <= settings.margin_threshold <= 1:
            raise ValueError("margin_threshold must be between 0 and 1")
        if not 1 <= settings.top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT revision FROM entity_merge_settings WHERE workspace = ?",
                (self.workspace,),
            ).fetchone()
            if (row["revision"] if row else 0) != revision:
                db.rollback()
                raise StaleEntityMergeRevision(
                    "Entity merge settings changed; reload and retry"
                )
            db.execute(
                "INSERT INTO entity_merge_settings VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(workspace) DO UPDATE SET revision=excluded.revision, "
                "enabled=excluded.enabled, similarity_threshold=excluded.similarity_threshold, "
                "margin_threshold=excluded.margin_threshold, top_k=excluded.top_k",
                (
                    self.workspace,
                    revision + 1,
                    int(settings.enabled),
                    settings.similarity_threshold,
                    settings.margin_threshold,
                    settings.top_k,
                ),
            )
            db.commit()
        return self.snapshot()

    @asynccontextmanager
    async def lock(self, domains=None):
        external = self.batch_merge and domains is None
        # Queue whole-graph writers outside the stripes. Give the current
        # cohort a bounded turn before the next rebuild, never holding a
        # stripe while waiting for a publisher that may need it.
        async with self._exclusive_turn if external else nullcontext():
            if external:
                from lightrag.graph_merge_plan import IDENTITY_STRIPES

                if self._batch_completions:
                    await asyncio.wait(
                        tuple(self._batch_completions),
                        timeout=_PUBLICATION_WINDOW_SECONDS,
                    )
                domains = [*IDENTITY_STRIPES, "write"]
            async with get_storage_keyed_lock(
                domains or "write", namespace=f"{self.workspace}:entity-name-resolution"
            ):
                with self.changing_candidates() if external else nullcontext():
                    yield

    @asynccontextmanager
    async def publication_turn(self, names, timings, options=None, *, preparing=None):
        """Serialize overlapping publications, never unrelated preparations.

        Grant the oldest runnable sets atomically, before taking any writer
        lock. A ticket waiting for A lends B to up to eight later publishers
        before reserving its own keys to guarantee progress. A slow retry
        can lend stable keys during preparation. Await the yielded function
        before taking writer locks to reclaim the full publication set. Use
        replacement after a remap, or defer for one speculative retry with
        the same names. Never wait for a different grant under writer locks.
        """
        ticket = asyncio.Event()
        full = frozenset(names)
        contested = full.intersection(preparing) if preparing else full
        timer = None
        turns = self._publication_turns

        def grant_ready():
            busy = set()
            for event, (keys, _) in turns.items():
                if event.is_set():
                    busy.update(keys)
            waiting = []
            for event, (keys, passes) in turns.items():
                if event.is_set():
                    continue
                if not busy.isdisjoint(keys):
                    if passes >= 8:
                        busy.update(keys)
                    else:
                        waiting.append(event)
                    continue
                busy.update(keys)
                event.set()
                for older in waiting:
                    older_keys, count = turns[older]
                    if not keys.isdisjoint(older_keys):
                        turns[older] = (older_keys, count + 1)
                        if count + 1 >= 8:
                            busy.update(older_keys)

        async def claim():
            started = perf_counter()
            # Replace the partial grant in place, retaining queue order. Never
            # wait for B while holding A: another retry may need A and hold B.
            ticket.clear()
            turns[ticket] = (full, 0)
            grant_ready()
            while not ticket.is_set():
                try:
                    await asyncio.wait_for(ticket.wait(), 1)
                except asyncio.TimeoutError:
                    pass
                if options:
                    await self._check_cancel(options)
            timings["turn_wait"] += perf_counter() - started

        def lend_stable():
            turns[ticket] = (contested, 0)
            timings["lent_names"] = (
                timings.get("lent_names", 0) + len(full) - len(contested)
            )
            grant_ready()

        async def claim_all(*, defer=False, replacement=None):
            nonlocal timer, contested, full
            if timer:
                timer.cancel()
            if replacement is not None:
                full = frozenset(replacement)
            if defer:
                # Keep queue position for one speculative retry. A slow
                # request must yield even the hot keys to other publishers.
                contested = frozenset()
                timer = asyncio.get_running_loop().call_later(
                    _RETRY_GRACE_SECONDS, lend_stable
                )
                return
            if turns[ticket][0] != full:
                await claim()

        try:
            await claim()
            # Allow fast repairs to finish without another snapshot race.
            # Start the grace period on admission, not while waiting in line.
            if contested and contested != full:
                timer = asyncio.get_running_loop().call_later(
                    _RETRY_GRACE_SECONDS, lend_stable
                )
            yield claim_all
        finally:
            if timer:
                timer.cancel()
            del turns[ticket]
            grant_ready()

    async def initialize(self) -> None:
        await self.name_vdb.initialize()

    async def finalize(self) -> None:
        await self.name_vdb.finalize()

    @staticmethod
    def _type(value: Any) -> str | None:
        if not isinstance(value, str) or value.strip().upper() == "UNKNOWN":
            return None
        return _normalize_and_validate_entity_type(value, "entity merge")

    async def _get_nodes_batch(
        self, names: list[str], *, identity_only: bool = False
    ) -> dict[str, dict]:
        if not names:
            return {}
        graph = self.rag.chunk_entity_relation_graph
        get_batch = getattr(graph, "get_nodes_batch", None)
        if identity_only:
            get_batch = getattr(graph, "get_identity_nodes_batch", get_batch)
        if get_batch is None:
            return await BaseGraphStorage.get_nodes_batch(graph, names)
        nodes = {}
        for start in range(0, len(names), _GRAPH_READ_BATCH_SIZE):
            nodes.update(await get_batch(names[start : start + _GRAPH_READ_BATCH_SIZE]))
        return nodes

    async def _has_nodes_batch(self, names: list[str]) -> set[str]:
        if not names:
            return set()
        graph = self.rag.chunk_entity_relation_graph
        has_batch = getattr(graph, "has_nodes_batch", None)
        if has_batch is None:
            return await BaseGraphStorage.has_nodes_batch(graph, names)
        present = set()
        for start in range(0, len(names), _GRAPH_READ_BATCH_SIZE):
            present.update(
                await has_batch(names[start : start + _GRAPH_READ_BATCH_SIZE])
            )
        return present

    async def candidates(
        self, name: str, entity_type: str, settings: EntityMergeSettings
    ) -> list[dict[str, Any]]:
        request = (name, entity_type)
        return (await self.candidates_many([request], settings))[request]

    async def candidates_many(
        self,
        requests: list[tuple[str, str]],
        settings: EntityMergeSettings,
        *,
        graph_nodes: dict[str, dict | None] | None = None,
    ) -> dict[tuple[str, str], list[dict[str, Any]]]:
        """Rank each name independently, sharing graph reads within one resolution."""
        candidates: dict[tuple[str, str], list[dict[str, Any]]] = {
            request: [] for request in requests
        }
        groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for request in candidates:
            kind = self._type(request[1])
            if kind:
                groups[kind].append(request)
        if not groups:
            return candidates

        hits_to_verify = []
        graph_names: dict[str, None] = {}
        query_many = getattr(self.name_vdb, "query_many", None)

        async def search(kind, group):
            # Each Milvus search must apply the type filter before ranking its top K.
            names = [name for name, _ in group]
            filter_expr = f"entity_type == {json.dumps(kind, ensure_ascii=False)}"
            if query_many is not None:
                view = self._candidate_view.get()
                epoch = self._candidate_epoch
                key = (epoch, kind, tuple(names), settings.top_k)
                if view is not None and not self._active_writers and key in view:
                    return view[key]
                async with self._candidate_limit:
                    results = await query_many(
                        names, top_k=settings.top_k, filter_expr=filter_expr
                    )
                if (
                    view is not None
                    and not self._active_writers
                    and epoch == self._candidate_epoch
                ):
                    view[key] = results
            else:
                results = [
                    await self.name_vdb.query(
                        name, top_k=settings.top_k, filter_expr=filter_expr
                    )
                    for name in names
                ]
            return results

        if self.fine_identity:
            results_by_type = await asyncio.gather(
                *(search(k, g) for k, g in groups.items())
            )
        else:
            results_by_type = [await search(k, g) for k, g in groups.items()]
        for (kind, group), results in zip(groups.items(), results_by_type, strict=True):
            for request, hits in zip(group, results, strict=True):
                for hit in hits:
                    candidate_name = hit.get("entity_name")
                    if not candidate_name or candidate_name == request[0]:
                        continue
                    if self._type(hit.get("entity_type")) == kind:
                        graph_names[candidate_name] = None
                        hits_to_verify.append((request, kind, candidate_name, hit))

        if graph_nodes is None:
            graph_nodes = {}
        missing = [name for name in graph_names if name not in graph_nodes]
        fetched = await self._get_nodes_batch(missing, identity_only=True)
        graph_nodes.update((name, fetched.get(name)) for name in missing)
        node_types = {
            name: self._type(node.get("entity_type"))
            for name in graph_names
            if (node := graph_nodes[name])
        }
        for request, kind, candidate_name, hit in hits_to_verify:
            if node_types.get(candidate_name) != kind:
                continue
            score = float(hit["distance"])
            if math.isfinite(score):
                candidates[request].append(
                    {"name": candidate_name, "type": kind, "score": score}
                )
        for ranked in candidates.values():
            ranked.sort(key=lambda item: item["score"], reverse=True)
        return candidates

    async def preview(self, name: str, entity_type: str) -> dict[str, Any]:
        settings = EntityMergeSettings(**self.snapshot()["settings"])
        if not name.strip() or not self._type(entity_type):
            raise ValueError("A non-empty name and valid entity type are required")
        existing = await self.rag.chunk_entity_relation_graph.get_node(name)
        candidates = (
            [] if existing else await self.candidates(name, entity_type, settings)
        )
        target = self._select(candidates, settings) if settings.enabled else None
        return {
            "existing_exact_name": bool(existing),
            "candidates": candidates,
            "decision": "exact_name" if existing else "merge" if target else "create",
            "target": target,
        }

    @staticmethod
    def _select(
        candidates: list[dict[str, Any]], settings: EntityMergeSettings
    ) -> str | None:
        if not candidates or candidates[0]["score"] < settings.similarity_threshold:
            return None
        if (
            len(candidates) > 1
            and (candidates[0]["score"] - candidates[1]["score"])
            < settings.margin_threshold
        ):
            return None
        return candidates[0]["name"]

    async def resolve(self, chunk_results: list) -> tuple[list, list[dict[str, Any]]]:
        """Resolve only against the committed name index, never this batch."""
        settings = EntityMergeSettings(**self.snapshot()["settings"])
        if getattr(self, "enterprise", None):
            return await self.enterprise.resolve(chunk_results, settings)
        if not settings.enabled:
            return chunk_results, []
        types: dict[str, set[str | None]] = defaultdict(set)
        for nodes, _ in chunk_results:
            for name, records in nodes.items():
                types[name].update(
                    self._type(record.get("entity_type")) for record in records
                )
        valid_types = {
            name: next(iter(record_types))
            for name, record_types in types.items()
            if len(record_types) == 1 and None not in record_types
        }
        exact_names = await self._has_nodes_batch(list(valid_types))
        ranked = await self.candidates_many(
            [
                (name, kind)
                for name, kind in valid_types.items()
                if name not in exact_names
            ],
            settings,
        )
        mapping: dict[str, str] = {}
        decisions = []
        for name in types:
            if name not in valid_types:
                decisions.append(
                    {"source": name, "target": None, "reason": "invalid_type"}
                )
                continue
            if name in exact_names:
                decisions.append(
                    {"source": name, "target": name, "reason": "exact_name"}
                )
                continue
            candidates = ranked[(name, valid_types[name])]
            target = self._select(candidates, settings)
            if target:
                reason = "merged"
            elif not candidates:
                reason = "no_same_type_candidate"
            elif candidates[0]["score"] < settings.similarity_threshold:
                reason = "below_threshold"
            else:
                reason = "ambiguous_margin"
            decisions.append(
                {
                    "source": name,
                    "target": target,
                    "reason": reason,
                    "best_score": candidates[0]["score"] if candidates else None,
                }
            )
            if target:
                mapping[name] = target
        if not mapping:
            return chunk_results, decisions
        # Evaluate the complete proposal before removing any mappings, so both
        # ends of a disputed relation keep their names regardless of input order.
        coextracted = set()
        related = set()
        for nodes, edges in chunk_results:
            first_name = {}
            for name in nodes:
                key = (mapping.get(name, name), valid_types.get(name))
                first = first_name.setdefault(key, name)
                if first != name:
                    coextracted.update((first, name))
            for left, right in edges:
                if left != right and mapping.get(left, left) == mapping.get(
                    right, right
                ):
                    related.update((left, right))
        for decision in decisions:
            name = decision["source"]
            if name in mapping and (name in related or name in coextracted):
                del mapping[name]
                decision.update(
                    target=None,
                    reason="separate_relation"
                    if name in related
                    else "separate_coextracted",
                )
        if not mapping:
            return chunk_results, decisions
        rewritten = []
        for nodes, edges in chunk_results:
            new_nodes: dict[str, list] = defaultdict(list)
            new_edges: dict[tuple[str, str], list] = defaultdict(list)
            for name, records in nodes.items():
                canonical = mapping.get(name, name)
                for record in records:
                    new_nodes[canonical].append({**record, "entity_name": canonical})
            for (source, target), records in edges.items():
                canonical_source = mapping.get(source, source)
                canonical_target = mapping.get(target, target)
                if canonical_source == canonical_target:
                    continue
                key = tuple(sorted((canonical_source, canonical_target)))
                for record in records:
                    new_edges[key].append(
                        {
                            **record,
                            "src_id": canonical_source,
                            "tgt_id": canonical_target,
                        }
                    )
            rewritten.append((dict(new_nodes), dict(new_edges)))
        logger.info("Entity name resolution mapped %d extracted names", len(mapping))
        return rewritten, decisions

    async def sync_candidates(self, chunk_results: list) -> None:
        """Publish names after graph writes; absent nodes never enter the index."""
        names, _ = collect_kg_merge_candidates(chunk_results)
        nodes = await self._get_nodes_batch(list(names))
        records = {}
        for name in names:
            node = nodes.get(name)
            entity_type = self._type(node.get("entity_type")) if node else None
            if entity_type:
                records[compute_mdhash_id(name, prefix="ent-name-")] = {
                    "content": name,
                    "entity_name": name,
                    "entity_type": entity_type,
                }
        if records:
            await self.name_vdb.upsert(records)
            await self.name_vdb.index_done_callback()
        if getattr(self, "enterprise", None):
            await self.enterprise.sync_aliases(names, nodes=nodes)

    async def merge(
        self, chunk_results: list, *, already_resolved: bool = False, **kwargs: Any
    ) -> dict[str, Any]:
        timings: dict[str, float] = {}
        cache = getattr(self, "vector_cache", None)
        with cache.pin() if cache else nullcontext():
            if cache:
                names, _ = collect_kg_merge_candidates(chunk_results)
                with _measure_stage(timings, "precompute"):
                    await cache.prepare(names, lambda: self._check_cancel(kwargs))
            return await self._commit_merge(
                chunk_results, already_resolved, timings, kwargs
            )

    @staticmethod
    async def _check_cancel(kwargs):
        status = kwargs.get("pipeline_status")
        status_lock = kwargs.get("pipeline_status_lock")
        if status is not None and status_lock is not None:
            async with status_lock:
                if status.get("cancellation_requested"):
                    from lightrag.exceptions import PipelineCancelledException

                    raise PipelineCancelledException(
                        "Cancelled before identity results reached the graph"
                    )

    async def _commit_merge(self, chunk_results, already_resolved, timings, kwargs):
        waiting = perf_counter()
        completed = False
        try:
            if (
                self.batch_merge
                and not already_resolved
                and kwargs.get("doc_id")
                and kwargs.get("full_entities_storage")
                and kwargs.get("full_relations_storage")
            ):
                from lightrag.graph_merge_plan import commit_batch

                finished = asyncio.get_running_loop().create_future()
                self._batch_completions.add(finished)
                try:
                    with self.candidate_view():
                        stats = await commit_batch(self, chunk_results, kwargs, timings)
                finally:
                    self._batch_completions.remove(finished)
                    finished.set_result(None)
                completed = True
                return stats
            async with self.lock():
                timings["lock_wait"] = perf_counter() - waiting
                with _measure_stage(timings, "lock_held"):
                    await self._check_cancel(kwargs)
                    stats = await self.merge_unlocked(
                        chunk_results,
                        already_resolved=already_resolved,
                        timings_seconds=timings,
                        **kwargs,
                    )
            completed = True
            return stats
        finally:
            if "lock_wait" not in timings:
                timings["lock_wait"] = perf_counter() - waiting
            logger.info(
                "Entity merge timings doc_id=%s completed=%s timings_seconds=%s",
                kwargs.get("doc_id"),
                completed,
                timings,
            )

    async def merge_unlocked(
        self,
        chunk_results: list,
        *,
        already_resolved: bool = False,
        timings_seconds: dict[str, float] | None = None,
        on_identity_resolved=None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Caller must hold ``lock()`` through its write-ahead journal."""
        from lightrag.operate import merge_nodes_and_edges

        resolved = chunk_results
        timings = {} if timings_seconds is None else timings_seconds
        decisions: list[dict[str, Any]] = []
        if not already_resolved:
            with _measure_stage(timings, "resolve"):
                resolved, decisions = await self.resolve(chunk_results)
        if on_identity_resolved is not None:
            await on_identity_resolved(chunk_results, resolved, decisions)
        await self._check_cancel(kwargs)
        with _measure_stage(timings, "merge_nodes_and_edges"):
            await merge_nodes_and_edges(chunk_results=resolved, **kwargs)
        with _measure_stage(timings, "sync_candidates"):
            await self.sync_candidates(resolved)
        return self.merge_stats(decisions, timings)

    def merge_stats(self, decisions, timings):
        stats = {
            reason: sum(item["reason"] == reason for item in decisions)
            for reason in (
                "merged",
                "exact_name",
                "no_same_type_candidate",
                "below_threshold",
                "ambiguous_margin",
                "separate_relation",
                "separate_coextracted",
                "invalid_type",
            )
        }

        if getattr(self, "enterprise", None):
            stats.update(
                {
                    reason: sum(item["reason"] == reason for item in decisions)
                    for reason in (
                        "verified_registry",
                        "identity_verified",
                        "separate_scope",
                        "separate_uncertain",
                        "new",
                    )
                }
            )
            stats.update(
                identity_decisions=decisions,
                registry=self.enterprise.registry.public_snapshot(),
            )
        return {**stats, "timings_seconds": timings}

    async def delete_names(self, names: set[str] | list[str]) -> None:
        if names:
            if getattr(self, "enterprise", None):
                self.enterprise.delete_aliases(names)
            await self.name_vdb.delete(
                [compute_mdhash_id(name, prefix="ent-name-") for name in names]
            )
            await self.name_vdb.index_done_callback()
