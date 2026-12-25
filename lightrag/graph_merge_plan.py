"""Optimistic, document-local merge for a managed Neo4j/Milvus writer.

Run the normal merge rules (including KEEP/FIFO, endpoint repair, summaries
and attribution) on private copies. Nothing except reusable LLM responses
escapes until identity, graph and tracking inputs validate under writer locks.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from time import perf_counter
from zlib import crc32

import numpy as np

from lightrag import operate
from lightrag.constants import SOURCE_IDS_LIMIT_METHOD_KEEP
from lightrag.enterprise_identity import normalize_name
from lightrag.enterprise_knowledge import alias_rows
from lightrag.kg.shared_storage import PipelineStatusLogger, get_storage_keyed_lock
from lightrag.utils import (
    TokenLimitTruncationTally,
    is_truncated_response,
    make_relation_chunk_key,
    wait_tasks_with_drain,
)


# A search of a type can be affected by an entirely different name. Reserve
# that domain too. Collisions cost concurrency only. The custom-chunk journal
# takes every stripe, in the same order, before taking any GraphDB keys.
IDENTITY_STRIPES = tuple(f"type:{i}" for i in range(128))
_BATCH = 256


@dataclass
class _Reservation:
    labels: set
    vectors: tuple | None
    threshold: float
    revision: int

    def overlaps(self, peer):
        if self.labels & peer.labels or self.revision != peer.revision:
            return True
        if self.vectors is None or peer.vectors is None:
            return True
        # A new runner-up can invalidate the margin even below the threshold.
        # Test both directions; query and document embeddings can differ.
        cutoff = min(self.threshold, peer.threshold) - 1e-5
        for left, right in ((self, peer), (peer, self)):
            if np.any(
                np.einsum("ij,kj->ik", left.vectors[1], right.vectors[0]) >= cutoff
            ):
                return True
        return False


def _identity_labels(plan, original, names):
    labels = {normalize_name(n) for n in names}
    for nodes, _ in original:
        for rows in nodes.values():
            for row in rows:
                labels.update(
                    normalize_name(a)
                    for a in row.get("aliases") or ()
                    if isinstance(a, str)
                )
    for nodes in (plan.base.nodes, plan.nodes):
        for node in nodes.values():
            labels.update(
                normalize_name(a["name"]) for a in alias_rows(node) if a.get("name")
            )
    labels.discard("")
    return labels


async def _reservation(manager, plan, original, names):
    snapshot = manager.snapshot()
    settings = snapshot["settings"]
    labels = _identity_labels(plan, original, names)
    vectors = None
    if names and len(names) <= 512:
        vectors = await manager.vector_cache.directions(names)
    return _Reservation(
        labels,
        vectors,
        settings["similarity_threshold"] - settings["margin_threshold"],
        snapshot["revision"],
    )


@asynccontextmanager
async def _identity_lock(manager, stripes, reservation):
    if reservation is None:
        async with manager.lock(stripes):
            yield
        return
    # Single managed worker only. A distinct stripe keeps the existing
    # all-stripe purge/custom-journal barrier without serializing by type.
    active = manager._publishing
    async with manager._identity_changed:
        await manager._identity_changed.wait_for(
            lambda: not any(reservation.overlaps(peer) for peer in active.values())
        )
        slot = next(k for k in IDENTITY_STRIPES if k not in active)
        active[slot] = reservation
    try:
        async with manager.lock([slot]):
            yield
    finally:
        async with manager._identity_changed:
            del active[slot]
            manager._identity_changed.notify_all()


def _batches(rows):
    for start in range(0, len(rows), _BATCH):
        yield rows[start : start + _BATCH]


@dataclass
class Snapshot:
    nodes: dict
    edges: dict
    entities: dict
    relations: dict

    def changed_endpoints(self, latest, pairs, timings):
        """Count drift and identify both endpoints of changed relation inputs."""

        def changed(old, new, metric):
            keys = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
            timings[metric] += len(keys)
            return keys

        names = changed(self.nodes, latest.nodes, "changed_nodes")
        names.update(changed(self.entities, latest.entities, "changed_entity_sources"))
        edges = changed(self.edges, latest.edges, "changed_edges")
        sources = changed(self.relations, latest.relations, "changed_relation_sources")
        for pair in pairs:
            if pair in edges or (sources and make_relation_chunk_key(*pair) in sources):
                names.update(pair)
        return names

    @classmethod
    async def read(cls, names, pairs, stores):
        graph = stores["knowledge_graph_inst"]

        async def read_nodes():
            nodes = {}
            for batch in _batches(names):
                nodes.update(await graph.get_nodes_batch(batch))
            return nodes

        async def read_edges():
            edges = {}
            for batch in _batches(pairs):
                edges.update(
                    await graph.get_edges_batch(
                        [{"src": src, "tgt": tgt} for src, tgt in batch]
                    )
                )
            return edges

        # One stream per input, independent of document size. Drain all
        # readers before releasing the caller's validation locks on failure.
        keys = [make_relation_chunk_key(*pair) for pair in pairs]
        entity_store = stores["entity_chunks_storage"]
        relation_store = stores["relation_chunks_storage"]
        nodes = asyncio.create_task(read_nodes())
        edges = asyncio.create_task(read_edges())
        entities = asyncio.create_task(entity_store.get_by_ids(names))
        relations = asyncio.create_task(relation_store.get_by_ids(keys))
        await wait_tasks_with_drain(
            [nodes, edges, entities, relations], context="merge snapshot"
        )
        return cls(
            nodes.result(),
            edges.result(),
            dict(zip(names, entities.result(), strict=True)),
            dict(zip(keys, relations.result(), strict=True)),
        )


class PendingRows:
    """Private read-your-writes overlay for tracking and vector operations."""

    def __init__(self, rows=None):
        self.rows = rows or {}
        self.updates = {}
        self.deletes = set()

    async def get_by_id(self, key):
        return self.updates.get(key, self.rows.get(key))

    async def upsert(self, rows):
        self.updates.update(rows)
        self.deletes.difference_update(rows)

    async def delete(self, keys):
        for key in keys:
            self.updates.pop(key, None)
        self.deletes.update(keys)

    async def apply(self, storage):
        if self.deletes:
            await storage.delete(sorted(self.deletes))
        if self.updates:
            await storage.upsert(self.updates)


class Overlay:
    """One reducer's writes; endpoint effects travel with their edge."""

    supports_single_read_edge_merge = True

    def __init__(self, base):
        self.base = base
        self.entities = PendingRows(base.entities)
        self.relations = PendingRows(base.relations)
        self.truncations = TokenLimitTruncationTally()
        self.nodes = {}
        self.edges = {}
        self.entity_vectors = PendingRows()
        self.relation_vectors = PendingRows()

    async def get_node(self, name):
        return self.nodes.get(name, self.base.nodes.get(name))

    async def get_edge(self, src, tgt):
        return self.base.edges.get((src, tgt))

    async def upsert_node(self, name, node_data):
        # Neo4j SET +=; the caller subsequently adds a return-only entity_name.
        self.nodes[name] = {**(await self.get_node(name) or {}), **node_data}

    async def upsert_edge(self, src, tgt, edge_data):
        self.edges[src, tgt] = dict(edge_data)


@asynccontextmanager
async def _planning_names(manager):
    """Reserve canonical names for this attempt only, never across retries."""
    ticket = asyncio.get_running_loop().create_future()
    owned = []

    def reserve(names):
        peers = {}
        if manager.reserve_plans:
            for name in names:
                # Append atomically, before any await. Dependencies only point
                # backwards, even when two plans share several different keys.
                line = manager._preparing.setdefault(name, [])
                if line:
                    peers[name] = tuple(line)
                line.append(ticket)
                owned.append(name)
        return peers

    try:
        yield reserve
    finally:
        for name in owned:
            line = manager._preparing[name]
            line.remove(ticket)
            if not line:
                del manager._preparing[name]
        ticket.set_result(None)


class _NeedsPreparation(Exception):
    """Locked replay encountered a new model input."""


class _SummaryRequests:
    """Share exact in-flight prompts; keep completed results document-local."""

    def __init__(self, timings, *, pending=None, cache_only=None):
        self.timings = timings
        self.pending = {} if pending is None else pending
        self.completed = {} if cache_only is None else cache_only
        self.cache_only = cache_only is not None

    async def run(self, key, request):
        if key in self.completed:
            self.timings["summary_reused"] += 1
            return self.completed[key]
        if self.cache_only:
            raise _NeedsPreparation
        while key in self.pending:
            # Cancellation belongs to the originator. If it fails, one
            # survivor takes over; cancelling a follower never cancels it.
            result = await asyncio.shield(self.pending[key])
            if result is not None:
                self.completed[key] = result
                self.timings["summary_shared"] += 1
                return result
        future = asyncio.get_running_loop().create_future()
        self.pending[key] = future
        try:
            result = await request()
            if not is_truncated_response(result[0]):
                self.completed[key] = result
            return result
        finally:
            del self.pending[key]
            future.set_result(self.completed.get(key))


class _VectorPrefetch:
    """One bounded stream per plan. Share exact texts only within cache.pin()."""

    def __init__(self, cache, check_cancel, warmed, timings):
        self.cache = cache
        self.check_cancel = check_cancel
        self.warmed = warmed
        self.timings = timings
        self.pending = {}
        self.task = None
        # Start as soon as a provider batch is ready. A fixed 64-text gate
        # delayed most short documents until after the last edge reducer.
        self.threshold = min(64, max(1, getattr(cache, "batch_size", 64)))

    def offer(self, delta):
        for vectors in (delta.entity_vectors, delta.relation_vectors):
            for row in vectors.updates.values():
                text = row["content"]
                if text not in self.warmed:
                    self.pending[text] = row
        if self.task and self.task.done():
            self.task.result()
            self.task = None
        if len(self.pending) >= self.threshold and self.task is None:
            self.task = asyncio.create_task(self._run())

    async def _run(self):
        while self.pending:
            rows, self.pending = self.pending, {}
            started = perf_counter()
            await self.cache.warm_publication(list(rows.values()), self.check_cancel)
            self.timings["vector_warm"] += perf_counter() - started
            self.timings["vector_texts"] += len(rows)
            self.warmed.update(rows)
            for text in rows:
                self.pending.pop(text, None)
            if len(self.pending) < self.threshold:
                break

    async def drain(self):
        if self.task:
            await self.task
        await self._run()

    async def close(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


class GraphMergePlan(Overlay):
    def __init__(self, resolved, stores, manager):
        names, pairs = operate.collect_kg_merge_candidates(resolved)
        self.names = sorted(names)
        self.pairs = sorted(pairs)
        self.resolved = resolved
        self.stores = stores
        self.manager = manager
        self.reused = 0
        self.reducers = {}

    async def prepare(self, previous, snapshot, prefetch, peers, timings, summaries):
        super().__init__(snapshot)
        self.prefetch = prefetch
        self.peers = peers
        self.refresh_lock = asyncio.Lock()
        self.timings = timings
        self.previous = previous
        # Sibling edges must still serialize updates to their shared endpoints,
        # but they never hold the real workspace's locks across an LLM call.
        config = dict(
            self.stores["global_config"],
            workspace=f"plan-{id(self)}",
            _merge_planning=True,
            _merge_summaries=summaries,
        )
        self.config = config
        # Skip advisory waits for saturated KEEP endpoints. Changes to
        # tracking still invalidate the plan during locked validation.
        if config.get("source_ids_limit_method") == SOURCE_IDS_LIMIT_METHOD_KEEP:
            limit = config["max_source_ids_per_entity"]
            for name in list(peers):
                sources = (snapshot.entities.get(name) or {}).get("chunk_ids") or []
                if limit > 0 and len(sources) >= limit:
                    del peers[name]
        await operate.merge_nodes_and_edges(
            self.resolved,
            self,
            self.entity_vectors,
            self.relation_vectors,
            config,
            entity_chunks_storage=self.entities,
            relation_chunks_storage=self.relations,
            truncation_tally=self.truncations,
            **{
                key: self.stores[key]
                for key in (
                    "doc_id",
                    "current_file_number",
                    "total_files",
                    "file_path",
                    "pipeline_status",
                    "pipeline_status_lock",
                    "llm_response_cache",
                )
                if key in self.stores
            },
        )

    async def _refresh_shared(self):
        # Only shared reducers wait. No real graph locks have been taken.
        # A slow predecessor falls back to normal optimistic validation.
        async with self.refresh_lock:
            if not self.peers:
                return
            started = perf_counter()
            pending = {p for line in self.peers.values() for p in line}
            # Bound the whole advisory wait, including on retries.
            while pending and (left := 1 - (perf_counter() - started)) > 0:
                _, pending = await asyncio.wait(pending, timeout=min(1, left))
                await self.manager._check_cancel(self.stores)
            self.timings["peer_wait"] += perf_counter() - started
            names = [
                name for name, line in self.peers.items() if any(p.done() for p in line)
            ]
            self.timings["peer_timeouts"] += bool(pending)
            if names:
                hot = set(names)
                pairs = [pair for pair in self.pairs if all(n in hot for n in pair)]
                fresh = await Snapshot.read(names, pairs, self.stores)
                for name in names:
                    self.base.nodes.pop(name, None)
                for pair in pairs:
                    self.base.edges.pop(pair, None)
                self.base.nodes.update(fresh.nodes)
                self.base.edges.update(fresh.edges)
                self.base.entities.update(fresh.entities)
                self.base.relations.update(fresh.relations)
                self.timings["refreshed_names"] += len(names)
            self.peers.clear()

    async def _inputs(self, names):
        edge = len(names) == 2
        relation_key = make_relation_chunk_key(*names) if edge else None
        return Snapshot(
            {n: await self.get_node(n) for n in names},
            {names: self.base.edges.get(names)} if edge else {},
            {n: await self.entities.get_by_id(n) for n in names},
            {relation_key: self.base.relations.get(relation_key)} if edge else {},
        )

    async def pending_reducers(self, groups, *, edges):
        """Replay an exact, dependency-closed prefix per endpoint before fan-out."""
        if self.peers and not edges:
            # Shared nodes can otherwise occupy every semaphore slot while
            # waiting. Edges retain their order for endpoint attribution.
            groups = dict(sorted(groups.items(), key=lambda row: row[0] in self.peers))
        if not self.previous:
            return groups
        blocked = set(self.peers)
        pending = {}
        for i, (key, rows) in enumerate(groups.items(), 1):
            names = key if edges else (key,)
            old = self.previous.get(names)
            if (
                blocked.isdisjoint(names)
                and old
                and old[0] == rows
                and old[1].base == await self._inputs(names)
            ):
                self.reused += 1
                self.timings["unscheduled"] += 1
                await self._apply(names, *old)
            else:
                # Later edges may observe the pending edge's endpoint writes.
                # They can still reuse after the predecessor actually runs.
                pending[key] = rows
                blocked.update(names)
            if i % 128 == 0:
                await asyncio.sleep(0)
        return pending

    async def reduce(self, names, rows, status_logger, *, repair=False):
        """Run under private endpoint locks. Match every input, including absence."""
        if self.peers and any(name in self.peers for name in names):
            await self._refresh_shared()
        inputs = await self._inputs(names)
        old = self.previous.get(names)
        if old and old[0] == rows and old[1].base == inputs:
            _, delta, result = old
            self.reused += 1
        else:
            if repair and len(self.reducers) - self.reused >= 32:
                raise _NeedsPreparation
            delta = Overlay(inputs)
            common = dict(
                knowledge_graph_inst=delta,
                entity_vdb=delta.entity_vectors,
                global_config=self.config,
                pipeline_status=self.stores.get("pipeline_status"),
                pipeline_status_lock=self.stores.get("pipeline_status_lock"),
                llm_response_cache=self.stores.get("llm_response_cache"),
                entity_chunks_storage=delta.entities,
                status_logger=status_logger,
                truncation_tally=delta.truncations,
            )
            if len(names) == 2:
                added = []
                data = await operate._merge_edges_then_upsert(
                    *names,
                    rows,
                    relationships_vdb=delta.relation_vectors,
                    added_entities=added,
                    relation_chunks_storage=delta.relations,
                    **common,
                )
                result = (data, added)
            else:
                result = await operate._merge_nodes_then_upsert(*names, rows, **common)
        await self._apply(names, rows, delta, result)
        return result

    async def _apply(self, names, rows, delta, result):
        self.reducers[names] = (rows, delta, result)
        self.nodes.update(delta.nodes)
        self.edges.update(delta.edges)
        self.truncations.absorb(delta.truncations)
        await delta.entities.apply(self.entities)
        await delta.relations.apply(self.relations)
        await delta.entity_vectors.apply(self.entity_vectors)
        await delta.relation_vectors.apply(self.relation_vectors)
        if self.prefetch:
            self.prefetch.offer(delta)

    async def repair(self, latest, summaries, warmed):
        """Recompute from locked rows on a fresh overlay, never patch stale writes.

        The reducer log is in dependency order: nodes precede edges, and
        edges touching the same endpoint were serialized. Re-evaluate exact
        inputs including both endpoints after every replay. A cache miss
        abandons this private copy before any real mutation.
        """
        fresh = GraphMergePlan(self.resolved, self.stores, self.manager)
        Overlay.__init__(fresh, latest)
        fresh.previous = self.reducers
        fresh.peers = {}
        fresh.prefetch = None
        fresh.config = dict(
            self.config,
            _merge_summaries=_SummaryRequests(
                self.timings, cache_only=summaries.completed
            ),
        )
        status = PipelineStatusLogger(self.stores.get("pipeline_status"))
        for i, (names, (rows, _, _)) in enumerate(self.reducers.items()):
            if i % 128 == 0:
                await self.manager._check_cancel(self.stores)
                await asyncio.sleep(0)
            try:
                await fresh.reduce(names, rows, status, repair=True)
            except _NeedsPreparation:
                return None
        if self.prefetch and any(
            row["content"] not in warmed
            for vectors in (fresh.entity_vectors, fresh.relation_vectors)
            for row in vectors.updates.values()
        ):
            return None
        return fresh

    def domains(self, manager, original):
        raw_names, _ = operate.collect_kg_merge_candidates(original)
        names = raw_names.union(self.names)
        if manager.enterprise:
            registry = manager.enterprise.registry.index
            for name in raw_names:
                for entry in registry.get(normalize_name(name), ()):
                    names.add(entry["canonical_name"])
        kinds = {
            manager._type(row.get("entity_type"))
            for nodes, _ in original
            for rows in nodes.values()
            for row in rows
        }
        for nodes in (self.base.nodes, self.nodes):
            kinds.update(
                manager._type(row.get("entity_type")) for row in nodes.values()
            )
        stripes = {
            IDENTITY_STRIPES[crc32(k.encode()) % len(IDENTITY_STRIPES)]
            for k in kinds
            if k
        }
        # Even an empty or untyped merge must coordinate with custom journals.
        return sorted(stripes or {IDENTITY_STRIPES[0]}), sorted(names)

    async def publish(self):
        """Called only by merge_nodes_and_edges after its durable anchor barrier."""
        graph = self.stores["knowledge_graph_inst"]
        await self.entities.apply(self.stores["entity_chunks_storage"])
        await self.relations.apply(self.stores["relation_chunks_storage"])
        if hasattr(graph, "publish_merge_batch"):
            await graph.publish_merge_batch(
                sorted(self.nodes.items()),
                [(s, t, self.edges[s, t]) for s, t in sorted(self.edges)],
            )
        else:
            await self._publish_separate(graph)
        await self.entity_vectors.apply(self.stores["entity_vdb"])
        await self.relation_vectors.apply(self.stores["relationships_vdb"])

    async def _publish_separate(self, graph):
        for rows in _batches(sorted(self.nodes.items())):
            await graph.upsert_nodes_batch(rows)
        for pairs in _batches(sorted(self.edges)):
            await graph.upsert_edges_batch([(s, t, self.edges[s, t]) for s, t in pairs])
            # MATCH on an absent endpoint silently drops that edge. Don't
            # publish vectors or report a successful merge in that case.
            committed = await graph.get_edges_batch(
                [{"src": src, "tgt": tgt} for src, tgt in pairs]
            )
            if not committed.keys() >= set(pairs):
                raise RuntimeError("Missing edge after Neo4j batch upsert")


async def commit_batch(manager, original, options, timings):
    """Discard speculative work on contention; never replay a partially applied plan."""
    async with AsyncExitStack() as turn:
        return await _commit_attempts(manager, original, options, timings, turn)


async def _commit_attempts(manager, original, options, timings, turn):
    hook = options.pop("on_identity_resolved", None)
    graph_namespace = (
        f"{manager.rag.workspace}:GraphDB" if manager.rag.workspace else "GraphDB"
    )
    timings.update(
        admission=0.0, lock_wait=0.0, lock_held=0.0, prepare=0.0, resolve=0.0
    )
    raw_names, _ = operate.collect_kg_merge_candidates(original)
    previous = {}
    retry_snapshot = None
    contested = set()
    warmed = set()
    timings.update(
        plan_resolve=0.0,
        snapshot_read=0.0,
        reduction=0.0,
        reservation=0.0,
        vector_warm=0.0,
        vector_tail=0.0,
        vector_texts=0,
        validation_read=0.0,
        snapshot_reuse=0,
        identity_replans=0,
        turn_replans=0,
        peer_wait=0.0,
        peer_timeouts=0,
        unscheduled=0,
        summary_reused=0,
        summary_shared=0,
        deferred_resolves=0,
        retained_turns=0,
        refreshed_names=0,
        turn_wait=0.0,
        scoped_retries=0,
        lent_names=0,
        snapshot_repairs=0,
        repair_time=0.0,
        changed_nodes=0,
        changed_edges=0,
        changed_entity_sources=0,
        changed_relation_sources=0,
    )
    summaries = _SummaryRequests(timings, pending=manager._summary_requests)
    timings.update(reused=0, reducers=0, identity_conflicts=0, snapshot_conflicts=0)
    retain = False
    for attempt in range(6):
        timings["retries"] = attempt
        queued = perf_counter()
        # Keep the planning slot with a retained ticket. Reacquiring the
        # slot behind a follower blocked on that ticket could deadlock.
        retained, retain = retain, False
        if not retained:
            await turn.aclose()
            await turn.enter_async_context(manager._planning_slots)
        async with _planning_names(manager) as reserve:
            timings["admission"] += perf_counter() - queued
            await manager._check_cancel(options)
            started = perf_counter()
            epoch = manager._candidate_epoch
            # A locked identity mismatch gives us provisional rows for the
            # next plan, never decisions or a snapshot for the old names.
            # Rebuild domains and re-resolve under the new locks before staging.
            protected = attempt >= 2
            narrow = (
                protected
                and attempt < 4
                and retry_snapshot is not None
                and retry_snapshot[1] is not None
            )
            # For rolling retries, join the queue on the last known names.
            # Resolve after admission so writes ahead of us are visible.
            resolve_on_turn = (
                protected and manager.reserve_plans and retry_snapshot is not None
            )
            if retry_snapshot is not None and not protected:
                resolved, snapshot = retry_snapshot
                if snapshot is None:
                    timings["identity_replans"] += 1
                else:
                    timings["snapshot_reuse"] += 1
            elif resolve_on_turn:
                resolved, snapshot = retry_snapshot[0], None
            else:
                resolved, _ = await manager.resolve(original)
                snapshot = None
            retry_snapshot = None
            plan = GraphMergePlan(resolved, options, manager)
            if protected:
                stamp = perf_counter()
                timings["scoped_retries"] += 1
                claim_all = await turn.enter_async_context(
                    manager.publication_turn(
                        plan.names,
                        timings,
                        options,
                        preparing=contested if narrow else None,
                    )
                )
                await manager._check_cancel(options)
                started += perf_counter() - stamp
                if resolve_on_turn:
                    epoch = manager._candidate_epoch
                    resolved, _ = await manager.resolve(original)
                    updated = GraphMergePlan(resolved, options, manager)
                    if updated.names != plan.names:
                        stamp = perf_counter()
                        await claim_all(replacement=updated.names)
                        started += perf_counter() - stamp
                    plan = updated
                    timings["turn_replans"] += 1
            peers = {} if protected or retained else reserve(plan.names)
            cache = getattr(manager, "vector_cache", None)
            if cache and (extra := set(plan.names) - raw_names):
                await cache.prepare(extra, lambda: manager._check_cancel(options))
            stamp = perf_counter()
            timings["plan_resolve"] += stamp - started
            if snapshot is None:
                snapshot = await Snapshot.read(plan.names, plan.pairs, options)
            timings["snapshot_read"] += perf_counter() - stamp
            prefetch = None
            if manager.fine_identity and hasattr(cache, "warm_publication"):
                prefetch = _VectorPrefetch(
                    cache, lambda: manager._check_cancel(options), warmed, timings
                )
            stamp = perf_counter()
            try:
                await plan.prepare(
                    previous, snapshot, prefetch, peers, timings, summaries
                )
                timings["reduction"] += perf_counter() - stamp
                stamp = perf_counter()
                if prefetch:
                    await prefetch.drain()
                timings["vector_tail"] += perf_counter() - stamp
            finally:
                if prefetch:
                    await prefetch.close()
            previous = plan.reducers
            timings["reused"] += plan.reused
            timings["reducers"] += len(plan.reducers) - plan.reused
            stamp = perf_counter()
            stripes, names = plan.domains(manager, original)
            reservation = None
            if manager.fine_identity:
                reservation = await _reservation(manager, plan, original, names)
            timings["reservation"] += perf_counter() - stamp
            timings["prepare"] += perf_counter() - started
            if retained:
                await claim_all(replacement=plan.names)
            elif protected:
                await claim_all()
            else:
                claim_all = await turn.enter_async_context(
                    manager.publication_turn(plan.names, timings, options)
                )
            waiting = perf_counter()
            async with (
                _identity_lock(manager, stripes, reservation),
                get_storage_keyed_lock(names, namespace=graph_namespace),
            ):
                held = perf_counter()
                timings["lock_wait"] += held - waiting
                try:
                    await manager._check_cancel(options)
                    if (
                        reservation
                        and manager.snapshot()["revision"] != reservation.revision
                    ):
                        timings["identity_conflicts"] += 1
                        continue
                    # A peer publication is only a hint to check drift first.
                    # Never skip locked resolution on the path to staging.
                    drift_first = (
                        manager.reserve_plans and epoch != manager._candidate_epoch
                    )
                    if not drift_first:
                        current, decisions = await manager.resolve(original)
                        timings["resolve"] += perf_counter() - held
                        if current != resolved:
                            timings["identity_conflicts"] += 1
                            if manager.reserve_plans:
                                retry_snapshot = (current, None)
                            continue
                    stamp = perf_counter()
                    latest = await Snapshot.read(plan.names, plan.pairs, options)
                    timings["validation_read"] += perf_counter() - stamp
                    if plan.base != latest:
                        stamp = perf_counter()
                        contested.update(
                            plan.base.changed_endpoints(latest, plan.pairs, timings)
                        )
                        repaired = None
                        if (
                            manager.reserve_plans
                            and plan.base.nodes.keys() == latest.nodes.keys()
                        ):
                            repaired = await plan.repair(latest, summaries, warmed)
                        timings["repair_time"] += perf_counter() - stamp
                        if (
                            repaired is None
                            or repaired.domains(manager, original) != (stripes, names)
                            or (
                                reservation
                                and not _identity_labels(repaired, original, names)
                                <= reservation.labels
                            )
                        ):
                            timings["snapshot_conflicts"] += 1
                            retry_snapshot = (resolved, latest)
                            if drift_first:
                                timings["deferred_resolves"] += 1
                                if attempt == 0:
                                    # A new or missing endpoint may redirect
                                    # other names. Resolve outside the locks
                                    # before replaying against a new domain.
                                    if plan.base.nodes.keys() != latest.nodes.keys():
                                        retry_snapshot = None
                                    await claim_all(defer=True)
                                    retain = True
                                    timings["retained_turns"] += 1
                            continue
                        plan = repaired
                        timings["snapshot_repairs"] += 1
                    if drift_first:
                        stamp = perf_counter()
                        current, decisions = await manager.resolve(original)
                        timings["resolve"] += perf_counter() - stamp
                        if current != resolved:
                            timings["identity_conflicts"] += 1
                            retry_snapshot = (current, None)
                            continue
                    await manager._check_cancel(options)
                    if (
                        reservation
                        and manager.snapshot()["revision"] != reservation.revision
                    ):
                        timings["identity_conflicts"] += 1
                        continue
                    if hook:
                        await hook(original, resolved, decisions)
                    with manager.changing_candidates():
                        started = perf_counter()
                        await operate.merge_nodes_and_edges(
                            chunk_results=resolved, prepared_merge=plan, **options
                        )
                        timings["merge_nodes_and_edges"] = perf_counter() - started
                        started = perf_counter()
                        await manager.sync_candidates(resolved)
                        timings["sync_candidates"] = perf_counter() - started
                    return manager.merge_stats(decisions, timings)
                finally:
                    timings["lock_held"] += perf_counter() - held
    raise RuntimeError("Graph merge inputs remained unstable; retry the document")
