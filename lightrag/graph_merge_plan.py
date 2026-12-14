"""Optimistic, document-local merge for a managed Neo4j/Milvus writer.

Run the normal merge rules (including KEEP/FIFO, endpoint repair, summaries
and attribution) on private copies. Nothing except reusable LLM responses
escapes until identity, graph and tracking inputs validate under writer locks.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from zlib import crc32

from lightrag import operate
from lightrag.enterprise_identity import normalize_name
from lightrag.kg.shared_storage import get_storage_keyed_lock
from lightrag.utils import TokenLimitTruncationTally, make_relation_chunk_key


# A search of a type can be affected by an entirely different name. Reserve
# that domain too. Collisions cost concurrency only. The custom-chunk journal
# takes every stripe, in the same order, before taking any GraphDB keys.
IDENTITY_STRIPES = tuple(f"type:{i}" for i in range(128))
_BATCH = 256


def _batches(rows):
    for start in range(0, len(rows), _BATCH):
        yield rows[start : start + _BATCH]


@dataclass
class Snapshot:
    nodes: dict
    edges: dict
    entities: dict
    relations: dict

    @classmethod
    async def read(cls, names, pairs, stores):
        graph = stores["knowledge_graph_inst"]
        nodes, edges = {}, {}
        for batch in _batches(names):
            nodes.update(await graph.get_nodes_batch(batch))
        for batch in _batches(pairs):
            edges.update(
                await graph.get_edges_batch(
                    [{"src": src, "tgt": tgt} for src, tgt in batch]
                )
            )
        keys = [make_relation_chunk_key(*pair) for pair in pairs]
        entities = await stores["entity_chunks_storage"].get_by_ids(names)
        relations = await stores["relation_chunks_storage"].get_by_ids(keys)
        return cls(
            nodes,
            edges,
            dict(zip(names, entities, strict=True)),
            dict(zip(keys, relations, strict=True)),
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


class GraphMergePlan:
    supports_single_read_edge_merge = True

    def __init__(self, resolved, stores):
        names, pairs = operate.collect_kg_merge_candidates(resolved)
        self.names = sorted(names)
        self.pairs = sorted(pairs)
        self.resolved = resolved
        self.stores = stores
        self.truncations = TokenLimitTruncationTally()
        self.nodes = {}
        self.edges = {}
        self.entity_vectors = PendingRows()
        self.relation_vectors = PendingRows()

    async def prepare(self):
        self.base = await Snapshot.read(self.names, self.pairs, self.stores)
        self.entities = PendingRows(self.base.entities)
        self.relations = PendingRows(self.base.relations)
        # Sibling edges must still serialize updates to their shared endpoints,
        # but they never hold the real workspace's locks across an LLM call.
        config = dict(
            self.stores["global_config"],
            workspace=f"plan-{id(self)}",
            _merge_planning=True,
        )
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

    async def get_node(self, name):
        return self.nodes.get(name, self.base.nodes.get(name))

    async def get_edge(self, src, tgt):
        return self.base.edges.get((src, tgt))

    async def upsert_node(self, name, node_data):
        # Neo4j uses SET +=. Copy now: the caller adds a return-only
        # entity_name to its payload immediately after upsert.
        self.nodes[name] = {**(await self.get_node(name) or {}), **node_data}

    async def upsert_edge(self, src, tgt, edge_data):
        self.edges[src, tgt] = dict(edge_data)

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
        await self.entity_vectors.apply(self.stores["entity_vdb"])
        await self.relation_vectors.apply(self.stores["relationships_vdb"])


async def commit_batch(manager, original, options, timings):
    """Discard speculative work on contention; never replay a partially applied plan."""
    hook = options.pop("on_identity_resolved", None)
    graph_namespace = (
        f"{manager.rag.workspace}:GraphDB" if manager.rag.workspace else "GraphDB"
    )
    timings.update(
        admission=0.0, lock_wait=0.0, lock_held=0.0, prepare=0.0, resolve=0.0
    )
    raw_names, _ = operate.collect_kg_merge_candidates(original)
    for attempt in range(4):
        timings["retries"] = attempt
        queued = perf_counter()
        async with manager.planning_slot(exclusive=attempt >= 2):
            timings["admission"] += perf_counter() - queued
            await manager._check_cancel(options)
            started = perf_counter()
            resolved, _ = await manager.resolve(original)
            plan = GraphMergePlan(resolved, options)
            cache = getattr(manager, "vector_cache", None)
            if cache and (extra := set(plan.names) - raw_names):
                await cache.prepare(extra, lambda: manager._check_cancel(options))
            await plan.prepare()
            timings["prepare"] += perf_counter() - started
            stripes, names = plan.domains(manager, original)
            waiting = perf_counter()
            async with (
                manager.lock(stripes),
                get_storage_keyed_lock(names, namespace=graph_namespace),
            ):
                held = perf_counter()
                timings["lock_wait"] += held - waiting
                try:
                    await manager._check_cancel(options)
                    current, decisions = await manager.resolve(original)
                    timings["resolve"] += perf_counter() - held
                    if current != resolved or plan.base != await Snapshot.read(
                        plan.names, plan.pairs, options
                    ):
                        continue
                    await manager._check_cancel(options)
                    if hook:
                        await hook(original, resolved, decisions)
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
