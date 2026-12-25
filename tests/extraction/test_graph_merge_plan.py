"""Concurrent ingestion against a batch-only graph, including crash boundaries."""

import asyncio
from types import SimpleNamespace

import pytest

from lightrag import operate
from lightrag.entity_merge import EntityMergeManager
from lightrag.exceptions import IndexFlushError
from lightrag.kg.shared_storage import initialize_share_data
from lightrag.pipeline import _PipelineMixin
from lightrag.constants import FULL_DOCS_FORMAT_RAW
from .test_write_ahead_indexes import _MemKV, _OrderLog, _cfg, _chunk_results, _node_dp

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


class Graph:
    def __init__(self, order):
        self.order = order
        self.nodes = {}
        self.edges = {}
        self.writes = []

    async def get_nodes_batch(self, names):
        return {k: dict(self.nodes[k]) for k in names if k in self.nodes}

    async def get_edges_batch(self, pairs):
        return {
            k: dict(self.edges[k])
            for p in pairs
            if (k := (p["src"], p["tgt"])) in self.edges
        }

    async def upsert_nodes_batch(self, rows):
        self.order.add("nodes")
        self.writes.append(len(rows))
        for name, data in rows:
            self.nodes.setdefault(name, {}).update(data)

    async def upsert_edges_batch(self, rows):
        self.order.add("edges")
        for src, tgt, data in rows:
            assert src in self.nodes and tgt in self.nodes
            self.edges[src, tgt] = data


class Vectors(_MemKV):
    async def query_many(self, names, **kwargs):
        return [
            [{**row, "distance": 0.99} for row in self.data.values()] for _ in names
        ]

    async def delete(self, keys):
        for key in keys:
            self.data.pop(key, None)


@pytest.fixture
def worker(tmp_path, monkeypatch):
    initialize_share_data()
    monkeypatch.setenv("ENTERPRISE_KNOWLEDGE_ENABLED", "false")
    order = _OrderLog()
    graph = Graph(order)
    names = Vectors(order, "names")
    names.index_config = SimpleNamespace(metric_type="COSINE")
    rag = SimpleNamespace(
        workspace=tmp_path.name,
        chunk_entity_relation_graph=graph,
        embedding_func=SimpleNamespace(embedding_dim=4),
        vector_db_storage_cls=lambda **kw: names,
    )
    manager = EntityMergeManager(rag, str(tmp_path), rag.workspace)
    manager.batch_merge = True

    async def resolve(rows):
        return rows, []

    manager.resolve = resolve
    options = dict(
        global_config={**_cfg(), "workspace": rag.workspace},
        knowledge_graph_inst=graph,
        pipeline_status={"history_messages": []},
        pipeline_status_lock=asyncio.Lock(),
        entity_vdb=Vectors(order, "entities"),
        relationships_vdb=Vectors(order, "relations"),
        **{
            k + "_storage": _MemKV(order, k)
            for k in (
                "full_entities",
                "full_relations",
                "entity_chunks",
                "relation_chunks",
            )
        },
    )
    return manager, graph, options


async def test_batch_preserves_relation_only_nodes_and_publishes_after_anchors(worker):
    manager, graph, opts = worker

    async def mark():
        graph.order.add("durable")

    await manager.merge(_chunk_results(), doc_id="d", on_anchors_durable=mark, **opts)
    assert graph.writes == [3]
    assert graph.nodes["BOB"]["entity_type"] == "UNKNOWN"
    assert graph.edges["ALICE", "BOB"]["weight"] == 1
    assert opts["entity_chunks_storage"].data["BOB"]["chunk_ids"] == ["c1"]
    assert len(opts["entity_vdb"].data) == 3
    assert len(opts["relationships_vdb"].data) == 1
    events = graph.order.events
    assert events.index("full_entities.flush") < events.index("durable")
    assert events.index("full_relations.flush") < events.index("durable")
    assert events.index("durable") < events.index("nodes") < events.index("edges")
    assert events.index("edges") < events.index("names.flush")


@pytest.mark.parametrize("failure", [False, True])
async def test_snapshot_overlaps_independent_reads_and_drains_on_error(worker, failure):
    from lightrag.graph_merge_plan import Snapshot

    _, graph, opts = worker
    started = set()
    stopped = set()
    ready = asyncio.Event()
    blocked = asyncio.Event()

    def read(key, value):
        async def run(batch):
            started.add(key)
            if len(started) == 4:
                ready.set()
            try:
                await ready.wait()
                if failure:
                    if key == "edges":
                        raise OSError("edge read failed")
                    await blocked.wait()
                return value
            finally:
                stopped.add(key)

        return run

    graph.get_nodes_batch = read("nodes", {"A": {"entity_id": "A"}})
    graph.get_edges_batch = read("edges", {("A", "B"): {"weight": 2}})
    opts["entity_chunks_storage"].get_by_ids = read("entities", [None, {"count": 3}])
    opts["relation_chunks_storage"].get_by_ids = read("relations", [{"count": 2}])
    task = asyncio.create_task(Snapshot.read(["A", "B"], [("A", "B")], opts))
    try:
        await asyncio.wait_for(ready.wait(), 1)
        assert started == {"nodes", "edges", "entities", "relations"}
        if failure:
            with pytest.raises(OSError, match="edge read failed"):
                await asyncio.wait_for(task, 1)
        else:
            result = await asyncio.wait_for(task, 1)
            assert result.entities == {"A": None, "B": {"count": 3}}
            assert list(result.relations.values()) == [{"count": 2}]
            assert result.edges["A", "B"]["weight"] == 2
        assert stopped == started
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_enterprise_competing_names_see_the_first_committed_alias(
    worker, monkeypatch, tmp_path
):
    template, graph, opts = worker
    monkeypatch.setenv("ENTERPRISE_KNOWLEDGE_ENABLED", "true")
    monkeypatch.delenv("ENTITY_IDENTITY_REGISTRY_FILE", raising=False)
    manager = EntityMergeManager(template.rag, str(tmp_path), template.workspace)
    manager.batch_merge = True
    waiting = asyncio.Event()
    release = asyncio.Event()

    async def pause():
        waiting.set()
        await release.wait()

    first = asyncio.create_task(
        manager.merge(
            [({"Team": [_node_dp("Team", "c1")]}, {})],
            doc_id="one",
            on_anchors_durable=pause,
            **opts,
        )
    )
    await asyncio.wait_for(waiting.wait(), 3)
    second = asyncio.create_task(
        manager.merge(
            [({"Group": [_node_dp("Group", "c2")]}, {})], doc_id="two", **opts
        )
    )
    try:
        await asyncio.sleep(0.02)
        assert not graph.nodes
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), 3)
    assert set(graph.nodes) == {"Team"}
    assert opts["entity_chunks_storage"].data["Team"]["chunk_ids"] == ["c1", "c2"]
    assert manager.enterprise.aliases("Group", "person") == ["Team"]


async def test_failed_anchor_publishes_no_tracking_graph_vectors_or_names(worker):
    manager, graph, opts = worker

    async def fail():
        raise OSError("disk full")

    opts["full_relations_storage"].index_done_callback = fail
    with pytest.raises(IndexFlushError):
        await manager.merge(_chunk_results(), doc_id="d", **opts)
    assert not graph.nodes and not graph.edges and not manager.name_vdb.data
    assert not opts["entity_chunks_storage"].data and not opts["entity_vdb"].data


async def test_summary_does_not_hold_writer_locks_or_overwrite_newer_evidence(
    worker, monkeypatch
):
    manager, graph, opts = worker
    graph.nodes["ALICE"] = {
        **_node_dp("ALICE", "base"),
        "entity_id": "ALICE",
        "description": "original",
    }
    started, release = asyncio.Event(), asyncio.Event()
    opts["global_config"]["force_llm_summary_on_merge"] = 2

    async def summarize(kind, name, descriptions, *args, **kw):
        if "slow" in descriptions:
            started.set()
            await release.wait()
        return "|".join(descriptions)

    monkeypatch.setattr(operate, "_summarize_descriptions", summarize)

    async def merge(key):
        row = {**_node_dp("ALICE", key), "description": key}
        await manager.merge([({"ALICE": [row]}, {})], doc_id=key, **opts)

    slow = asyncio.create_task(merge("slow"))
    try:
        await asyncio.wait_for(started.wait(), 3)
        assert not graph.order.events
        await asyncio.wait_for(merge("fast"), 3)
    finally:
        release.set()
        await slow
    assert graph.nodes["ALICE"]["description"] == "original|fast|slow"
    assert opts["entity_chunks_storage"].data["ALICE"]["chunk_ids"] == [
        "base",
        "fast",
        "slow",
    ]


async def test_disjoint_identity_domains_can_commit_concurrently(worker):
    manager, graph, opts = worker
    started, release = asyncio.Event(), asyncio.Event()

    async def pause():
        started.set()
        await release.wait()

    task = asyncio.create_task(
        manager.merge(_chunk_results(), doc_id="a", on_anchors_durable=pause, **opts)
    )
    try:
        await asyncio.wait_for(started.wait(), 3)
        other = {**_node_dp("PLANET", "c2"), "entity_type": "location"}
        await asyncio.wait_for(
            manager.merge([({"PLANET": [other]}, {})], doc_id="b", **opts), 3
        )
        assert "PLANET" in graph.nodes and "ALICE" not in graph.nodes
    finally:
        release.set()
        await task


@pytest.mark.parametrize("similar", [False, True])
async def test_same_type_publication_checks_uncommitted_cosine_candidates(
    worker, similar
):
    import numpy as np
    from contextlib import nullcontext

    manager, graph, opts = worker
    paused, release = asyncio.Event(), asyncio.Event()

    async def pause():
        paused.set()
        await release.wait()

    async def prepare(names, check_cancel=None):
        pass

    async def directions(names):
        matrix = np.asarray(
            [[1, 0] if name == "A" or similar else [0, 1] for name in names],
            dtype=np.float32,
        )
        return matrix, matrix

    manager.vector_cache = SimpleNamespace(
        prepare=prepare,
        pin=nullcontext,
        directions=directions,
    )
    manager.fine_identity = True
    first = asyncio.create_task(
        manager.merge(
            [({"A": [_node_dp("A", "a")]}, {})],
            doc_id="a",
            on_anchors_durable=pause,
            **opts,
        )
    )
    await asyncio.wait_for(paused.wait(), 3)
    second = asyncio.create_task(
        manager.merge([({"B": [_node_dp("B", "b")]}, {})], doc_id="b", **opts)
    )
    try:
        if similar:
            await asyncio.sleep(0.05)
            assert "B" not in graph.nodes
        else:
            await asyncio.wait_for(asyncio.shield(second), 1)
            assert "B" in graph.nodes and "A" not in graph.nodes
    finally:
        release.set()
        await asyncio.gather(first, second)
    assert set(graph.nodes) == {"A", "B"}


async def test_candidate_reuse_ends_at_the_next_publication(worker):
    from lightrag.entity_merge import EntityMergeSettings

    manager, graph, opts = worker
    settings = EntityMergeSettings()
    searches = []
    original = manager.name_vdb.query_many

    async def query(names, **kwargs):
        searches.append(names)
        return await original(names, **kwargs)

    manager.name_vdb.query_many = query

    async def resolve(rows):
        await manager.candidates_many([("other", "person")], settings)
        return rows, []

    manager.resolve = resolve
    for key in ("first", "next"):
        await manager.merge(_chunk_results(key), doc_id=key, **opts)
    assert searches == [["other"], ["other"]]


async def test_candidate_view_rechecks_graph_epoch_and_top_k(worker):
    from lightrag.entity_merge import EntityMergeSettings

    manager, graph, _ = worker
    graph.nodes["A"] = _node_dp("A", "base")
    searches = []

    async def query(names, top_k, **kwargs):
        searches.append(top_k)
        return [[{"entity_name": "A", "entity_type": "person", "distance": 0.95}]]

    manager.name_vdb.query_many = query
    settings = EntityMergeSettings()
    with manager.candidate_view():
        assert await manager.candidates("other", "person", settings)
        graph.nodes["A"]["entity_type"] = "place"
        assert not await manager.candidates("other", "person", settings)
        with manager.changing_candidates():
            assert not await manager.candidates("other", "person", settings)
        graph.nodes["A"]["entity_type"] = "person"
        assert await manager.candidates("other", "person", settings)
        assert await manager.candidates("other", "person", EntityMergeSettings(top_k=3))
    assert searches == [20, 20, 20, 3]


async def test_rolling_drift_keeps_turn_across_one_unlocked_retry(worker):
    """A queued follower must not invalidate a quick repair a second time."""
    manager, graph, opts = worker
    manager.reserve_plans = True
    graph.nodes["HOT"] = {**_node_dp("HOT", "base"), "description": "base"}
    opts["global_config"]["force_llm_summary_on_merge"] = 2
    order = []
    follower = None
    validations = []

    async def follow():
        async with manager.publication_turn(["HOT"], {"turn_wait": 0.0}):
            order.append("follower")

    async def resolve(rows):
        validations.append(True)
        return rows, []

    async def model(prompt, **kwargs):
        if '"base"' in prompt:
            with manager.changing_candidates():
                graph.nodes["HOT"]["description"] = "peer"
            return "base|next"
        else:
            assert '"peer"' in prompt
            assert not manager._publishing
            await asyncio.sleep(0)
            return "peer|next"

    read = graph.get_nodes_batch

    async def queue_follower(names):
        nonlocal follower
        if manager._publication_turns and follower is None:
            follower = asyncio.create_task(follow())
            await asyncio.sleep(0)
        return await read(names)

    async def mark():
        order.append("published")

    graph.get_nodes_batch = queue_follower
    manager.resolve = resolve
    opts["global_config"].update(
        role_llm_funcs={"extract": model}, summary_length_recommended=100
    )
    opts["global_config"]["tokenizer"].truncate_by_token_limit = lambda text, limit: (
        SimpleNamespace(end=len(text))
    )
    row = {**_node_dp("HOT", "next"), "description": "next"}
    result = await asyncio.wait_for(
        manager.merge(
            [({"HOT": [row]}, {})], doc_id="next", on_anchors_durable=mark, **opts
        ),
        3,
    )
    await asyncio.wait_for(follower, 1)
    assert order == ["published", "follower"]
    assert len(validations) == 2
    assert result["timings_seconds"]["retries"] == 1
    assert graph.nodes["HOT"]["description"] == "peer|next"
    assert not manager._publication_turns and not manager._preparing


async def test_settings_change_during_validation_restarts_before_staging(worker):
    from contextlib import nullcontext
    from lightrag.entity_merge import EntityMergeSettings

    manager, graph, opts = worker
    manager.fine_identity = True
    validations = []
    staged = []

    async def noop(*args):
        pass

    manager.vector_cache = SimpleNamespace(
        pin=nullcontext, prepare=noop, directions=noop
    )

    async def resolve(rows):
        validations.append(manager.snapshot()["revision"])
        if len(validations) == 2:
            manager.save(0, EntityMergeSettings(top_k=3))
        return rows, []

    async def stage(*args):
        staged.append(validations[-1])

    manager.resolve = resolve
    result = await manager.merge(
        _chunk_results(), doc_id="revision", on_identity_resolved=stage, **opts
    )
    assert staged == [1]
    assert graph.writes == [3]
    assert result["timings_seconds"]["identity_conflicts"] == 1


async def test_slow_first_retry_lends_hot_key_and_cancellation_releases_ticket(
    worker, monkeypatch
):
    manager, graph, opts = worker
    manager.reserve_plans = True
    monkeypatch.setattr("lightrag.entity_merge._RETRY_GRACE_SECONDS", 0.01)
    retrying, release = asyncio.Event(), asyncio.Event()
    reduce = operate._merge_nodes_then_upsert

    async def node(name, rows, *args, **kwargs):
        if rows[0]["source_id"] == "early":
            if name not in graph.nodes:
                with manager.changing_candidates():
                    graph.nodes[name] = {**_node_dp(name, "base"), "entity_id": name}
            else:
                retrying.set()
                await release.wait()
        return await reduce(name, rows, *args, **kwargs)

    monkeypatch.setattr(operate, "_merge_nodes_then_upsert", node)

    async def merge(doc):
        rows = [({"HOT": [_node_dp("HOT", doc)]}, {})]
        return await manager.merge(rows, doc_id=doc, **opts)

    first = asyncio.create_task(merge("early"))
    try:
        await asyncio.wait_for(retrying.wait(), 2)
        assert len(manager._publication_turns) == 1
        await asyncio.wait_for(merge("next"), 2)
    finally:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    assert opts["entity_chunks_storage"].data["HOT"]["chunk_ids"] == ["base", "next"]
    assert set(opts["full_entities_storage"].data) == {"next"}
    assert set(opts["full_relations_storage"].data) == {"next"}
    assert not manager._preparing and not manager._publication_turns


async def test_new_target_during_first_retry_rebuilds_endpoint_domain(
    worker, monkeypatch
):
    manager, graph, opts = worker
    manager.reserve_plans = True
    reduce = operate._merge_nodes_then_upsert
    prepared = []

    async def node(name, rows, *args, **kwargs):
        prepared.append(name)
        if name == "ALICE" and not graph.nodes:
            with manager.changing_candidates():
                graph.nodes["ALICE"] = {
                    **_node_dp("ALICE", "peer"),
                    "entity_id": "ALICE",
                }
        return await reduce(name, rows, *args, **kwargs)

    async def resolve(rows):
        if "ALICE" not in graph.nodes:
            return rows, []
        nodes, edges = _chunk_results()[0]
        row = nodes.pop("ALICE")[0]
        nodes["Alice Jones"] = [{**row, "entity_name": "Alice Jones"}]
        edge = edges.pop(("ALICE", "BOB"))[0]
        edges["Alice Jones", "BOB"] = [{**edge, "src_id": "Alice Jones"}]
        return [(nodes, edges)], []

    async def stage(*args):
        assert any(
            ticket.is_set() and "Alice Jones" in keys
            for ticket, (keys, _) in manager._publication_turns.items()
        )

    manager.resolve = resolve
    monkeypatch.setattr(operate, "_merge_nodes_then_upsert", node)
    result = await manager.merge(
        _chunk_results(), doc_id="moved", on_identity_resolved=stage, **opts
    )
    assert result["timings_seconds"]["retries"] == 1
    assert prepared.count("ALICE") == prepared.count("ACME") == 1
    assert graph.nodes["ALICE"]["source_id"] == "peer"
    assert graph.nodes["Alice Jones"]["source_id"] == "c1"
    assert set(graph.edges) == {("Alice Jones", "BOB")}
    assert opts["full_relations_storage"].data["moved"]["relation_pairs"] == [
        ["Alice Jones", "BOB"]
    ]


async def test_snapshot_retry_reuses_unchanged_reducers_but_keeps_endpoint_deltas(
    worker, monkeypatch
):
    from collections import Counter

    manager, graph, opts = worker
    calls = Counter()
    reduce_node = operate._merge_nodes_then_upsert
    reduce_edge = operate._merge_edges_then_upsert

    async def node(name, *args, **kwargs):
        calls[name] += 1
        return await reduce_node(name, *args, **kwargs)

    async def edge(src, tgt, *args, **kwargs):
        calls[src, tgt] += 1
        return await reduce_edge(src, tgt, *args, **kwargs)

    monkeypatch.setattr(operate, "_merge_nodes_then_upsert", node)
    monkeypatch.setattr(operate, "_merge_edges_then_upsert", edge)
    validations = 0

    async def resolve(rows):
        nonlocal validations
        validations += 1
        if validations == 2:
            graph.nodes["ACME"] = {**_node_dp("ACME", "other"), "entity_id": "ACME"}
        return rows, []

    manager.resolve = resolve
    await manager.merge(_chunk_results(), doc_id="retry", **opts)
    assert calls == {"ACME": 2, "ALICE": 1, ("ALICE", "BOB"): 1}
    assert opts["entity_chunks_storage"].data["ACME"]["chunk_ids"] == ["other", "c1"]
    # Reuse the locked conflict snapshot, but still validate again before publish.
    assert validations == 3
    assert opts["entity_chunks_storage"].data["BOB"]["chunk_ids"] == ["c1"]
    assert len(opts["entity_vdb"].data) == 3
    assert graph.edges["ALICE", "BOB"]["weight"] == 1


async def test_sparse_retry_schedules_only_dirty_dependencies(worker, monkeypatch):
    from lightrag.graph_merge_plan import GraphMergePlan

    manager, graph, opts = worker
    scheduled = []
    reduce = GraphMergePlan.reduce

    async def observe(self, names, rows, status_logger):
        scheduled.append(names)
        return await reduce(self, names, rows, status_logger)

    monkeypatch.setattr(GraphMergePlan, "reduce", observe)
    validations = 0

    async def resolve(rows):
        nonlocal validations
        validations += 1
        if validations == 2:
            scheduled.clear()
            graph.nodes["BOB"] = {**_node_dp("BOB", "peer"), "entity_id": "BOB"}
        return rows, []

    manager.resolve = resolve
    rows = _chunk_results()
    rows[0][1]["ACME", "Z"] = [dict(rows[0][1]["ALICE", "BOB"][0], source_id="c2")]
    await manager.merge(rows, doc_id="retry", **opts)
    assert scheduled == [("ALICE", "BOB")]
    assert opts["entity_chunks_storage"].data["BOB"]["chunk_ids"] == ["peer", "c1"]
    assert opts["entity_chunks_storage"].data["Z"]["chunk_ids"] == ["c2"]
    assert set(graph.edges) == {("ALICE", "BOB"), ("ACME", "Z")}
    assert len(opts["relationships_vdb"].data) == 2
    assert opts["full_entities_storage"].data["retry"]["count"] == 4


async def test_tracking_drift_replays_both_endpoints_without_another_plan(worker):
    manager, graph, opts = worker
    manager.reserve_plans = True
    await manager.merge(_chunk_results("base"), doc_id="base", **opts)
    tracking = opts["entity_chunks_storage"].data
    relations = opts["relation_chunks_storage"].data
    key = next(iter(relations))
    calls = 0

    async def resolve(rows):
        nonlocal calls
        calls += 1
        if calls == 2:
            for store, name in (
                (tracking, "ALICE"),
                (tracking, "BOB"),
                (relations, key),
            ):
                store[name] = {"chunk_ids": ["base", "peer"], "count": 2}
        return rows, []

    manager.resolve = resolve
    result = await manager.merge(_chunk_results("next"), doc_id="next", **opts)
    for record in (tracking["ALICE"], tracking["BOB"], relations[key]):
        assert record["chunk_ids"] == ["base", "peer", "next"]
    assert graph.edges["ALICE", "BOB"]["weight"] >= 3
    assert result["timings_seconds"]["retries"] == 0
    assert result["timings_seconds"]["snapshot_repairs"] == 1


@pytest.mark.parametrize("conflicts", [2, 4])
async def test_repeated_summary_conflict_never_stops_unrelated_publication(
    worker, conflicts, monkeypatch
):
    monkeypatch.setattr("lightrag.entity_merge._RETRY_GRACE_SECONDS", 0.05)
    manager, graph, opts = worker
    manager.reserve_plans = True
    manager.configure_planners(3)
    opts["global_config"].update(
        force_llm_summary_on_merge=2, summary_length_recommended=100
    )
    opts["global_config"]["tokenizer"].truncate_by_token_limit = lambda text, limit: (
        SimpleNamespace(end=len(text))
    )
    graph.nodes["HOT"] = {**_node_dp("HOT", "base"), "description": "version 0"}
    entered, release = asyncio.Event(), asyncio.Event()
    prompts = []

    async def model(prompt, **kwargs):
        prompts.append(prompt)
        if len(prompts) <= conflicts:
            graph.nodes["HOT"]["description"] = f"version {len(prompts)}"
        else:
            entered.set()
            await release.wait()
        return "combined"

    opts["global_config"]["role_llm_funcs"] = {"extract": model}

    async def merge(name, doc):
        nodes = {name: [_node_dp(name, doc)]}
        if doc == "hot" and conflicts == 2:
            # A stable co-occurrence must not be fenced during the HOT summary.
            nodes["COLD"] = [_node_dp("COLD", doc)]
        return await manager.merge([(nodes, {})], doc_id=doc, **opts)

    hot = asyncio.create_task(merge("HOT", "hot"))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert f"version {conflicts}" in prompts[-1]
        await asyncio.wait_for(merge("COLD", "cold"), 3)
        assert "COLD" in graph.nodes and "hot" not in opts["full_entities_storage"].data
    finally:
        release.set()
        await asyncio.wait_for(hot, 3)
    assert graph.nodes["HOT"]["description"] == "combined"
    assert opts["entity_chunks_storage"].data["HOT"]["chunk_ids"] == ["base", "hot"]
    if conflicts == 2:
        assert opts["entity_chunks_storage"].data["COLD"]["chunk_ids"] == [
            "cold",
            "hot",
        ]


async def test_short_preparation_keeps_its_turn_then_lends_only_stable_keys(
    worker, monkeypatch
):
    monkeypatch.setattr("lightrag.entity_merge._RETRY_GRACE_SECONDS", 0.05)
    manager, _, _ = worker
    times = {"turn_wait": 0.0}
    entered = []

    async def follow(key):
        async with manager.publication_turn([key], times):
            entered.append(key)

    async with manager.publication_turn(
        ["A", "B"], times, preparing={"A"}
    ) as claim_all:
        hot = asyncio.create_task(follow("A"))
        stable = asyncio.create_task(follow("B"))
        await asyncio.sleep(0)
        assert not entered
        await asyncio.wait_for(stable, 3)
        assert entered == ["B"]
        await claim_all()
        assert not hot.done()
    await asyncio.wait_for(hot, 1)
    assert entered == ["B", "A"]
    assert not manager._publication_turns


async def test_crossing_retries_release_partial_turn_before_waiting(
    worker, monkeypatch
):
    monkeypatch.setattr("lightrag.entity_merge._RETRY_GRACE_SECONDS", 0.05)
    manager, _, _ = worker
    ready = {key: asyncio.Event() for key in ("A", "B")}
    published = []
    times = {"turn_wait": 0.0}

    async def publish(key, pair):
        async with manager.publication_turn(pair, times, preparing={key}) as claim_all:
            ready[key].set()
            await ready["B" if key == "A" else "A"].wait()
            await claim_all()
            published.append(key)
            await asyncio.sleep(0)
            assert published[-1] == key

    await asyncio.wait_for(
        asyncio.gather(publish("A", ["A", "B"]), publish("B", ["B", "C"])), 3
    )
    assert sorted(published) == ["A", "B"]
    assert not manager._publication_turns


async def test_waiting_publisher_does_not_block_an_uncontended_endpoint(worker):
    manager, _, opts = worker
    entered = asyncio.Event()
    timings = {"turn_wait": 0.0}

    async def publish():
        async with manager.publication_turn(["A", "B"], timings):
            entered.set()

    async with manager.publication_turn(["A"], timings):
        pending = asyncio.create_task(publish())
        try:
            await asyncio.sleep(0)
            assert not entered.is_set()
            await asyncio.wait_for(
                manager.merge([({"B": [_node_dp("B", "b")]}, {})], doc_id="b", **opts),
                1,
            )
            assert not entered.is_set()
        finally:
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
    assert not manager._publication_turns
    await asyncio.wait_for(publish(), 1)
    assert entered.is_set()


async def test_overlapping_publishers_cannot_starve_an_older_pair(worker):
    manager, _, _ = worker
    times = {"turn_wait": 0.0}
    order = []

    async def publish(*names):
        async with manager.publication_turn(names, times):
            order.append(names)

    async with manager.publication_turn(["A"], times):
        pair = asyncio.create_task(publish("A", "B"))
        await asyncio.sleep(0)
        for _ in range(8):
            await asyncio.wait_for(publish("B"), 1)
        late = asyncio.create_task(publish("B"))
        await asyncio.sleep(0)
        await asyncio.wait_for(publish("C"), 1)
    await asyncio.wait_for(asyncio.gather(pair, late), 1)
    assert order[-3:] == [("C",), ("A", "B"), ("B",)]


@pytest.mark.parametrize("refed", [False, True])
async def test_keep_hotspot_revalidates_concurrent_tracking_changes(worker, refed):
    import json

    manager, graph, opts = worker
    manager.reserve_plans = True
    opts["global_config"]["max_source_ids_per_entity"] = 1
    graph.nodes["ALICE"] = {**_node_dp("ALICE", "base"), "entity_id": "ALICE"}
    tracking = opts["entity_chunks_storage"].data
    tracking["ALICE"] = {"chunk_ids": ["base"], "count": 1}
    validations = 0

    async def resolve(rows):
        nonlocal validations
        validations += 1
        if validations == 2:
            ids = ["base", "peer", "c1"] if refed else ["base", "peer"]
            tracking["ALICE"] = {"chunk_ids": ids, "count": len(ids)}
            graph.nodes["ALICE"]["enterprise_knowledge"] = (
                '[{"source_id":"peer","record":{"fact":1}}]'
            )
        return rows, []

    manager.resolve = resolve
    rows = _chunk_results()
    rows[0][0]["ALICE"][0]["aliases"] = ["Al"]
    rows[0][0]["ALICE"][0]["description"] = "new evidence"
    rows[0][1]["ALICE", "BOB"][0]["source_id"] = "edge"
    result = await manager.merge(rows, doc_id="append", **opts)
    assert tracking["ALICE"]["chunk_ids"] == ["base", "peer", "c1", "edge"]
    assert graph.nodes["ALICE"]["source_id"] == "base"
    node = graph.nodes["ALICE"]
    assert json.loads(node["enterprise_knowledge"])[0]["source_id"] == "peer"
    assert json.loads(node["entity_resolution_aliases"])[0]["name"] == "Al"
    assert ("new evidence" in node["description"]) is refed
    assert graph.edges["ALICE", "BOB"]["source_id"] == "edge"
    assert validations == 2
    timing = result["timings_seconds"]
    assert timing["changed_nodes"] == timing["changed_entity_sources"] == 1
    assert timing["snapshot_repairs"] == 1


async def test_hot_followers_refresh_in_turn_instead_of_racing(worker, monkeypatch):
    manager, graph, opts = worker
    manager.reserve_plans = True
    started = [asyncio.Event() for _ in range(3)]
    release = [asyncio.Event() for _ in range(3)]
    cold = [asyncio.Event() for _ in range(3)]
    original = operate._merge_nodes_then_upsert

    async def node(name, rows, *args, **kwargs):
        i = int(rows[0]["source_id"])
        if name == "HOT":
            started[i].set()
            await release[i].wait()
        else:
            cold[i].set()
        return await original(name, rows, *args, **kwargs)

    monkeypatch.setattr(operate, "_merge_nodes_then_upsert", node)
    tasks = []
    try:
        for i in range(3):
            doc = str(i)
            rows = {n: [_node_dp(n, doc)] for n in ("HOT", "cold" + doc)}
            tasks.append(
                asyncio.create_task(manager.merge([(rows, {})], doc_id=doc, **opts))
            )
            await asyncio.wait_for(cold[i].wait(), 2)
        release[0].set()
        await asyncio.wait_for(started[1].wait(), 2)
        await asyncio.sleep(0.02)
        assert not started[2].is_set()
    finally:
        for event in release:
            event.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks), 3)
    assert all(r["timings_seconds"]["retries"] == 0 for r in results)
    assert set(graph.nodes) == {"HOT", "cold0", "cold1", "cold2"}
    assert opts["entity_chunks_storage"].data["HOT"]["chunk_ids"] == ["0", "1", "2"]
    assert not manager._preparing


@pytest.mark.parametrize("cancel", [True, False])
async def test_identical_summary_cancellation_is_local_to_one_document(
    worker, monkeypatch, cancel
):
    manager, graph, opts = worker
    started, release = asyncio.Event(), asyncio.Event()
    calls = []
    second_prompt = asyncio.Event()

    async def fits(rows, **kwargs):
        if started.is_set():
            second_prompt.set()
        return rows

    monkeypatch.setattr(operate, "atruncate_list_by_token_size", fits)

    async def model(prompt, **kwargs):
        calls.append(prompt)
        started.set()
        await release.wait()
        return "combined"

    opts["global_config"].update(
        force_llm_summary_on_merge=2,
        role_llm_funcs={"extract": model},
        summary_length_recommended=100,
    )
    graph.nodes["A"] = {**_node_dp("A", "original"), "description": "base"}

    async def merge(doc):
        await manager.merge([({"A": [_node_dp("A", doc)]}, {})], doc_id=doc, **opts)

    first = asyncio.create_task(merge("cancelled"))
    await asyncio.wait_for(started.wait(), 2)
    second = asyncio.create_task(merge("kept"))
    await asyncio.wait_for(second_prompt.wait(), 2)
    try:
        if cancel:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
    finally:
        release.set()
        await asyncio.wait_for(second, 2)
    if not cancel:
        await first
        assert calls.count(calls[0]) == 1
    else:
        assert len(calls) == 2
    assert graph.nodes["A"]["description"] == "combined"
    sources = opts["entity_chunks_storage"].data["A"]["chunk_ids"]
    assert sources[0] == "original"
    assert sorted(sources[1:]) == (["kept"] if cancel else ["cancelled", "kept"])


@pytest.mark.parametrize("changed", [False, True])
async def test_retry_memo_depends_on_exact_summary_input(worker, changed):
    manager, graph, opts = worker
    graph.nodes["A"] = {**_node_dp("A", "base"), "description": "original"}
    calls = []
    validations = 0

    async def resolve(rows):
        nonlocal validations
        validations += 1
        if validations == 2:
            graph.nodes["A"]["file_path"] = "updated.txt"
            if changed:
                graph.nodes["A"]["description"] = "updated"
        return rows, []

    async def model(prompt, **kwargs):
        calls.append(prompt)
        return "latest" if "updated" in prompt else "combined"

    manager.resolve = resolve
    opts["global_config"]["tokenizer"].truncate_by_token_limit = lambda text, limit: (
        SimpleNamespace(end=len(text))
    )
    opts["global_config"].update(
        force_llm_summary_on_merge=2,
        role_llm_funcs={"extract": model},
        summary_length_recommended=100,
    )
    await manager.merge([({"A": [_node_dp("A", "next")]}, {})], doc_id="next", **opts)
    assert validations == 3
    assert len(calls) == (2 if changed else 1)
    assert graph.nodes["A"]["description"] == ("latest" if changed else "combined")
    assert "updated.txt" in graph.nodes["A"]["file_path"]


async def test_reserved_name_waits_but_independent_reducer_runs(worker, monkeypatch):
    manager, graph, opts = worker
    manager.reserve_plans = True
    opts["global_config"]["llm_model_max_async"] = 1
    started, release, independent = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = operate._merge_nodes_then_upsert
    seen = []

    async def node(name, rows, *args, **kwargs):
        if rows[0]["source_id"] == "first":
            if name == "HOT":
                started.set()
                await release.wait()
        elif name == "OTHER":
            independent.set()
        else:
            seen.append(name)
        return await original(name, rows, *args, **kwargs)

    monkeypatch.setattr(operate, "_merge_nodes_then_upsert", node)

    async def run(doc, names):
        nodes = {n: [_node_dp(n, doc)] for n in names}
        await manager.merge([(nodes, {})], doc_id=doc, **opts)

    first = asyncio.create_task(run("first", ["HOT", "HOT2"]))
    await asyncio.wait_for(started.wait(), 3)
    second = asyncio.create_task(run("second", ["HOT", "HOT2", "OTHER"]))
    try:
        await asyncio.wait_for(independent.wait(), 3)
        assert not seen
    finally:
        release.set()
        await asyncio.gather(first, second)
    assert sorted(seen) == ["HOT", "HOT2"]
    assert opts["entity_chunks_storage"].data["HOT"]["chunk_ids"] == ["first", "second"]


async def test_slow_peer_does_not_hold_first_or_retry_for_a_model_round(
    worker, monkeypatch
):
    from lightrag import graph_merge_plan

    manager, graph, opts = worker
    manager.reserve_plans = True
    clock = 0
    validations = 0

    async def resolve(rows):
        nonlocal validations
        validations += 1
        if validations == 2:
            graph.nodes["A"] = {**_node_dp("A", "peer"), "entity_id": "A"}
        return rows, []

    async def advance_clock(_):
        nonlocal clock
        clock += 21

    manager.resolve = resolve
    monkeypatch.setattr(graph_merge_plan, "perf_counter", lambda: clock)
    monkeypatch.setattr(manager, "_check_cancel", advance_clock)
    async with graph_merge_plan._planning_names(manager) as reserve:
        reserve(["A"])
        result = await asyncio.wait_for(
            manager.merge(
                [({"A": [_node_dp("A", "next")]}, {})], doc_id="next", **opts
            ),
            3.5,
        )
    assert result["timings_seconds"]["peer_timeouts"] == 2
    assert opts["entity_chunks_storage"].data["A"]["chunk_ids"] == ["peer", "next"]


async def test_vectors_overlap_slow_reducers_and_finish_before_anchors(
    worker, monkeypatch
):
    from contextlib import nullcontext

    manager, graph, opts = worker
    warmed = set()
    ready = asyncio.Event()
    original = operate._merge_edges_then_upsert

    async def edge(*args, **kwargs):
        await asyncio.wait_for(ready.wait(), 2)
        return await original(*args, **kwargs)

    async def noop(*args):
        pass

    async def warm(rows, check_cancel):
        assert not graph.nodes and not opts["full_entities_storage"].data
        warmed.update(row["content"] for row in rows)
        ready.set()

    monkeypatch.setattr(operate, "_merge_edges_then_upsert", edge)
    manager.fine_identity = True
    manager.vector_cache = SimpleNamespace(
        prepare=noop, directions=noop, pin=nullcontext, warm_publication=warm
    )
    rows = _chunk_results()
    # A small document can fill one actual embedding batch but never reach 64.
    manager.vector_cache.batch_size = 16
    for i in range(16):
        name = f"extra{i}"
        rows[0][0][name] = [_node_dp(name, "c1")]
    await manager.merge(rows, doc_id="prefetch", **opts)
    assert len(warmed) >= 20
    assert graph.edges["ALICE", "BOB"]["weight"] == 1


@pytest.mark.parametrize("rolling", [True, False])
async def test_re_resolves_before_staging_alias_evidence(worker, rolling):
    manager, graph, opts = worker
    manager.reserve_plans = rolling
    published = []
    observations = []
    target = "Old"

    async def resolve(rows):
        nonlocal target
        name = target
        observations.append(name)
        target = "Canonical"
        return [({name: [_node_dp(name, "c")]}, {})], [
            {"reason": "merged", "target": name}
        ]

    async def stage(original, resolved, decisions):
        published.append(decisions[0]["target"])

    manager.resolve = resolve
    await manager.merge(
        _chunk_results(), doc_id="d", on_identity_resolved=stage, **opts
    )
    assert published == ["Canonical"]
    assert observations == ["Old"] + ["Canonical"] * (2 if rolling else 3)
    assert set(graph.nodes) == {"Canonical"}
    assert opts["full_entities_storage"].data["d"]["entity_names"] == ["Canonical"]


async def test_queued_rebuilds_yield_to_a_document_between_writes(worker):
    manager, graph, opts = worker
    order = []
    preparing = asyncio.Event()

    async def resolve(rows):
        preparing.set()
        return rows, []

    async def rebuild(number):
        async with manager.lock():
            order.append(number)

    async def mark():
        order.append("publish")

    manager.resolve = resolve
    async with manager.lock():
        queued = [asyncio.create_task(rebuild(i)) for i in range(3)]
        await asyncio.sleep(0)
        doc = asyncio.create_task(
            manager.merge(
                _chunk_results(), doc_id="next", on_anchors_durable=mark, **opts
            )
        )
        await asyncio.wait_for(preparing.wait(), 1)
        assert not order
    await asyncio.wait_for(asyncio.gather(doc, *queued), 3)
    assert order == ["publish", 0, 1, 2]
    assert graph.writes == [3]


async def test_protected_retry_replans_after_peer_changes_identity_in_queue(worker):
    from contextlib import asynccontextmanager

    manager, graph, opts = worker
    manager.reserve_plans = True
    original_turn = manager.publication_turn
    generation = 0
    staged = []

    @asynccontextmanager
    async def behind_peer(*args, **kwargs):
        nonlocal generation
        # The last publisher ahead of this document changes an alias just
        # before admission. No further writer can change it during this turn.
        with manager.changing_candidates():
            generation += 1
        async with original_turn(*args, **kwargs) as claim:
            yield claim

    async def resolve(rows):
        target = f"canonical-{generation}"
        return [({target: [_node_dp(target, "c")]}, {})], [
            {"reason": "merged", "target": target}
        ]

    async def stage(original, resolved, decisions):
        target = decisions[0]["target"]
        assert any(
            ticket.is_set() and target in keys
            for ticket, (keys, _) in manager._publication_turns.items()
        )
        staged.append(target)

    manager.publication_turn = behind_peer
    manager.resolve = resolve
    result = await manager.merge(
        _chunk_results(), doc_id="moving", on_identity_resolved=stage, **opts
    )
    assert result["timings_seconds"]["retries"] == 2
    assert staged == ["canonical-3"]
    assert list(graph.nodes) == staged
    assert opts["full_entities_storage"].data["moving"]["entity_names"] == staged
    assert not manager._publication_turns


async def test_slow_planner_does_not_starve_rebuild_or_lose_its_turn(
    worker, monkeypatch
):
    manager, graph, opts = worker
    preparing = asyncio.Event()
    resume = asyncio.Event()
    monkeypatch.setattr("lightrag.entity_merge._PUBLICATION_WINDOW_SECONDS", 0.02)

    async def resolve(rows):
        preparing.set()
        await resume.wait()
        return rows, []

    async def rebuild():
        async with manager.lock():
            assert not graph.writes

    manager.resolve = resolve
    doc = asyncio.create_task(manager.merge(_chunk_results(), doc_id="slow", **opts))
    await asyncio.wait_for(preparing.wait(), 1)
    await asyncio.wait_for(rebuild(), 1)
    resume.set()
    await asyncio.wait_for(doc, 3)
    assert graph.writes == [3]


async def test_resume_purge_cannot_race_identity_publication(worker):
    manager, graph, opts = worker
    entered = asyncio.Event()

    async def purge(*args, **kwargs):
        entered.set()

    async def clear(*args, **kwargs):
        assert graph.order.events[-2:] == [
            "full_entities.flush",
            "full_relations.flush",
        ]

    async def flush(storages):
        for store in storages:
            await store.index_done_callback()

    rag = SimpleNamespace(
        entity_merge=manager,
        full_entities=opts["full_entities_storage"],
        full_relations=opts["full_relations_storage"],
        _flush_storages=flush,
        _purge_doc_chunks_and_kg=purge,
        _clear_kg_purge_journal=clear,
    )
    status = SimpleNamespace(
        chunks_list=["c"], metadata={"kg_write_state": "graph_mutation_started"}
    )
    async with manager.lock():
        task = asyncio.create_task(
            _PipelineMixin._purge_stale_extraction_if_resuming(
                rag,
                doc_id="d",
                status_doc=status,
                file_path="d.md",
                content_data={"parse_format": FULL_DOCS_FORMAT_RAW, "content": "text"},
                pipeline_status=opts["pipeline_status"],
                pipeline_status_lock=opts["pipeline_status_lock"],
            )
        )
        await asyncio.sleep(0)
        raced = entered.is_set()
    await asyncio.wait_for(task, 3)
    assert entered.is_set() and not raced


async def test_missing_batch_edge_is_not_published_as_a_success(worker):
    manager, graph, opts = worker

    async def no_match(rows):
        # A Neo4j MATCH with a missing endpoint can silently select zero rows.
        pass

    graph.upsert_edges_batch = no_match
    with pytest.raises(RuntimeError, match="edge"):
        await manager.merge(_chunk_results(), doc_id="partial", **opts)
    assert "partial" in opts["full_relations_storage"].data
    assert not manager.name_vdb.data


async def test_cancel_after_summary_discards_unpublished_changes(worker, monkeypatch):
    from lightrag.exceptions import PipelineCancelledException

    manager, graph, opts = worker
    opts["global_config"]["force_llm_summary_on_merge"] = 2
    graph.nodes["ALICE"] = {**_node_dp("ALICE", "original"), "description": "old"}

    async def cancel(*args, **kwargs):
        opts["pipeline_status"]["cancellation_requested"] = True
        return "new"

    monkeypatch.setattr(operate, "_summarize_descriptions", cancel)
    with pytest.raises(PipelineCancelledException):
        await manager.merge(
            [({"ALICE": [_node_dp("ALICE", "c")]}, {})], doc_id="d", **opts
        )
    assert graph.nodes["ALICE"]["description"] == "old"
    assert not graph.order.events


async def test_shared_relation_endpoint_keeps_both_contributions(worker):
    manager, graph, opts = worker
    a = _chunk_results("ca")
    b = _chunk_results("cb")
    b[0][1]["ACME", "BOB"] = b[0][1].pop(("ALICE", "BOB"))
    await asyncio.wait_for(
        asyncio.gather(
            manager.merge(a, doc_id="a", **opts), manager.merge(b, doc_id="b", **opts)
        ),
        5,
    )
    assert set(opts["entity_chunks_storage"].data["BOB"]["chunk_ids"]) == {"ca", "cb"}
    assert set(graph.edges) == {("ALICE", "BOB"), ("ACME", "BOB")}
    assert len(opts["relationships_vdb"].data) == 2


async def test_unstable_identity_fails_closed_instead_of_retrying_forever(worker):
    manager, graph, opts = worker
    count = 0

    async def changed(rows):
        nonlocal count
        count += 1
        name = f"target{count}"
        return [({name: [_node_dp(name, "c")]}, {})], []

    manager.resolve = changed
    with pytest.raises(RuntimeError, match="unstable"):
        await asyncio.wait_for(manager.merge(_chunk_results(), doc_id="d", **opts), 0.5)
    assert not graph.order.events


async def test_cancelled_waiter_does_not_leak_lock_or_publish_stale_data(worker):
    manager, graph, opts = worker
    async with manager.lock():
        task = asyncio.create_task(
            manager.merge(_chunk_results(), doc_id="cancel", **opts)
        )
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not graph.order.events
    await asyncio.wait_for(manager.merge(_chunk_results(), doc_id="next", **opts), 3)
    assert graph.writes == [3]
