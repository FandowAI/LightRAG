"""Graph reads, name publication, and timing share the document merge lock."""

import sqlite3
from contextlib import asynccontextmanager, closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from lightrag import entity_merge, operate
from lightrag.entity_merge import EntityMergeManager
from lightrag.enterprise_merge import EnterpriseResolver

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


async def test_replacing_aliases_does_not_scan_unrelated_entities(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("ENTITY_IDENTITY_REGISTRY_FILE", raising=False)
    path = tmp_path / "aliases.sqlite3"
    manager = SimpleNamespace(
        workspace="test", rag=None, _connect=lambda: sqlite3.connect(path), _type=str
    )
    resolver = EnterpriseResolver(manager)
    with closing(manager._connect()) as db, db:
        db.executemany(
            "INSERT INTO enterprise_aliases VALUES ('test', ?, ?, 'concept')",
            ((str(i), str(i)) for i in range(5000)),
        )
        db.execute("INSERT INTO enterprise_aliases VALUES ('test','old','A','concept')")

    # Bound SQLite VM work rather than wall time. One indexed replacement
    # fits easily, but a scan of the workspace exceeds this budget.
    def bounded():
        db = sqlite3.connect(path)
        db.set_progress_handler(lambda: 1, 5000)
        return db

    manager._connect = bounded
    await resolver.sync_aliases(["A"], nodes={"A": {"entity_type": "concept"}})
    assert resolver.aliases("old", "concept") == []
    assert resolver.aliases("A", "concept") == ["A"]
    assert resolver.aliases("4000", "concept") == ["4000"]


async def test_name_index_and_enterprise_aliases_share_one_graph_read(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ENTERPRISE_KNOWLEDGE_ENABLED", "true")
    monkeypatch.delenv("ENTITY_IDENTITY_REGISTRY_FILE", raising=False)
    graph = SimpleNamespace(
        get_nodes_batch=AsyncMock(
            return_value={
                "Store": {
                    "entity_type": "organization",
                    "entity_resolution_aliases": '[{"name":"Shop","source_id":"old"}]',
                },
                "Endpoint": {"entity_type": "concept"},
                "Untyped": {"entity_type": "UNKNOWN"},
            }
        ),
    )
    vector = SimpleNamespace(
        index_config=SimpleNamespace(metric_type="COSINE"),
        index_done_callback=AsyncMock(),
        upsert=AsyncMock(),
    )
    rag = SimpleNamespace(
        workspace="test",
        embedding_func=SimpleNamespace(model_name="test", embedding_dim=4),
        vector_db_storage_cls=lambda **_: vector,
        chunk_entity_relation_graph=graph,
    )
    manager = EntityMergeManager(rag, str(tmp_path), "test")
    await manager.enterprise.sync_aliases(
        ["Missing"], nodes={"Missing": {"entity_type": "concept"}}
    )
    assert manager.enterprise.aliases("Missing", "concept") == ["Missing"]

    results = [({"Store": [], "Untyped": []}, {("Missing", "Endpoint"): []})]
    await manager.sync_candidates(results)

    graph.get_nodes_batch.assert_awaited_once()
    assert set(graph.get_nodes_batch.await_args.args[0]) == {
        "Store",
        "Untyped",
        "Endpoint",
        "Missing",
    }
    indexed = vector.upsert.await_args.args[0].values()
    assert {(row["entity_name"], row["entity_type"]) for row in indexed} == {
        ("Store", "organization"),
        ("Endpoint", "concept"),
    }
    vector.index_done_callback.assert_awaited_once_with()
    assert manager.enterprise.aliases("Shop", "organization") == ["Store"]
    assert manager.enterprise.aliases("Missing", "concept") == []


@pytest.mark.parametrize("failure_stage", ["graph_read", "vector_flush"])
async def test_sync_failure_propagates_before_alias_publication(failure_stage):
    manager = EntityMergeManager.__new__(EntityMergeManager)
    read = AsyncMock(return_value={"A": {"entity_type": "concept"}})
    manager.rag = SimpleNamespace(
        chunk_entity_relation_graph=SimpleNamespace(get_nodes_batch=read)
    )
    manager.enterprise = SimpleNamespace(sync_aliases=AsyncMock())
    manager.name_vdb = SimpleNamespace(
        upsert=AsyncMock(), index_done_callback=AsyncMock()
    )
    if failure_stage == "graph_read":
        read.side_effect = RuntimeError(failure_stage)
    else:
        manager.name_vdb.index_done_callback.side_effect = RuntimeError(failure_stage)

    with pytest.raises(RuntimeError, match=failure_stage):
        await manager.sync_candidates([({"A": []}, {})])

    manager.enterprise.sync_aliases.assert_not_awaited()
    if failure_stage == "graph_read":
        manager.name_vdb.upsert.assert_not_awaited()
        manager.name_vdb.index_done_callback.assert_not_awaited()


@pytest.mark.parametrize("fail", [False, True])
async def test_merge_reports_lock_and_stage_times_on_success_or_error(
    monkeypatch, fail
):
    manager = EntityMergeManager.__new__(EntityMergeManager)
    now = 0
    held = False
    stage_evidence = AsyncMock()
    original = [({"Team alias": []}, {})]
    resolved = [({"Official team": []}, {})]
    decisions = [
        {"reason": "merged", "source": "Team alias", "target": "Official team"}
    ]
    monkeypatch.setattr(entity_merge, "perf_counter", lambda: now)

    @asynccontextmanager
    async def lock():
        nonlocal now, held
        now += 2
        held = True
        try:
            yield
        finally:
            held = False

    async def resolve(results):
        nonlocal now
        assert held
        assert results is original
        now += 3
        return resolved, decisions

    async def merge_graph(**kwargs):
        nonlocal now
        assert held
        stage_evidence.assert_awaited_once_with(original, resolved, decisions)
        assert kwargs["chunk_results"] is resolved
        now += 5
        if fail:
            raise RuntimeError("graph write")

    async def publish(results):
        nonlocal now
        assert held
        now += 7

    manager.lock = lock
    manager.resolve = resolve
    manager.sync_candidates = publish
    monkeypatch.setattr(operate, "merge_nodes_and_edges", merge_graph)
    expected = {"lock_wait": 2, "resolve": 3, "merge_nodes_and_edges": 5}
    kwargs = {"doc_id": "doc-42", "on_identity_resolved": stage_evidence}
    with patch.object(entity_merge.logger, "info") as log:
        if fail:
            with pytest.raises(RuntimeError, match="graph write"):
                await manager.merge(original, **kwargs)
            expected["lock_held"] = 8
        else:
            stats = await manager.merge(original, **kwargs)
            expected.update(sync_candidates=7, lock_held=15)
            assert stats["timings_seconds"] == expected
            assert stats["merged"] == 1

    assert not held
    assert log.call_args.args[1:] == ("doc-42", not fail, expected)
