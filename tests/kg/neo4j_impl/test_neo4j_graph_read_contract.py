"""Read-path contract Neo4JStorage shares with the other graph backends.

``get_node_edges`` must return None for a node that does not exist and ``[]``
for one that exists with no relations. Answering ``[]`` for both makes a
deleted entity indistinguishable from an isolated one, which is the whole point
of the ``list | None`` return type in BaseGraphStorage.
"""

import pytest

from lightrag.kg.neo4j_impl import Neo4JStorage


pytestmark = pytest.mark.offline


@pytest.mark.asyncio
async def test_batch_publication_rejects_missing_edge_before_commit():
    from types import SimpleNamespace
    from contextlib import asynccontextmanager

    committed = []

    class Tx:
        async def run(self, query, **params):
            return _FakeResult([])

    class Session:
        async def execute_write(self, work):
            await work(Tx())
            committed.append(True)

    @asynccontextmanager
    async def session(**kwargs):
        yield Session()

    graph = SimpleNamespace(
        _driver=SimpleNamespace(session=session),
        _DATABASE="test",
        _get_workspace_label=lambda: "ws",
    )
    with pytest.raises(RuntimeError, match="edge"):
        await Neo4JStorage.publish_merge_batch(
            graph, [("A", {"entity_id": "A"})], [("A", "absent", {})]
        )
    assert not committed


class _FakeNode(dict):
    """Neo4j node stand-in: property access via .get(), truthy when populated."""


class _FakeResult:
    def __init__(self, records):
        self._records = list(records)
        self.consumed = False

    def __aiter__(self):
        self._iter = iter(self._records)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration

    async def consume(self):
        self.consumed = True
        return None


class _FakeSession:
    def __init__(self, result, calls):
        self._result = result
        self._calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, query, **params):
        self._calls.append((query, params))
        return self._result


class _FakeDriver:
    def __init__(self, result, calls):
        self._result = result
        self._calls = calls

    def session(self, **kwargs):
        return _FakeSession(self._result, self._calls)


def _make_storage(records):
    calls = []
    storage = Neo4JStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace="test",
    )
    storage._driver = _FakeDriver(_FakeResult(records), calls)
    storage._DATABASE = "neo4j"
    return storage, calls


@pytest.mark.asyncio
async def test_identity_projection_preserves_scope_and_duplicate_policy():
    from unittest.mock import AsyncMock

    scope = '{"brand":"A"}'
    storage, calls = _make_storage(
        [
            {"entity_id": "x", "n": {"entity_type": "legacy"}},
            {"entity_id": "x", "n": {"entity_type": "brand"}},
            {
                "entity_id": "y",
                "n": {"entity_id": "y", "entity_resolution_scope": scope},
            },
        ]
    )
    storage.get_node = AsyncMock(return_value={"entity_type": "brand"})
    read = getattr(storage, "get_identity_nodes_batch", storage.get_nodes_batch)
    nodes = await read(["x", "x", "y", "missing"])
    assert nodes["x"]["entity_type"] == "brand"
    assert nodes["y"]["entity_resolution_scope"] == scope
    assert "missing" not in nodes
    query, params = calls[0]
    assert params["node_ids"] == ["x", "y", "missing"]
    assert (
        "n{.entity_id, .entity_type, .identity_scope, .entity_resolution_scope}"
        in query
    )


@pytest.mark.asyncio
async def test_duplicate_graph_ids_reuse_scalar_resolution_policy():
    from unittest.mock import AsyncMock

    storage, calls = _make_storage(
        [
            {"entity_id": "x", "n": {"entity_type": "legacy"}},
            {"entity_id": "x", "n": {"entity_type": "brand"}},
            {"entity_id": "y", "n": {"entity_type": "product"}},
        ]
    )
    storage.get_node = AsyncMock(return_value={"entity_type": "brand"})
    nodes = await storage.get_nodes_batch(["x", "y", "x", "absent"])
    assert calls[0][1]["node_ids"] == ["x", "y", "absent"]
    assert nodes == {"x": {"entity_type": "brand"}, "y": {"entity_type": "product"}}
    storage.get_node.assert_awaited_once_with("x")


@pytest.mark.asyncio
async def test_get_node_edges_returns_none_for_missing_node():
    """Zero rows means the anchor MATCH never bound n: no such node."""
    storage, _ = _make_storage([])

    assert await storage.get_node_edges("NoSuchEntity") is None


@pytest.mark.asyncio
async def test_get_node_edges_returns_empty_list_for_isolated_node():
    """An existing node with no relations still yields one row from the
    OPTIONAL MATCH, with a NULL connected node."""
    storage, _ = _make_storage(
        [{"n": _FakeNode(entity_id="Lonely"), "r": None, "connected": None}]
    )

    assert await storage.get_node_edges("Lonely") == []


@pytest.mark.asyncio
async def test_get_node_edges_returns_connected_pairs():
    storage, _ = _make_storage(
        [
            {
                "n": _FakeNode(entity_id="Alpha"),
                "r": object(),
                "connected": _FakeNode(entity_id="Beta"),
            },
            {
                "n": _FakeNode(entity_id="Alpha"),
                "r": object(),
                "connected": _FakeNode(entity_id="Gamma"),
            },
        ]
    )

    assert await storage.get_node_edges("Alpha") == [
        ("Alpha", "Beta"),
        ("Alpha", "Gamma"),
    ]


@pytest.mark.asyncio
async def test_get_edges_batch_skips_query_for_empty_input():
    storage, calls = _make_storage([])

    assert await storage.get_edges_batch([]) == {}
    assert calls == []


@pytest.mark.asyncio
async def test_get_edges_batch_omits_missing_edges():
    """A failed MATCH emits no row for the missing pair."""
    storage, calls = _make_storage([])

    assert await storage.get_edges_batch([{"src": "A", "tgt": "B"}]) == {}

    query, params = calls[0]
    assert "-[r:DIRECTED]-" in query
    assert params == {"pairs": [{"src": "A", "tgt": "B"}]}


@pytest.mark.asyncio
async def test_get_edges_batch_returns_existing_edge_with_defaults():
    stored_properties = {"weight": 2.0, "description": "A to B"}
    storage, _ = _make_storage(
        [{"src_id": "A", "tgt_id": "B", "edges": [stored_properties]}]
    )

    assert await storage.get_edges_batch([{"src": "A", "tgt": "B"}]) == {
        ("A", "B"): {
            "weight": 2.0,
            "source_id": None,
            "description": "A to B",
            "keywords": None,
        }
    }
    assert stored_properties == {"weight": 2.0, "description": "A to B"}
