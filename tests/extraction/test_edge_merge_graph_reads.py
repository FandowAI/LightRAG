"""Graph reads which decide whether a merge creates or extends a relation."""

from unittest.mock import AsyncMock

import pytest

from lightrag.base import BaseGraphStorage
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.operate import _merge_edges_then_upsert

from .test_edge_weight_reprocess import _cfg, _edge_graph_with_nodes, _MemKV, _rel


@pytest.mark.offline
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("single_read", [False, True])
async def test_merge_reads_edge_using_backend_capability(existing, single_read):
    graph = await _edge_graph_with_nodes()
    graph.supports_single_read_edge_merge = single_read
    if existing:
        await graph.upsert_edge("A", "B", _rel("c1", weight=3))
    graph.has_edge = AsyncMock(wraps=graph.has_edge)
    graph.get_edge = AsyncMock(wraps=graph.get_edge)

    await _merge_edges_then_upsert("A", "B", [_rel("c2")], graph, None, None, _cfg())

    if single_read:
        graph.has_edge.assert_not_awaited()
    else:
        graph.has_edge.assert_awaited_once_with("A", "B")
    if existing or single_read:
        graph.get_edge.assert_awaited_once_with("A", "B")
    else:
        graph.get_edge.assert_not_awaited()
    edge = graph.edges[("A", "B")]
    assert edge["source_id"].split(GRAPH_FIELD_SEP) == (
        ["c1", "c2"] if existing else ["c2"]
    )
    assert edge["weight"] == (4 if existing else 1)


@pytest.mark.offline
async def test_merge_propagates_edge_read_failure_before_any_write():
    graph = await _edge_graph_with_nodes()
    graph.supports_single_read_edge_merge = True
    await graph.upsert_edge("A", "B", _rel("c1", weight=3))
    graph.get_edge = AsyncMock(side_effect=ConnectionError("graph read failed"))
    graph.upsert_node = AsyncMock()
    graph.upsert_edge = AsyncMock()
    tracking = _MemKV()
    vectors = AsyncMock()

    with pytest.raises(ConnectionError, match="graph read failed"):
        await _merge_edges_then_upsert(
            "A",
            "B",
            [_rel("c2")],
            graph,
            vectors,
            vectors,
            _cfg(),
            relation_chunks_storage=tracking,
            entity_chunks_storage=tracking,
        )

    graph.upsert_node.assert_not_awaited()
    graph.upsert_edge.assert_not_awaited()
    assert tracking.data == {}
    assert vectors.mock_calls == []


@pytest.mark.offline
def test_neo4j_enables_single_read_edge_merge():
    pytest.importorskip("neo4j")
    from lightrag.kg.neo4j_impl import Neo4JStorage

    assert BaseGraphStorage.supports_single_read_edge_merge is False
    assert Neo4JStorage.supports_single_read_edge_merge is True
