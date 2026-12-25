"""Batched name resolution keeps per-name decisions and provenance intact."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lightrag.entity_merge import EntityMergeManager, EntityMergeSettings


def hit(name, score, kind="concept"):
    return {"entity_name": name, "entity_type": kind, "distance": score}


def manager_for(nodes, hits):
    graph = SimpleNamespace(
        has_nodes_batch=AsyncMock(side_effect=lambda names: set(names) & nodes.keys()),
        get_nodes_batch=AsyncMock(
            side_effect=lambda names: {
                name: nodes[name] for name in names if name in nodes
            }
        ),
    )
    manager = EntityMergeManager.__new__(EntityMergeManager)
    manager.configure_planners(1)
    manager.rag = SimpleNamespace(chunk_entity_relation_graph=graph)
    manager.name_vdb = SimpleNamespace(
        query_many=AsyncMock(
            side_effect=lambda names, **kwargs: [hits[name] for name in names]
        )
    )
    manager.snapshot = Mock(return_value={"settings": {"top_k": 7}})
    return manager, graph


@pytest.mark.asyncio
async def test_batch_resolution_preserves_decisions_edges_and_provenance():
    manager, graph = manager_for(
        {
            "Canonical": {"entity_type": " Concept "},
            "Runner": {"entity_type": "concept"},
            "Changed": {"entity_type": "person"},
            "Person": {"entity_type": "person"},
        },
        {
            "Alias": [
                hit("Alias", 1),  # self hit
                hit("Missing", 1),  # stale index entry
                hit("Changed", 1),  # graph type changed
                hit("Wrong index type", 1, "person"),
                hit("Canonical", 0.90),  # exact similarity threshold
            ],
            "Person alias": [hit("Person", 0.98, "person")],
            "Ambiguous": [hit("Runner", 0.91), hit("Canonical", 0.93)],
            "Below": [hit("Canonical", 0.89)],
            "No match": [hit("Alias", 1)],  # new extracted name, absent in graph
        },
    )
    nodes = {
        "Alias": [
            {"entity_type": "concept", "source_id": "chunk-1", "description": "alias"}
        ],
        "Bad": [{"entity_type": "UNKNOWN"}],
        "Person alias": [{"entity_type": "person", "source_id": "chunk-1"}],
        # Exact names use graph identity regardless of extracted type.
        "Canonical": [{"entity_type": "organization", "source_id": "chunk-1"}],
        "Ambiguous": [{"entity_type": "concept"}],
        "Below": [{"entity_type": "concept"}],
        "No match": [{"entity_type": "concept"}],
    }
    edges = {
        ("Alias", "Person alias"): [{"source_id": "chunk-1", "weight": 2}],
        ("Person alias", "Canonical"): [{"source_id": "chunk-2", "weight": 3}],
        ("Canonical", "Canonical"): [{"source_id": "chunk-3"}],
    }
    chunks = [
        (nodes, edges),
        ({"Alias": [{"entity_type": "Concept", "source_id": "chunk-2"}]}, {}),
    ]
    original = deepcopy(chunks)

    resolved, decisions = await manager.resolve(chunks)

    manager.snapshot.assert_called_once_with()
    graph.has_nodes_batch.assert_awaited_once_with(
        [name for name in nodes if name != "Bad"]
    )
    assert manager.name_vdb.query_many.await_count == 2
    concept_call, person_call = manager.name_vdb.query_many.await_args_list
    assert concept_call.args == (["Alias", "Ambiguous", "Below", "No match"],)
    assert concept_call.kwargs == {
        "top_k": 7,
        "filter_expr": 'entity_type == "concept"',
    }
    assert person_call.args == (["Person alias"],)
    assert person_call.kwargs == {"top_k": 7, "filter_expr": 'entity_type == "person"'}
    graph.get_nodes_batch.assert_awaited_once()
    checked = graph.get_nodes_batch.await_args.args[0]
    assert len(checked) == len(set(checked))
    assert set(checked) == {
        "Missing",
        "Changed",
        "Canonical",
        "Runner",
        "Alias",
        "Person",
    }

    assert [d["source"] for d in decisions] == list(nodes)
    assert [d["reason"] for d in decisions] == [
        "merged",
        "invalid_type",
        "merged",
        "exact_name",
        "ambiguous_margin",
        "below_threshold",
        "no_same_type_candidate",
    ]
    assert [d["target"] for d in decisions] == [
        "Canonical",
        None,
        "Person",
        "Canonical",
        None,
        None,
        None,
    ]
    assert decisions[4]["best_score"] == 0.93
    assert resolved[0][0]["Canonical"] == [
        {**nodes["Alias"][0], "entity_name": "Canonical"},
        {**nodes["Canonical"][0], "entity_name": "Canonical"},
    ]
    assert resolved[1][0]["Canonical"][0]["source_id"] == "chunk-2"
    assert resolved[0][1] == {
        ("Canonical", "Person"): [
            {
                "src_id": "Canonical",
                "tgt_id": "Person",
                "source_id": "chunk-1",
                "weight": 2,
            },
            {
                "src_id": "Person",
                "tgt_id": "Canonical",
                "source_id": "chunk-2",
                "weight": 3,
            },
        ]
    }
    assert chunks == original


@pytest.mark.asyncio
async def test_related_names_keep_distinct_endpoints_across_chunks():
    manager, _ = manager_for(
        {"X": {"entity_type": "concept"}},
        {name: [hit("X", 1)] for name in ("A", "B", "C", "D", "E")},
    )

    def nodes(names):
        return {
            name: [{"entity_type": "concept", "description": name}] for name in names
        }

    edges = {("A", "B"): [{"source_id": "one"}], ("C", "X"): [{"source_id": "two"}]}
    resolved, decisions = await manager.resolve(
        [(nodes("ABC"), {}), ({}, edges), (nodes("D"), {}), (nodes("E"), {})]
    )

    assert {d["source"]: d["reason"] for d in decisions} == {
        "A": "separate_relation",
        "B": "separate_relation",
        "C": "separate_relation",
        "D": "merged",
        "E": "merged",
    }
    assert set(resolved[0][0]) == {"A", "B", "C"}
    assert [chunk[0]["X"][0]["description"] for chunk in resolved[2:]] == ["D", "E"]
    for (left, right), records in edges.items():
        assert resolved[1][1][left, right] == [
            {**records[0], "src_id": left, "tgt_id": right}
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("names", [("A", "B"), ("B", "A"), ("A", "X"), ("X", "A")])
async def test_coextracted_names_without_an_edge_stay_distinct(names):
    manager, _ = manager_for(
        {"X": {"entity_type": "concept"}}, {name: [hit("X", 1)] for name in names}
    )
    nodes = {name: [{"entity_type": "concept"}] for name in names}
    resolved, decisions = await manager.resolve([(nodes, {})])
    assert set(resolved[0][0]) == set(names)
    assert all(
        d["reason"] == ("exact_name" if d["source"] == "X" else "separate_coextracted")
        for d in decisions
    )


@pytest.mark.asyncio
async def test_candidate_cache_includes_absences_and_ranking_preserves_hit_order():
    first = {"entity_type": "concept", "source_id": "stored"}
    manager, graph = manager_for(
        {"Second": {"entity_type": "concept"}, "Nonfinite": {"entity_type": "concept"}},
        {
            "x": [
                hit("Second", 0.95),
                hit("First", 0.95),
                hit("Missing", 1),
                hit("Nonfinite", float("inf")),
                hit("Nonfinite", float("nan")),
            ],
            "y": [hit("Missing", 0.99), hit("First", 0.87)],
        },
    )
    graph_nodes = {"First": first}
    requests = [
        ("x", "Concept"),
        ("x", "Concept"),
        ("y", " concept "),
        ("z", "UNKNOWN"),
    ]
    ranked = await manager.candidates_many(
        requests, EntityMergeSettings(), graph_nodes=graph_nodes
    )

    assert list(ranked) == [requests[0], requests[2], requests[3]]
    assert [item["name"] for item in ranked[requests[0]]] == ["Second", "First"]
    assert (
        manager._select(ranked[requests[0]], EntityMergeSettings(margin_threshold=0))
        == "Second"
    )
    assert ranked[requests[2]] == [{"name": "First", "type": "concept", "score": 0.87}]
    assert ranked[requests[3]] == []
    assert graph_nodes["Missing"] is None
    assert graph_nodes["First"] is first
    graph.get_nodes_batch.assert_awaited_once_with(["Second", "Missing", "Nonfinite"])
    manager.name_vdb.query_many.assert_awaited_once_with(
        ["x", "y"], top_k=20, filter_expr='entity_type == "concept"'
    )

    assert (
        await manager.candidates_many(
            requests, EntityMergeSettings(), graph_nodes=graph_nodes
        )
        == ranked
    )
    graph.get_nodes_batch.assert_awaited_once()


@pytest.mark.asyncio
async def test_short_vector_batch_fails_before_any_graph_verification():
    manager, graph = manager_for({}, {})
    manager.name_vdb.query_many = AsyncMock(return_value=[[hit("Canonical", 1)]])
    with pytest.raises(ValueError):
        await manager.candidates_many(
            [("a", "concept"), ("b", "concept")], EntityMergeSettings()
        )
    graph.get_nodes_batch.assert_not_awaited()
