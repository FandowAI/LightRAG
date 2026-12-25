"""Enterprise resolution uses score thresholds while preserving source-owned knowledge."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from lightrag.enterprise_identity import IdentityRegistry
from lightrag.enterprise_knowledge import (
    metadata_for_graph,
    surviving_metadata,
    knowledge_context,
    remap_cached_fragments,
)
from lightrag.entity_merge import EntityMergeManager, EntityMergeSettings
from lightrag.operate import _process_json_extraction_result

pytestmark = pytest.mark.offline

CURRENT = "甲品牌运营部今年需要增加新客，计划先开展小范围测试。"
HISTORY = "甲品牌运营部去年负责线上经营，先测试再扩大投入。"


class Graph:
    def __init__(self, nodes=None):
        self.nodes = nodes or {}

    async def get_node(self, name):
        return self.nodes.get(name)

    async def has_node(self, name):
        return name in self.nodes

    async def upsert_node(self, name, node_data):
        self.nodes[name] = node_data

    async def get_all_nodes(self):
        raise AssertionError("Production identity checks must not scan the graph")


class Vectors:
    def __init__(self, **kwargs):
        self.index_config = SimpleNamespace(metric_type="COSINE")
        self.hits = []
        self.upserts = []

    async def query(self, *args, **kwargs):
        return self.hits

    async def upsert(self, records):
        self.upserts.append(records)

    async def index_done_callback(self):
        pass

    async def delete(self, ids):
        pass


def node(name="运营部", source="new", scope=None):
    return {
        "entity_name": name,
        "entity_type": "组织与部门",
        "source_id": source,
        "description": CURRENT,
        "file_path": "meeting.md",
        "identity_scope": scope or {"brand": "甲品牌"},
    }


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("ENTERPRISE_KNOWLEDGE_ENABLED", "true")
    monkeypatch.delenv("ENTITY_IDENTITY_REGISTRY_FILE", raising=False)
    rag = SimpleNamespace(
        workspace="test",
        vector_db_storage_cls=Vectors,
        embedding_func=SimpleNamespace(model_name="test", embedding_dim=4),
        chunk_entity_relation_graph=Graph(
            {"运营部": {**node(source="old"), "description": HISTORY}}
        ),
        role_llm_funcs={
            "extract": AsyncMock(
                side_effect=AssertionError("Identity resolution must not call an LLM")
            )
        },
        text_chunks=SimpleNamespace(
            get_by_ids=AsyncMock(
                side_effect=AssertionError(
                    "Similarity resolution must not read evidence chunks"
                )
            )
        ),
    )
    result = EntityMergeManager(rag, str(tmp_path), "test")
    result.name_vdb.hits = [
        {"entity_name": "运营部", "entity_type": "组织与部门", "distance": 0.99}
    ]
    return result


def results(name="运营中心", scope=None):
    return [
        (
            {name: [node(name, scope=scope)]},
            {("运营中心", "工具"): [{"description": "Uses a tool"}]},
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("with_edge", [False, True])
@pytest.mark.parametrize("second", ["Other team", "运营部"])
async def test_conflicting_vector_matches_preserve_distinct_names(
    manager, second, with_edge, reverse
):
    first = "First team"
    names = [first, second]
    if reverse:
        names.reverse()
    nodes = {name: [node(name)] for name in names}
    edges = {(first, second): [{"source_id": "original"}]} if with_edge else {}
    rewritten, decisions = await manager.resolve([(nodes, edges)])
    assert set(rewritten[0][0]) == set(names)
    reason = "separate_relation" if with_edge else "separate_coextracted"
    assert all(d["reason"] == reason for d in decisions if d["source"] != "运营部")
    if with_edge:
        assert rewritten[0][1][tuple(sorted(names))] == [
            {"src_id": first, "tgt_id": second, "source_id": "original"}
        ]


@pytest.mark.asyncio
async def test_unrelated_names_in_separate_chunks_can_share_a_target(manager):
    chunks = [({name: [node(name)]}, {}) for name in ("First team", "Second team")]
    rewritten, decisions = await manager.resolve(chunks)
    assert all(set(nodes) == {"运营部"} for nodes, _ in rewritten)
    assert all(d["reason"] == "merged" for d in decisions)


@pytest.mark.asyncio
async def test_relation_in_another_chunk_blocks_both_vector_matches(manager):
    names = ("First team", "Second team")
    chunks = [({name: [node(name)]}, {}) for name in names]
    chunks.append(({}, {names: [{"source_id": "relationship"}]}))
    rewritten, decisions = await manager.resolve(chunks)
    assert [d["target"] for d in decisions] == list(names)
    assert all(d["reason"] == "separate_relation" for d in decisions)
    assert rewritten[-1][1][names][0]["source_id"] == "relationship"


@pytest.mark.asyncio
async def test_batched_committed_reads_keep_provisional_order_and_source_edges(manager):
    graph = manager.rag.chunk_entity_relation_graph
    graph.nodes.clear()
    graph.get_nodes_batch = AsyncMock(return_value={})
    manager.name_vdb.query_many = AsyncMock(return_value=[[], [], []])
    first = node("物流部", source="a")
    second = {**node("物流中心", source="b"), "aliases": ["物流部"]}
    third = {
        **node("外地仓运", source="c", scope={"brand": "乙品牌"}),
        "aliases": ["物流部"],
    }
    data = [
        ({"物流部": [first]}, {}),
        ({"物流中心": [second]}, {("物流中心", "仓库"): [{"source_id": "b"}]}),
        ({"外地仓运": [third]}, {}),
    ]
    rewritten, decisions = await manager.resolve(data)
    assert [d["target"] for d in decisions] == ["物流部", "物流部", "外地仓运"]
    assert rewritten[1][1][tuple(sorted(("物流部", "仓库")))] == [
        {"source_id": "b", "src_id": "物流部", "tgt_id": "仓库"}
    ]
    graph.get_nodes_batch.assert_awaited_once()
    manager.name_vdb.query_many.assert_awaited_once()


@pytest.mark.asyncio
async def test_identity_projection_covers_vector_hits_but_never_alias_publication(
    manager,
):
    graph = manager.rag.chunk_entity_relation_graph
    graph.nodes["运营部"]["entity_resolution_aliases"] = json.dumps(
        [{"name": "历史别名", "source_id": "old", "entity_type": "组织与部门"}]
    )
    reads = []

    async def projected(names):
        reads.extend(names)
        return {
            name: {
                "entity_type": "组织与部门",
                "entity_resolution_scope": '{"brand":"甲品牌"}',
            }
            for name in names
            if name in graph.nodes
        }

    graph.get_identity_nodes_batch = projected
    _, decisions = await manager.resolve(results(scope={"brand": "乙品牌"}))
    assert decisions[0]["reason"] == "separate_scope"
    assert set(reads) == {"运营中心", "运营部"}
    await manager.enterprise.sync_aliases(["运营部"])
    assert manager.enterprise.aliases("历史别名", "组织与部门") == ["运营部"]


@pytest.mark.asyncio
async def test_provisional_lookup_does_not_scan_unrelated_identities(
    manager, monkeypatch
):
    manager.name_vdb.hits = []
    calls = 0
    original = manager._type

    def counted(kind):
        nonlocal calls
        calls += 1
        return original(kind)

    monkeypatch.setattr(manager, "_type", counted)
    chunks = [({str(i): [node(str(i))]}, {}) for i in range(80)]
    chunks.append(({"later": [{**node("later"), "aliases": ["2"]}]}, {}))
    _, decisions = await manager.resolve(chunks)
    assert decisions[-1]["target"] == "2"
    assert calls < 10 * len(chunks)


@pytest.mark.asyncio
async def test_replaced_provisional_alias_does_not_survive_in_label_index(manager):
    manager.name_vdb.hits = []
    chunks = [
        ({"First": [{**node("First"), "aliases": ["old"]}]}, {}),
        ({"Second": [{**node("Second"), "aliases": ["First", "new"]}]}, {}),
        ({"old": [node("old")]}, {}),
        ({"new": [node("new")]}, {}),
    ]
    _, decisions = await manager.resolve(chunks)
    assert [d["target"] for d in decisions] == ["First", "First", "old", "First"]


@pytest.mark.asyncio
async def test_alias_lookup_is_fresh_within_one_candidate_view(manager):
    manager.name_vdb.query_many = AsyncMock(return_value=[[]])
    graph = manager.rag.chunk_entity_relation_graph
    with manager.candidate_view():
        _, initial = await manager.resolve(results())
        graph.nodes["运营部"]["entity_resolution_aliases"] = json.dumps(
            [{"name": "运营中心", "source_id": "old", "entity_type": "组织与部门"}]
        )
        await manager.enterprise.sync_aliases(["运营部"])
        _, updated = await manager.resolve(results())
    assert initial[0]["target"] == "运营中心"
    assert updated[0]["target"] == "运营部"
    assert manager.name_vdb.query_many.await_count == 1


@pytest.mark.asyncio
async def test_similarity_merges_without_llm_and_preserves_knowledge(manager):
    data = results()
    data[0][0]["运营中心"][0]["knowledge_records"] = [
        {"内容": "先验证再扩张", "执行状态": "计划"}
    ]
    output, decisions = await manager.resolve(data)
    assert "运营部" in output[0][0]
    assert ("工具", "运营部") in output[0][1]
    row = output[0][0]["运营部"][0]
    assert row["source_id"] == "new"
    assert row["knowledge_records"] == data[0][0]["运营中心"][0]["knowledge_records"]
    assert row["_resolution_aliases"][0]["name"] == "运营中心"
    assert decisions[0]["reason"] == "merged"
    assert decisions[0]["best_score"] == 0.99
    assert decisions[0]["judgment"] is None
    manager.rag.role_llm_funcs["extract"].assert_not_awaited()
    manager.rag.text_chunks.get_by_ids.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scores", "reason"),
    [
        ([0.89], "below_threshold"),
        ([0.94, 0.92], "ambiguous_margin"),
        ([0.91, 0.87], "ambiguous_margin"),
    ],
)
async def test_similarity_threshold_and_margin_keep_uncertain_candidates_separate(
    manager, scores, reason
):
    manager.name_vdb.hits = []
    for index, score in enumerate(scores):
        name = f"候选部门{index}"
        manager.rag.chunk_entity_relation_graph.nodes[name] = node(name, source="old")
        manager.name_vdb.hits.append(
            {"entity_name": name, "entity_type": "组织与部门", "distance": score}
        )
    output, decisions = await manager.resolve(results())
    assert "运营中心" in output[0][0]
    assert decisions[0]["reason"] == reason
    assert decisions[0]["best_score"] == scores[0]
    assert decisions[0]["runner_up_score"] == (scores[1] if len(scores) > 1 else None)
    manager.rag.role_llm_funcs["extract"].assert_not_awaited()


@pytest.mark.asyncio
async def test_similarity_uses_saved_workspace_settings(manager):
    manager.save(0, EntityMergeSettings(similarity_threshold=0.76))
    manager.name_vdb.hits[0]["distance"] = 0.8
    output, decisions = await manager.resolve(results())
    assert "运营部" in output[0][0]
    assert decisions[0]["reason"] == "merged"


@pytest.mark.asyncio
async def test_different_brand_blocks_same_name_and_preserves_stable_separation(
    manager,
):
    data = [({"运营部": [node(scope={"brand": "乙品牌"})]}, {})]
    output, decisions = await manager.resolve(data)
    repeated, _ = await manager.resolve(data)
    names = list(output[0][0])
    assert len(names) == 1 and names[0].startswith("运营部 [")
    assert names == list(repeated[0][0])
    assert decisions[0]["reason"] == "separate_scope"
    manager.rag.role_llm_funcs["extract"].assert_not_awaited()


@pytest.mark.asyncio
async def test_same_name_and_scope_merge_without_identity_model(manager):
    manager.name_vdb.hits = []
    output, decisions = await manager.resolve([({"运营部": [node()]}, {})])
    assert list(output[0][0]) == ["运营部"]
    assert decisions[0]["reason"] == "merged"
    assert decisions[0]["best_score"] == 1.0
    manager.rag.role_llm_funcs["extract"].assert_not_awaited()


@pytest.mark.asyncio
async def test_similarity_works_without_model_or_original_chunk_store(manager):
    manager.rag.role_llm_funcs = {}
    del manager.rag.text_chunks
    output, _ = await manager.resolve(results())
    assert "运营部" in output[0][0]


@pytest.mark.asyncio
async def test_disabling_similarity_keeps_new_name_separate(manager):
    manager.save(0, EntityMergeSettings(enabled=False))
    output, decisions = await manager.resolve(results())
    assert "运营中心" in output[0][0]
    assert decisions[0]["reason"] == "new"
    manager.rag.role_llm_funcs["extract"].assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("candidate_type", [None, "人物"])
async def test_stale_or_wrong_type_vector_hit_cannot_merge(manager, candidate_type):
    graph = manager.rag.chunk_entity_relation_graph
    if candidate_type is None:
        graph.nodes.clear()
    else:
        graph.nodes["运营部"]["entity_type"] = candidate_type
    output, decisions = await manager.resolve(results())
    assert "运营中心" in output[0][0]
    assert decisions[0]["reason"] == "new"


def test_snapshot_reports_similarity_mode_without_model_verification(manager):
    mode = manager.snapshot()["identity_verification"]
    assert mode["enabled"] is False
    assert mode["method"] == "vector_similarity"
    assert mode["registry"] is not None


@pytest.mark.asyncio
async def test_same_source_batch_and_committed_aliases_have_bounded_lookup(manager):
    graph = manager.rag.chunk_entity_relation_graph
    graph.nodes["运营部"]["entity_resolution_aliases"] = json.dumps(
        [{"name": "运营中心", "source_id": "old", "entity_type": "组织与部门"}]
    )
    await manager.enterprise.sync_aliases(["运营部"])
    manager.name_vdb.hits = []
    output, _ = await manager.resolve(results())
    assert "运营部" in output[0][0]
    await manager.delete_names(["运营部"])
    assert manager.enterprise.aliases("运营中心", "组织与部门") == []


def registry_file(tmp_path, entries):
    path = tmp_path / "identities.private.json"
    path.write_text(
        json.dumps({"version": "test", "entries": entries}), encoding="utf-8"
    )
    return path


def entry(name="张测试", aliases=None, kind="人物", scope=None):
    return {
        "canonical_name": name,
        "entity_type": kind,
        "aliases": aliases or ["张经理"],
        "scope": scope or {},
        "verified": True,
        "evidence": [{"type": "explicit_confirmation"}],
    }


def test_unverified_registry_refuses_to_start(tmp_path):
    invalid = {**entry(), "verified": False}
    with pytest.raises(ValueError, match="unverified"):
        IdentityRegistry(str(registry_file(tmp_path, [invalid])))


def test_ambiguous_alias_does_not_resolve_without_scope(tmp_path):
    registry = IdentityRegistry(
        str(registry_file(tmp_path, [entry(), entry("张另人")]))
    )
    assert registry.match("张经理", {"entity_type": "人物"}) is None


def test_scope_can_disambiguate_a_confirmed_alias(tmp_path):
    registry = IdentityRegistry(
        str(
            registry_file(
                tmp_path,
                [
                    entry(scope={"company": "甲公司"}),
                    entry("张另人", scope={"company": "乙公司"}),
                ],
            )
        )
    )
    assert (
        registry.match(
            "张经理", {"entity_type": "人物", "identity_scope": {"company": "甲公司"}}
        )["canonical_name"]
        == "张测试"
    )


@pytest.mark.asyncio
async def test_registry_targets_use_one_batch_without_semantic_fallback(
    manager, tmp_path
):
    manager.enterprise.registry = IdentityRegistry(
        str(registry_file(tmp_path, [entry(), entry("李测试", ["李经理"])]))
    )
    graph = manager.rag.chunk_entity_relation_graph
    graph.get_identity_nodes_batch = AsyncMock(return_value={})
    graph.get_node = AsyncMock(return_value=None)
    manager.name_vdb.query_many = AsyncMock(side_effect=AssertionError("vector search"))
    nodes = {
        name: [{**node(name), "entity_type": "人物"}]
        for name in ("张经理", "李经理", "张测试")
    }
    _, decisions = await manager.resolve([(nodes, {})])
    assert [d["target"] for d in decisions] == ["张测试", "李测试", "张测试"]
    graph.get_identity_nodes_batch.assert_awaited_once_with(["张测试", "李测试"])
    graph.get_node.assert_not_awaited()


@pytest.mark.asyncio
async def test_verified_roster_renames_without_model_and_retains_historic_title(
    manager, tmp_path
):
    manager.enterprise.registry = IdentityRegistry(
        str(registry_file(tmp_path, [entry()]))
    )
    content = {
        "entity_name": "张经理",
        "entity_type": "人物",
        "source_id": "new",
        "description": "张经理当年提出试行计划",
    }
    canonical = {**content, "entity_name": "张测试"}
    output, decisions = await manager.resolve(
        [({"张经理": [content], "张测试": [canonical]}, {})]
    )
    assert set(output[0][0]) == {"张测试"}
    assert output[0][0]["张测试"][0]["description"] == content["description"]
    assert decisions[0]["reason"] == "verified_registry"
    manager.rag.role_llm_funcs["extract"].assert_not_awaited()


@pytest.mark.asyncio
async def test_preview_selects_similar_candidate_without_model(manager):
    value = await manager.preview("运营中心", "组织与部门")
    assert value["decision"] == "merge" and value["target"] == "运营部"
    manager.rag.role_llm_funcs["extract"].assert_not_awaited()


@pytest.mark.asyncio
async def test_json_parser_keeps_facts_but_program_owns_source_id():
    value = {
        "entities": [
            {
                "name": "甲品牌",
                "type": "品牌",
                "description": "甲品牌计划试行一个方案",
                "identity_scope": {"company": "甲公司"},
                "aliases": ["甲牌"],
                "knowledge_records": [
                    {"内容": "试行方案", "执行状态": "计划", "source_id": "fabricated"}
                ],
            }
        ],
        "relationships": [],
    }
    nodes, _ = await _process_json_extraction_result(
        json.dumps(value), "actual-chunk", 1, "source.md"
    )
    row = nodes["甲品牌"][0]
    assert row["source_id"] == "actual-chunk"
    assert row["knowledge_records"] == [{"内容": "试行方案", "执行状态": "计划"}]
    assert row["identity_scope"] == {"company": "甲公司"}


def test_records_survive_summary_and_deleted_sources_are_removed():
    a = {
        **node(source="a"),
        "knowledge_records": [{"内容": "过去的观点", "时间": "2020"}],
        "_resolution_aliases": [
            {"name": "旧称", "entity_type": "组织与部门", "scope": {}, "source_id": "a"}
        ],
    }
    b = {
        **node(source="b"),
        "knowledge_records": [{"内容": "后来的计划", "执行状态": "计划"}],
        "_resolution_aliases": [
            {"name": "新称", "entity_type": "组织与部门", "scope": {}, "source_id": "b"}
        ],
    }
    first = metadata_for_graph([a], None)
    combined = metadata_for_graph([b], first, ["a", "b"])
    assert len(json.loads(combined["enterprise_knowledge"])) == 2
    pruned = surviving_metadata(combined, ["b"])
    records = json.loads(pruned["enterprise_knowledge"])
    assert len(records) == 1 and records[0]["record"]["执行状态"] == "计划"
    assert json.loads(pruned["entity_resolution_aliases"])[0]["name"] == "新称"
    assert knowledge_context(pruned)["knowledge_records"] == records


@pytest.mark.asyncio
async def test_cached_purge_replays_committed_aliases_without_ai():
    graph = Graph(
        {
            "标准部门": {
                "entity_type": "组织与部门",
                "entity_resolution_aliases": json.dumps(
                    [
                        {
                            "name": "旧称",
                            "entity_type": "组织与部门",
                            "scope": {},
                            "source_id": "a",
                        }
                    ]
                ),
            }
        }
    )
    nodes = {
        "a": {
            "旧称": [
                {"entity_name": "旧称", "entity_type": "组织与部门", "source_id": "a"}
            ]
        }
    }
    edges = {"a": {("旧称", "工具"): [{"src_id": "旧称", "tgt_id": "工具"}]}}
    await remap_cached_fragments(nodes, edges, {"标准部门"}, graph)
    assert "标准部门" in nodes["a"]
    assert tuple(sorted(("标准部门", "工具"))) in edges["a"]


def test_versioned_profile_has_no_review_queue_and_keeps_field_adapter():
    root = Path(__file__).resolve().parents[2]
    profile = yaml.safe_load(
        (root / "prompts/entity_type/fando_enterprise.yml").read_text(encoding="utf-8")
    )
    guidance = profile["entity_types_guidance"]
    assert "knowledge_records" in guidance
    assert "needs_review" not in guidance
    assert "完整知识" in guidance and "事实记录" in guidance
    assert "不强行合并" in guidance


@pytest.mark.asyncio
async def test_verified_alias_still_cannot_cross_explicit_company_scopes(
    manager, tmp_path
):
    manager.enterprise.registry = IdentityRegistry(
        str(registry_file(tmp_path, [entry()]))
    )
    manager.rag.chunk_entity_relation_graph.nodes["张测试"] = {
        "entity_type": "人物",
        "entity_resolution_scope": json.dumps({"company": "甲公司"}),
    }
    data = {
        "entity_type": "人物",
        "identity_scope": {"company": "乙公司"},
        "source_id": "new",
    }
    output, _ = await manager.resolve([({"张经理": [data]}, {})])
    assert "张测试" not in output[0][0]
    assert "张经理" in output[0][0]


@pytest.mark.asyncio
async def test_clearing_aliases_leaves_settings_and_registry_intact(manager):
    await manager.enterprise.sync_aliases(["运营部"])
    assert manager.enterprise.aliases("运营部", "组织与部门") == ["运营部"]
    manager.enterprise.clear_aliases()
    assert manager.enterprise.aliases("运营部", "组织与部门") == []
    assert manager.snapshot()["settings"]["enabled"]


@pytest.mark.asyncio
async def test_keep_summary_cap_does_not_discard_new_complete_knowledge():
    from lightrag.operate import _merge_nodes_then_upsert

    graph = Graph(
        {
            "运营部": {
                "entity_type": "组织与部门",
                "source_id": "old",
                "description": HISTORY,
            }
        }
    )
    tracking = SimpleNamespace(
        get_by_id=AsyncMock(return_value={"chunk_ids": ["old"], "count": 1}),
        upsert=AsyncMock(),
    )
    row = {
        **node(),
        "knowledge_records": [{"内容": "新方案仍是计划", "执行状态": "计划"}],
    }
    await _merge_nodes_then_upsert(
        "运营部",
        [row],
        graph,
        None,
        {"source_ids_limit_method": "KEEP", "max_source_ids_per_entity": 1},
        entity_chunks_storage=tracking,
    )
    actual = graph.nodes["运营部"]
    assert actual["description"] == HISTORY
    assert json.loads(actual["enterprise_knowledge"])[0]["source_id"] == "new"
    assert tracking.upsert.call_args.args[0]["运营部"]["chunk_ids"] == ["old", "new"]


@pytest.mark.asyncio
async def test_cancellation_after_identity_never_starts_graph_mutation(
    manager, monkeypatch
):
    from lightrag.exceptions import PipelineCancelledException
    import lightrag.operate as operate

    merge = AsyncMock()
    monkeypatch.setattr(operate, "merge_nodes_and_edges", merge)
    with pytest.raises(PipelineCancelledException):
        await manager.merge_unlocked(
            results(),
            pipeline_status={"cancellation_requested": True},
            pipeline_status_lock=asyncio.Lock(),
        )
    merge.assert_not_awaited()


def test_glossary_compiler_prefers_primary_names_and_rejects_pilot_hash_names():
    import importlib.util

    path = (
        Path(__file__).resolve().parents[2] / "scripts/compile_enterprise_registry.py"
    )
    spec = importlib.util.spec_from_file_location("compile_roster", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    glossary = {
        "version": "test",
        "source_workbook_sha256": "abc",
        "content_sha256": "def",
        "entities": [
            {
                "id": "p",
                "canonical": "张测试",
                "aliases": ["张经理"],
                "kind": "部门总监",
                "is_person": True,
                "source_cell": "A2",
            }
        ],
    }
    supplemental = {
        "entries": [entry("张经理", ["张经理"]), entry("李总 [1234567890]")]
    }
    compiled = module.compile_registry(glossary, supplemental)
    assert len(compiled["entries"]) == 1
    assert compiled["entries"][0]["canonical_name"] == "张测试"


def test_unscoped_glossary_alias_respects_corpus_boundary_without_assigning_employment(
    tmp_path,
):
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "context_scope": {"company": "Company A"},
                "entries": [
                    {
                        "canonical_name": "Person A",
                        "entity_type": "人物",
                        "aliases": ["Manager A"],
                        "verified": True,
                        "evidence": ["confirmed glossary"],
                    }
                ],
            }
        )
    )
    registry = IdentityRegistry(str(path))
    assert (
        registry.match(
            "Manager A",
            {"entity_type": "人物", "identity_scope": {"company": "Company B"}},
        )
        is None
    )
    assert (
        registry.match(
            "Manager A",
            {"entity_type": "人物", "identity_scope": {"company": "Company A"}},
        )["canonical_name"]
        == "Person A"
    )
    unknown = {"entity_type": "人物"}
    assert registry.match("Manager A", unknown)["canonical_name"] == "Person A"
    assert "identity_scope" not in unknown
