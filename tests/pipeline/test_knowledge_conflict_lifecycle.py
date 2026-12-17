"""Exercise actual ingestion, graph-merge scheduling, recovery and withdrawal."""

import asyncio
import json
import sys
from unittest.mock import AsyncMock

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.base import DocStatus
from lightrag.utils import EmbeddingFunc, Tokenizer, TokenizerInterface

pytestmark = pytest.mark.offline

OLD = "普通员工出差，每晚住宿上限为500元。"
NEW = "普通员工出差，每晚住宿上限为650元。"
OTHER = "办公设备的领用申请应交给信息部。"


class CharTokenizer(TokenizerInterface):
    def encode(self, content):
        return list(map(ord, content))

    def decode(self, tokens):
        return "".join(map(chr, tokens))


async def embeddings(texts):
    return np.ones((len(texts), 8), dtype=np.float32)


def make_rag(tmp_path, model, enabled, workspace=None, *, native_graph=False):
    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=workspace or f"governance-{tmp_path.name}",
        enable_knowledge_conflicts=enabled,
        llm_model_func=model,
        entity_extraction_use_json=False,
        addon_params={"kg_extraction_profile": "general"},
        tokenizer=Tokenizer("chars", CharTokenizer()),
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=4096, func=embeddings
        ),
    )
    # Stub the separate entity/relationship model, keep the real pipeline,
    # chunk stores, merge boundary, independent claim detector and ledger.
    if not native_graph:
        rag._process_extract_entities = AsyncMock(return_value=[])
    return rag


def claim_response(prompt):
    text = next(line for line in (OLD, NEW, OTHER) if line in prompt)
    claim = {
        "subject": "普通员工",
        "predicate": "住宿上限",
        "value": "500元" if text == OLD else "650元",
        "scope": "出差，每晚",
        "quote": text,
    }
    if text == OTHER:
        claim.update(
            subject="办公设备", predicate="领用审批部门", value="信息部", scope=""
        )
    return json.dumps([claim], ensure_ascii=False)


async def until(load, timeout=15):
    async def poll():
        while True:
            value = await asyncio.to_thread(load)
            if value:
                return value
            await asyncio.sleep(0.03)

    return await asyncio.wait_for(poll(), timeout)


async def test_joint_json_graph_extraction_reuses_grounded_evidence(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("KNOWLEDGE_ISSUE_AUTO_DISCOVER", "false")
    monkeypatch.setenv("KNOWLEDGE_ISSUE_JOINT_EXTRACTION", "true")
    calls = []

    async def model(prompt, **kwargs):
        calls.append(prompt)
        if '"issue_claims"' not in prompt:
            raise AssertionError(
                "Valid combined claims should not trigger an independent extraction"
            )
        return json.dumps(
            {
                "entities": [
                    {"name": "员工", "type": "person", "description": "出差员工"}
                ],
                "relationships": [],
                "issue_claims": json.loads(claim_response(OLD)),
            },
            ensure_ascii=False,
        )

    rag = make_rag(tmp_path, model, True, native_graph=True)
    rag.entity_extraction_use_json = True
    rag.entity_extract_max_gleaning = 0
    await rag.initialize_storages()
    try:
        await rag.ainsert(OLD, ids="joint", file_paths="policy.md")
        store = rag.conflict_governance.store
        evidence = await until(lambda: store.effective_claims(5, 0))
        assert evidence[0]["value"] == "500元"
        assert await rag.chunk_entity_relation_graph.has_node("员工")
        assert len(calls) == 1
    finally:
        await rag.finalize_storages()


async def test_an_open_case_and_a_slow_model_do_not_block_ingress(
    tmp_path, monkeypatch
):
    started = asyncio.Event()
    release = asyncio.Event()

    async def model(prompt, **kwargs):
        started.set()
        await release.wait()
        return claim_response(prompt)

    rag = make_rag(tmp_path, model, True)
    await rag.initialize_storages()
    try:
        await rag.ainsert(OLD, ids="doc-a", file_paths="policy-a.md")
        await asyncio.wait_for(started.wait(), 10)
        await asyncio.wait_for(
            rag.ainsert(NEW, ids="doc-b", file_paths="policy-b.md"), 10
        )
        assert (await rag.doc_status.get_by_id("doc-b"))[
            "status"
        ] == DocStatus.PROCESSED
        release.set()
        store = rag.conflict_governance.store
        case = (await until(lambda: store.cases("open", 10, 0)))[0]
        assert {case[side]["quote"] for side in ("left", "right")} == {OLD, NEW}
        assert store.effective_claims(10, 0) == []
        assert await rag.conflict_governance.retrieve("员工住宿上限是多少？", 10) == []
        await rag.ainsert(OTHER, ids="doc-c", file_paths="equipment.md")
        assert (await rag.doc_status.get_by_id("doc-c"))[
            "status"
        ] == DocStatus.PROCESSED
        await until(lambda: store.effective_claims(10, 0))
        assert len(store.cases("open", 10, 0)) == 1
        side = "left" if case["left"]["quote"] == NEW else "right"
        with monkeypatch.context() as settings:
            settings.setattr(sys, "argv", [sys.argv[0]])
            from lightrag.api.routers import knowledge_conflict_routes
        from fastapi import FastAPI
        from httpx import ASGITransport, AsyncClient

        monkeypatch.setattr(
            knowledge_conflict_routes,
            "get_combined_auth_dependency",
            lambda _: lambda: None,
        )
        app = FastAPI()
        app.include_router(
            knowledge_conflict_routes.create_knowledge_conflict_routes(rag)
        )
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                f"/knowledge-conflicts/cases/{case['id']}/decision",
                json={
                    "action": f"choose_{side}",
                    "rationale": "Confirmed by the policy owner",
                    "actor": "reviewer",
                },
            )
            assert response.status_code == 200, response.text
        assert len(store.effective_claims(10, 0)) == 2
        governed = await rag.conflict_governance.retrieve("员工住宿上限是多少？", 10)
        result = json.dumps(governed, ensure_ascii=False)
        assert "650元" in result and "500元" not in result
    finally:
        release.set()
        await rag.finalize_storages()


async def test_first_enable_backfills_and_disabled_deletion_retires_evidence(tmp_path):
    async def model(prompt, **kwargs):
        return claim_response(prompt)

    initial = make_rag(tmp_path, model, False)
    await initial.initialize_storages()
    try:
        await initial.ainsert(OLD, ids="doc-a", file_paths="policy-a.md")
    finally:
        await initial.finalize_storages()

    enabled = make_rag(tmp_path, model, True)
    await enabled.initialize_storages()
    try:
        store = enabled.conflict_governance.store
        await until(lambda: store.effective_claims(10, 0))
    finally:
        await enabled.finalize_storages()

    disabled = make_rag(tmp_path, model, False)
    await disabled.initialize_storages()
    try:
        result = await disabled.adelete_by_doc_id("doc-a")
        assert result.status == "success"
        assert store.effective_claims(10, 0) == []
    finally:
        await disabled.finalize_storages()


async def test_capture_precedes_graph_merge_but_activation_requires_success(
    tmp_path, monkeypatch
):
    observed = []

    async def model(prompt, **kwargs):
        return claim_response(prompt)

    rag = make_rag(tmp_path, model, True)
    await rag.initialize_storages()
    from lightrag import pipeline

    async def interrupted_merge(**kwargs):
        store = rag.conflict_governance.store
        observed.append(store.status())
        assert store.take_job() is None
        raise RuntimeError("simulated merge interruption")

    monkeypatch.setattr(pipeline, "merge_nodes_and_edges", interrupted_merge)
    try:
        await rag.ainsert(OLD, ids="doc-broken", file_paths="interrupted.md")
        assert observed
        assert (await rag.doc_status.get_by_id("doc-broken"))[
            "status"
        ] == DocStatus.FAILED
        store = rag.conflict_governance.store
        assert not store.effective_claims(10, 0)
        assert not store.cases(None, 10, 0)
        assert store.take_job() is None
    finally:
        await rag.finalize_storages()


async def test_workspaces_in_one_working_directory_do_not_share_cases(tmp_path):
    async def model(prompt, **kwargs):
        return claim_response(prompt)

    for name, text in (("archive", OLD), ("current", NEW)):
        rag = make_rag(tmp_path, model, True, workspace=f"governance-{name}")
        await rag.initialize_storages()
        try:
            await rag.ainsert(text, ids="doc-a", file_paths="policy.md")
            store = rag.conflict_governance.store
            claims = await until(lambda store=store: store.effective_claims(10, 0))
            assert len(claims) == 1
            assert not store.cases(None, 10, 0)
        finally:
            await rag.finalize_storages()


async def test_backfill_recovers_a_commit_whose_queue_registration_failed(
    tmp_path, monkeypatch
):
    async def model(prompt, **kwargs):
        return claim_response(prompt)

    rag = make_rag(tmp_path, model, True)
    await rag.initialize_storages()
    try:
        store = rag.conflict_governance.store
        enqueue = store.enqueue
        errors = []

        def transient_failure(*args, **kwargs):
            if not errors:
                errors.append("first write")
                raise OSError("temporary ledger failure")
            return enqueue(*args, **kwargs)

        monkeypatch.setattr(store, "enqueue", transient_failure)
        await rag.ainsert(OLD, ids="doc-a", file_paths="policy-a.md")
        assert errors
        assert (await rag.doc_status.get_by_id("doc-a"))[
            "status"
        ] == DocStatus.PROCESSED
        assert len(await until(lambda: store.effective_claims(10, 0))) == 1
    finally:
        await rag.finalize_storages()


async def test_real_graph_merge_keeps_two_source_rows_for_review(tmp_path):
    async def graph_model(prompt, **kwargs):
        return "entity<|#|>差旅制度<|#|>Policy<|#|>员工的差旅住宿规定。\n<|COMPLETE|>"

    rag = make_rag(tmp_path, graph_model, True, native_graph=True)
    await rag.initialize_storages()
    try:
        header = "| 主体 | 事项 | 值 | 范围 |\n|---|---|---|---|\n"
        for name, value in (("a", "500元"), ("b", "650元")):
            await rag.ainsert(
                header + f"| 员工 | 住宿上限 | {value} | 国内 |",
                ids=f"doc-{name}",
                file_paths=f"policy-{name}.md",
            )
        node = await rag.chunk_entity_relation_graph.get_node("差旅制度")
        assert node is not None
        (case,) = await until(
            lambda: rag.conflict_governance.store.cases("open", 10, 0)
        )
        for side in ("left", "right"):
            ref = case[side]
            chunk = await rag.text_chunks.get_by_id(ref["chunk_id"])
            assert ref["quote"] in chunk["content"]
            assert ref["chunk_id"] in node["source_id"]
    finally:
        await rag.finalize_storages()


@pytest.mark.asyncio
async def test_graph_supplements_issue_recall_without_expanding_company_hubs():
    from unittest.mock import AsyncMock
    from types import SimpleNamespace
    from lightrag.conflict_governance.graph_recall import source_neighbors

    graph = SimpleNamespace(
        get_nodes_batch=AsyncMock(
            return_value={"公司": {"source_id": "origin"}, "午餐券": {"source_id": "a"}}
        ),
        node_degrees_batch=AsyncMock(return_value={"公司": 2000, "午餐券": 2}),
        get_nodes_edges_batch=AsyncMock(return_value={"午餐券": [("午餐券", "额度")]}),
        get_edges_batch=AsyncMock(
            return_value={("午餐券", "额度"): {"source_id": "b<SEP>a"}}
        ),
    )
    assert await source_neighbors(
        graph, [{"subject": "公司"}, {"subject": "午餐券"}], "origin"
    ) == ["b", "a"]
    graph.get_nodes_edges_batch.assert_awaited_once_with(["午餐券"])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["basic", "enterprise", "ambiguous", "legacy"])
async def test_staged_graph_aliases_are_reused_for_only_their_source_chunk(
    tmp_path, mode
):
    from types import SimpleNamespace

    from lightrag.conflict_governance.graph_recall import source_neighbors
    from lightrag.conflict_governance.service import ConflictGovernance
    from lightrag.conflict_governance.store import GovernanceStore

    path = tmp_path / "ledger.sqlite3"
    gov = ConflictGovernance(SimpleNamespace(), GovernanceStore(path))
    chunks = {"a": {"content": "华东试点本月启动。"}, "b": {"content": "另有说明。"}}
    alias, target = "华东试点", "华东门店试点"
    original = [({alias: [{"source_id": "a"}]}, {})]
    fragment = {"_resolution_aliases": [{"name": alias, "source_id": "a"}]}
    if mode == "basic":
        decisions = [{"source": alias, "target": target, "reason": "merged"}]
        await gov.stage_resolved("doc", "doc.md", chunks, original, [], decisions)
    elif mode != "legacy":
        nodes = {target: [fragment]}
        if mode == "ambiguous":
            nodes["华东仓储试点"] = [fragment]
        await gov.stage_resolved("doc", "doc.md", chunks, original, [(nodes, {})], [])
    assert gov.store.take_job() is None
    # Recovery can register the committed source with no in-memory KG results.
    await gov.record(
        "doc", "doc.md", {cid: row["content"] for cid, row in chunks.items()}
    )
    reopened = GovernanceStore(path)
    by_chunk = {
        job["chunk_id"]: job["subject_aliases"]
        for job in (reopened.take_job(), reopened.take_job())
    }
    assert by_chunk["b"] == {}
    claim = {"subject": alias, "quote": chunks["a"]["content"]}
    graph = SimpleNamespace(get_nodes_batch=AsyncMock(return_value={}))
    await source_neighbors(graph, [claim], "a", subject_aliases=by_chunk["a"])
    if mode == "ambiguous":
        graph.get_nodes_batch.assert_not_awaited()
    else:
        graph.get_nodes_batch.assert_awaited_once_with(
            [alias if mode == "legacy" else target]
        )
    assert claim["subject"] == alias


async def test_scan_reset_and_classification_defer_the_same_evidence_without_a_gap(
    tmp_path, monkeypatch
):
    from lightrag.conflict_governance import service

    rag = make_rag(tmp_path, AsyncMock(return_value="[]"), True)
    await rag.initialize_storages()
    try:
        svc = rag.conflict_governance
        await svc.stop()
        acquire = service.acquire_enqueue_reservation
        # A scan resets failed documents before it classifies sources. The
        # manual freeze takes precedence while both flags are set.
        phases = iter(
            [
                {"manual_freeze_requested": True, "scanning_exclusive": True},
                {"scanning_exclusive": True},
            ]
        )

        async def during_scan(status, lock, **kwargs):
            return await acquire(next(phases, status), lock, **kwargs)

        monkeypatch.setattr(service, "acquire_enqueue_reservation", during_scan)
        row = {"status": DocStatus.PROCESSED, "chunks_count": 1, "chunks_list": ["c"]}
        monkeypatch.setattr(
            rag.doc_status, "get_by_id_strict", AsyncMock(return_value=row)
        )
        monkeypatch.setattr(
            rag.text_chunks, "get_by_ids", AsyncMock(return_value=[{"content": OLD}])
        )
        await asyncio.wait_for(svc._recover_one("doc"), 5)
        assert svc.store.queued_chunk_ids("doc") == {"c"}
        assert not svc.store.recovery_gaps()
    finally:
        await rag.finalize_storages()


@pytest.mark.parametrize("cid", ["a-old", "a-new"])
async def test_recovery_reconciles_complete_revised_document_after_failed_record(
    tmp_path, monkeypatch, cid
):
    from lightrag.conflict_governance.cpt_export import export_cpt

    async def model(prompt, **kwargs):
        return "[]"

    rag = make_rag(tmp_path, model, True)
    await rag.initialize_storages()
    try:
        svc = rag.conflict_governance
        await svc.stop()
        store = svc.store
        idx = svc.topic_history.issues
        store.enqueue("equipment", "equipment.md", {"e-0": OTHER}, expected_chunks=1)
        independent = store.take_job()
        assert store.finish(independent, [])
        idx.observe_job(independent["id"], "equipment", "e-0", [], {}, [], None)
        idx.settle_discovery_job(idx.take_discovery_job(), "done")
        (original,) = export_cpt(store)["paragraphs"]
        assert original["text"] == OTHER
        store.enqueue("policy", "old.md", {"a-old": OLD}, expected_chunks=1)
        store.finish(store.take_job(), [])
        row = {
            "status": DocStatus.PROCESSED,
            "file_path": "new.md",
            "chunks_count": 1,
            "chunks_list": [cid],
        }
        monkeypatch.setattr(
            rag.doc_status, "get_by_id_strict", AsyncMock(return_value=row)
        )
        monkeypatch.setattr(
            rag.full_docs, "get_by_id", AsyncMock(return_value={"content": NEW})
        )
        read = AsyncMock(
            side_effect=[[None], [{"content": NEW, "chunk_order_index": 0}]]
        )
        monkeypatch.setattr(rag.text_chunks, "get_by_ids", read)
        await svc._recover_one("policy")
        assert store.recovery_gaps() == ["policy"]
        assert export_cpt(store)["paragraphs"] == [original]
        await svc._recover_one("policy")
        assert store.recovery_gaps() == []
        assert store.queued_chunk_ids("policy") == {cid}
        job = store.take_job()
        assert job["text"] == NEW and store.finish(job, [])
        idx.observe_job(job["id"], "policy", cid, [], {}, [], None)
        idx.settle_discovery_job(idx.take_discovery_job(), "done")
        paragraphs = export_cpt(store)["paragraphs"]
        assert [p for p in paragraphs if p["sources"][0]["doc_id"] == "equipment"] == [
            original
        ]
        assert [
            p["text"] for p in paragraphs if p["sources"][0]["doc_id"] == "policy"
        ] == [NEW]
    finally:
        await rag.finalize_storages()
