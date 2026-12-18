import json
import sqlite3
from types import SimpleNamespace

import pytest

from lightrag.exceptions import EmptyTruncatedResponseError
from lightrag.conflict_governance.topic_service import TopicHistoryService

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


async def test_migrate_once_defer_writes_and_keep_tombstones(tmp_path):
    from lightrag.kg.sqlite_llm_cache import SQLiteLLMCache

    def cache():
        return SQLiteLLMCache(
            namespace="llm_response_cache",
            workspace="",
            global_config={"working_dir": str(tmp_path)},
            embedding_func=None,
        )

    src = tmp_path / "kv_store_llm_response_cache.json"
    src.write_text(
        json.dumps({"a": {"return": "原文", "create_time": 5}, "b": {"return": "old"}})
    )
    first = cache()
    await first.initialize()
    assert (await first.get_by_id("a"))["return"] == "原文"
    await first.upsert(
        {
            "a": {"return": "new"},
            "d:extract:x": {"return": "discard"},
            "d:query:y": {"return": "keep"},
        }
    )
    await first.delete(["b"])
    assert (await first.get_by_id("a"))["create_time"] == 5
    with sqlite3.connect(first.path) as db:
        assert db.execute("SELECT count(*) FROM cache").fetchone()[0] == 2
    assert await first.drop_pending_upserts(cache_types={"extract"}) == 1
    await first.index_done_callback()
    await first.finalize()
    second = cache()
    await second.initialize()
    assert [
        x and x["return"]
        for x in await second.get_by_ids(["b", "a", "d:extract:x", "d:query:y"])
    ] == [None, "new", None, "keep"]
    assert await second.filter_keys({"b", "a"}) == {"b"}
    await second.drop()
    await second.finalize()
    third = cache()
    await third.initialize()
    assert await third.is_empty()
    await third.finalize()


async def test_failed_cache_commit_can_retry_without_dropping_updates(tmp_path):
    from lightrag.kg.sqlite_llm_cache import SQLiteLLMCache

    cache = SQLiteLLMCache(
        namespace="llm_response_cache",
        workspace="",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=None,
    )
    await cache.initialize()
    with sqlite3.connect(cache.path) as db:
        db.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON cache BEGIN SELECT RAISE(ABORT,'full'); END"
        )
    await cache.upsert({"doc": {"return": "retained"}})
    with pytest.raises(sqlite3.DatabaseError):
        await cache.index_done_callback()
    assert await cache.has_pending_index_ops()
    with sqlite3.connect(cache.path) as db:
        db.execute("DROP TRIGGER fail")
    await cache.index_done_callback()
    assert not await cache.has_pending_index_ops()
    assert (await cache.get_by_id("doc"))["return"] == "retained"
    await cache.finalize()


async def test_governance_retries_only_truncated_draft_within_context():
    budgets = []

    async def model(prompt, **kw):
        budgets.append(kw["max_tokens"])
        if len(budgets) == 1:
            raise EmptyTruncatedResponseError("no text")
        return "complete"

    topic = object.__new__(TopicHistoryService)
    topic.rag = SimpleNamespace(
        _role_llm_states={"extract": SimpleNamespace(wrapped=model)}
    )
    topic.truncation_retry_tokens = 8192
    topic.rewrite_output_tokens = 4096
    assert await topic._draft_completion(topic.complete, "draft") == "complete"
    assert budgets == [4096, 8192]


async def test_separate_governance_model_never_loops_on_truncation():
    async def model(prompt, **kw):
        calls.append(kw["max_tokens"])
        raise EmptyTruncatedResponseError("no text")

    calls = []
    topic = object.__new__(TopicHistoryService)
    topic.truncation_retry_tokens = 8192
    topic.rewrite_output_tokens = 4096
    with pytest.raises(EmptyTruncatedResponseError):
        await topic._draft_completion(model, "draft")
    assert calls == [4096, 8192]


async def test_managed_queue_requires_single_writer_and_pins_cache_before_role_binding(
    tmp_path, monkeypatch
):
    import os
    from lightrag.batch_control import runtime_worker
    from lightrag.kg.sqlite_llm_cache import SQLiteLLMCache
    from tests.pipeline.test_pipeline_ingress_feed import _build_rag, _MarkerExtract

    settings = dict(
        batch_graph_merge=True,
        merge_workers=6,
        claim_workers=6,
        revision="rev",
        queue_capacity=500,
        draft_retry_tokens=8192,
        discovery_workers=4,
        direct_governance_json=True,
    )
    with pytest.raises(ValueError):
        runtime_worker.configure_split_ingestion(settings, 2, "neo4j_milvus")
    with monkeypatch.context() as m:
        m.setattr(os, "environ", os.environ.copy())
        runtime_worker.configure_split_ingestion(settings, 1, "neo4j_milvus")
        rag = await _build_rag(tmp_path, _MarkerExtract(), max_parallel_insert=1)
        try:
            assert isinstance(rag.llm_response_cache, SQLiteLLMCache)
            assert os.environ["KNOWLEDGE_CLAIM_WORKERS"] == "6"
            assert os.environ["KNOWLEDGE_DRAFT_RETRY_TOKENS"] == "8192"
            from unittest.mock import AsyncMock
            from lightrag.conflict_governance.llm import GovernanceCompletion
            from lightrag.conflict_governance.service import ConflictGovernance
            from lightrag.conflict_governance.store import GovernanceStore

            rag._role_llm_states["extract"].wrapped = AsyncMock(return_value="[]")
            service = ConflictGovernance(rag, GovernanceStore(tmp_path / "claims.db"))
            await service.topic_history.complete("review")
            assert rag._role_llm_states["extract"].wrapped.await_args.kwargs[
                "extra_body"
            ] == {"thinking": {"type": "disabled"}}
            m.setenv("KNOWLEDGE_REWRITE_LLM_ENABLED", "true")
            for k in ("API_KEY", "BASE_URL", "MODEL"):
                m.setenv("KNOWLEDGE_GOVERNANCE_LLM_" + k, "test")
            writer = GovernanceCompletion()
            writer._request = AsyncMock(return_value="{}")
            await writer.complete("draft", max_tokens=4096)
            assert writer._request.await_args.kwargs["extra_body"] == {
                "thinking": {"type": "disabled"}
            }
        finally:
            await rag.finalize_storages()


async def test_pg_governance_worker_budget_requires_dedicated_pool(monkeypatch):
    import os
    from lightrag.batch_control.runtime_worker import configure_split_ingestion

    monkeypatch.setattr(os, "environ", os.environ.copy())
    settings = dict(
        batch_graph_merge=True,
        merge_workers=8,
        claim_workers=24,
        queue_capacity=500,
        draft_retry_tokens=8192,
        revision="rev",
        discovery_workers=48,
        topic_workers=80,
        pg_governance=True,
    )
    with pytest.raises(ValueError):
        configure_split_ingestion(settings, 1, "neo4j_milvus")
    settings["bailian_governance"] = True
    configure_split_ingestion(settings, 1, "neo4j_milvus")
    assert os.environ["KNOWLEDGE_CLAIM_WORKERS"] == "24"
    assert os.environ["KNOWLEDGE_TOPIC_WORKERS"] == "80"
    assert os.environ["KNOWLEDGE_REQUIRE_PG"] == "1"


async def test_post_import_writers_can_fill_the_shared_tokenhub_quota(
    monkeypatch, tmp_path
):
    import os
    from unittest.mock import AsyncMock

    from lightrag.batch_control.provider_quota.core import QuotaStore
    from lightrag.batch_control.runtime_process import atomic_json
    from lightrag.batch_control.runtime_worker import (
        configure_embedding_runtime,
        configure_split_ingestion,
    )
    from lightrag.conflict_governance.llm import GovernanceCompletion

    monkeypatch.setattr(os, "environ", os.environ.copy())
    url = "https://tokenhub.tencentmaas.com/v1"
    monkeypatch.setenv("EXTRACT_LLM_BINDING_HOST", url)
    monkeypatch.setenv("EXTRACT_LLM_MODEL", "Model")
    monkeypatch.setenv("KNOWLEDGE_REWRITE_LLM_ENABLED", "true")
    monkeypatch.setenv("KNOWLEDGE_GOVERNANCE_LLM_MODEL", "model")
    monkeypatch.setenv("KNOWLEDGE_GOVERNANCE_LLM_BASE_URL", url)
    monkeypatch.setenv("KNOWLEDGE_GOVERNANCE_LLM_API_KEY", "test")
    monkeypatch.setenv("KNOWLEDGE_GOVERNANCE_LLM_MAX_ASYNC", "60")
    settings = {
        "batch": "a",
        "revision": "r",
        "merge_workers": 16,
        "batch_graph_merge": True,
        "post_import_tokenhub": True,
        "claim_workers": 24,
        "discovery_workers": 48,
        "topic_workers": 120,
        "draft_retry_tokens": 8192,
        "pg_governance": True,
    }
    path = tmp_path / "quota.sqlite3"
    store = QuotaStore(path)
    store.configure({"endpoints": {url: {"max_concurrent": 60}}})
    spec = {
        "attempt_directory": str(tmp_path / "generation-2"),
        "data_batch_id": "a",
        "config_revision_id": "r",
        "startup": {
            "purpose": "rag",
            "environment": {"KNOWLEDGE_GOVERNANCE_LLM_BASE_URL": url},
            "provider_admission": {"endpoints": [url], "registry": str(path)},
        },
    }
    atomic_json(tmp_path / "embedding-cache.json", settings)
    with pytest.raises(ValueError, match="shared quota"):
        configure_embedding_runtime(spec)
    store.configure({"endpoints": {url: {"max_concurrent": 120}}})
    assert configure_embedding_runtime(spec) == settings
    for changed in ({"local_governance": True}, {"bailian_governance": True}):
        with pytest.raises(ValueError):
            configure_split_ingestion({**settings, **changed}, 1, "neo4j_milvus")
    with monkeypatch.context() as patch:
        patch.setenv("KNOWLEDGE_GOVERNANCE_LLM_BASE_URL", "https://other.test/v1")
        with pytest.raises(ValueError):
            configure_split_ingestion(settings, 1, "neo4j_milvus")
    configure_split_ingestion(settings, 1, "neo4j_milvus")
    writer = GovernanceCompletion()
    assert writer.concurrency == 120
    assert int(os.environ["KNOWLEDGE_TOPIC_WORKERS"]) == 120
    assert writer.dedicated and not writer.paused
    topic = object.__new__(TopicHistoryService)
    topic.governance_model = writer
    writer._request = AsyncMock(return_value="[]")
    assert await topic.complete("discover") == "[]"
    assert writer._request.await_args.kwargs["base_url"] == url


@pytest.mark.parametrize("provider", ["bailian", "local"])
async def test_paused_provider_keeps_evidence_without_running_governance(
    tmp_path, monkeypatch, provider
):
    import asyncio
    import os
    from unittest.mock import AsyncMock

    from lightrag.batch_control.runtime_worker import configure_split_ingestion
    from lightrag.conflict_governance.service import ConflictGovernance
    from lightrag.conflict_governance.store import GovernanceStore

    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv(f"KNOWLEDGE_{provider.upper()}_GOVERNANCE", "true")
    monkeypatch.setenv("KNOWLEDGE_REWRITE_LLM_ENABLED", "true")
    monkeypatch.delenv("KNOWLEDGE_GOVERNANCE_LLM_API_KEY", raising=False)
    settings = {
        "batch_graph_merge": True,
        "claim_workers": 2,
        "draft_retry_tokens": 8192,
        f"{provider}_governance": True,
        f"{provider}_paused": True,
    }
    configure_split_ingestion(settings, 1, "neo4j_milvus")
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    extract = AsyncMock(return_value="[]")
    rag = SimpleNamespace(
        _role_llm_states={"extract": SimpleNamespace(wrapped=extract)}
    )
    service = ConflictGovernance(rag, store)
    assert service.topic_history.governance_model.paused
    chunks = {"c": {"content": "source text"}}
    await service.stage("doc", "d.md", chunks)
    await service.record("doc", "d.md", chunks)
    recovered = asyncio.Event()

    async def backfill():
        recovered.set()

    monkeypatch.setattr(service, "_backfill", backfill)
    service.start()
    try:
        await asyncio.wait_for(recovered.wait(), 2)
        assert service.issue_backfill_state == "paused"
        with pytest.raises(RuntimeError, match="paused"):
            await service.topic_history.complete("discover")
        with pytest.raises(RuntimeError, match="paused"):
            await service.topic_history.governance_model.complete("draft")
    finally:
        await service.stop()
    extract.assert_not_awaited()
    with store._db() as db:
        assert tuple(db.execute("SELECT text,state,attempts FROM jobs").fetchone()) == (
            "source text",
            "queued",
            0,
        )


async def test_invalid_claim_retry_changes_prompt_and_preserves_evidence_checks(
    tmp_path,
):
    from unittest.mock import AsyncMock
    from lightrag.conflict_governance.service import ConflictGovernance
    from lightrag.conflict_governance.store import GovernanceStore
    from lightrag.conflict_governance.detection import ClaimExtractionError

    store = GovernanceStore(tmp_path / "gov.sqlite3")
    store.enqueue("d", "d.md", {"c": "原文。"})
    model = AsyncMock(
        return_value='[{"subject":"A","predicate":"P","value":"B","quote":"absent"}]'
    )
    rag = SimpleNamespace(
        chunks_vdb=SimpleNamespace(
            get_vectors_by_ids=AsyncMock(return_value={}),
            query=AsyncMock(return_value=[]),
        ),
        _role_llm_states={"extract": SimpleNamespace(wrapped=model)},
    )
    svc = ConflictGovernance(rag, store)
    job = store.take_job()
    with pytest.raises(ClaimExtractionError):
        await svc._detect(job)
    store.fail(job, "ClaimExtractionError")
    with store._db(write=True) as db:
        db.execute("UPDATE jobs SET deadline=0")
    again = store.take_job()
    with pytest.raises(ClaimExtractionError):
        await svc._detect(again)
    a, b = model.await_args_list
    assert "原文。" in b.args[0] and a.args[0] != b.args[0]
    assert again["id"] == job["id"]


async def test_extra_discovery_leases_only_while_extraction_has_headroom(
    tmp_path, monkeypatch
):
    import asyncio
    from lightrag.conflict_governance.service import ConflictGovernance
    from lightrag.conflict_governance.store import GovernanceStore

    monkeypatch.setenv("KNOWLEDGE_DISCOVERY_WORKERS", "2")
    monkeypatch.setenv("KNOWLEDGE_DISCOVERY_BASE", "1")
    load = {"max_async": 100, "running": 100, "queued": 2}

    async def queues():
        return {"extract": load}

    store = GovernanceStore(tmp_path / "elastic.db")
    svc = ConflictGovernance(SimpleNamespace(get_llm_queue_status=queues), store)
    for key in ("a", "b"):
        store.enqueue(key, key, {key: "事实。"})
        store.finish(store.take_job(), [], discover_issues=True)
    await svc.topic_history.backfill_issues()
    arrivals = asyncio.Queue()

    async def hold(job):
        arrivals.put_nowait(job["job_id"])
        await asyncio.Event().wait()

    svc.topic_history.discover_job = hold
    svc.start()
    try:
        first = await asyncio.wait_for(arrivals.get(), 3)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(arrivals.get(), 0.25)
        load.update(running=10, queued=0)
        assert await asyncio.wait_for(arrivals.get(), 5) != first
    finally:
        await svc.stop()
    assert svc.topic_history.issues.discovery_counts() == {"queued": 2}


async def test_parallel_discovery_leases_distinct_jobs_and_releases_on_stop(
    tmp_path, monkeypatch
):
    import asyncio
    from lightrag.conflict_governance.service import ConflictGovernance
    from lightrag.conflict_governance.store import GovernanceStore

    monkeypatch.setenv("KNOWLEDGE_DISCOVERY_WORKERS", "2")
    store = GovernanceStore(tmp_path / "jobs.db")
    svc = ConflictGovernance(SimpleNamespace(), store)
    for i in ("a", "b"):
        store.enqueue(i, i, {i: "事实。"})
        store.finish(store.take_job(), [], discover_issues=True)
    await svc.topic_history.backfill_issues()
    active = set()
    ready = asyncio.Event()

    async def slow(job):
        active.add(job["job_id"])
        if len(active) == 2:
            ready.set()
        await asyncio.Event().wait()

    svc.topic_history.discover_job = slow
    svc.start()
    try:
        await asyncio.wait_for(ready.wait(), 2)
    finally:
        await svc.stop()
    assert svc.topic_history.issues.discovery_counts() == {"queued": 2}


async def test_migrated_workspace_keeps_cache_tombstones_across_revision(
    tmp_path, monkeypatch
):
    from lightrag import LightRAG
    from lightrag.kg.sqlite_llm_cache import SQLiteLLMCache
    from tests.pipeline.test_pipeline_ingress_feed import _build_rag, _MarkerExtract

    monkeypatch.setenv("LIGHTRAG_MANAGED_SQLITE_LLM_CACHE", "1")
    rag = await _build_rag(tmp_path, _MarkerExtract(), max_parallel_insert=1)
    await rag.finalize_storages()
    monkeypatch.delenv("LIGHTRAG_MANAGED_SQLITE_LLM_CACHE")
    reopened = LightRAG(
        working_dir=rag.working_dir,
        workspace=rag.workspace,
        llm_model_func=rag.llm_model_func,
        embedding_func=rag.embedding_func,
        tokenizer=rag.tokenizer,
    )
    assert isinstance(reopened.llm_response_cache, SQLiteLLMCache)
