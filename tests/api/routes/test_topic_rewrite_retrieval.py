"""Published topic text is the evidence returned by the ordinary search API."""

import json
import sys
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from lightrag import LightRAG
from lightrag.conflict_governance.lifecycle import ledger_path
from lightrag.conflict_governance.service import ConflictGovernance
from lightrag.conflict_governance.store import GovernanceStore


@pytest.mark.offline
@pytest.mark.asyncio
async def test_public_retrieval_follows_automatic_rewrite_and_withdrawal(
    tmp_path, monkeypatch
):
    with monkeypatch.context() as args:
        args.setattr(sys, "argv", [sys.argv[0]])
        from lightrag.api.routers import query_routes

    monkeypatch.setattr(
        query_routes, "get_combined_auth_dependency", lambda _: lambda: None
    )
    workspace = "rewrite-api"
    store = GovernanceStore(ledger_path(str(tmp_path), workspace))
    hits = [
        {"id": "first", "content": "原始意见甲", "file_path": "甲.md"},
        {"id": "second", "content": "原始意见乙", "file_path": "乙.md"},
        {"id": "other", "content": "其他事项", "file_path": "丙.md"},
    ]
    for hit in hits[:2]:
        store.enqueue(hit["id"], hit["file_path"], {hit["id"]: hit["content"]})
        job = store.take_job()
        store.finish(
            job,
            [
                dict(
                    subject="事项",
                    predicate="意见",
                    value=hit["content"],
                    quote=hit["content"],
                )
            ],
        )
    (case,) = store.cases("open", 10, 0)
    topic = store.create_topic("意见的沿革", case["id"])
    paragraph = "会上记录了两种意见，尚待正式决定。"
    first, second = topic["members"]
    report = {
        "sentences": [
            {"text": paragraph, "evidence_ids": [m["id"] for m in topic["members"]]}
        ],
        "current": [{"text": "甲方意见", "evidence_ids": [first["id"]]}],
        "critique": [],
        "gaps": [],
    }
    critique = {
        "critique": ["请区分甲乙两方意见。"],
        "current_basis": [{"id": first["id"], "quote": first["quote"]}],
        "search_queries": [],
    }
    final = {
        **report,
        "focus": {
            "kind": "观点分歧",
            "question": "两方各持什么意见？",
            "positions": [
                {"label": "甲方", "text": "甲方意见", "evidence_ids": [first["id"]]},
                {"label": "乙方", "text": "乙方意见", "evidence_ids": [second["id"]]},
            ],
        },
    }
    # Existing governance must still apply if operators stop the extraction worker.
    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=workspace,
        enable_knowledge_conflicts=False,
        vector_storage="NoopVectorDBStorage",
        llm_model_func=AsyncMock(return_value="ok"),
    )
    await rag.initialize_storages()
    try:
        vector_search = AsyncMock(return_value=hits)
        monkeypatch.setattr(rag.chunks_vdb, "query", vector_search)
        service = ConflictGovernance(rag, store)
        monkeypatch.setattr(rag, "conflict_governance", service)
        service.backfill_state = "complete"
        service.topic_history.complete = AsyncMock(
            side_effect=[
                json.dumps(reply)
                for reply in (
                    {**report, "review_needed": True, "unverified_pairs": []},
                    critique,
                    final,
                )
            ]
        )
        app = FastAPI()
        app.include_router(query_routes.create_query_routes(rag))
        options = dict(query=topic["title"], mode="naive", enable_rerank=False)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:

            async def search(query=topic["title"]):
                response = await client.post(
                    "/query/data", json={**options, "query": query}
                )
                response.raise_for_status()
                return [row["content"] for row in response.json()["data"]["chunks"]]

            assert set(await search()) == {h["content"] for h in hits}
            job, token = store.take_topic_generation()
            await service.topic_history._generate(job, token)
            assert service.topic_history.complete.await_count == 3
            assert store.topic(topic["id"])["published_valid"]
            assert sorted(await search()) == sorted([paragraph, "其他事项"])
            for view, expected in (("history", [paragraph]), ("current", [])):
                response = await client.post(
                    "/query/governed-data",
                    json={"question": topic["title"], "view": view},
                )
                response.raise_for_status()
                topics = response.json()["topics"]
                if view == "history":
                    assert [item["origin"] for item in topics] == ["ai"]
                assert [
                    sentence["text"]
                    for item in topics
                    for sentence in item["sentences"]
                ] == expected
            for path in ("/query", "/query/stream"):
                response = await client.post(
                    path,
                    json={
                        **options,
                        "only_need_context": True,
                        "include_chunk_content": True,
                        "include_references": True,
                    },
                )
                response.raise_for_status()
                payloads = [
                    json.loads(line) for line in response.text.splitlines() if line
                ]
                rendered = json.dumps(payloads, ensure_ascii=False)
                assert paragraph in rendered and "其他事项" in rendered
                assert "原始意见" not in rendered and "甲.md" not in rendered
            vector_search.return_value = []
            assert await search("尚待正式决定") == [paragraph]
            vector_search.return_value = hits
            store.remove_document("first")
            assert await search() == ["其他事项"]
    finally:
        await rag.finalize_storages()
