"""HTTP contract for read-only training snapshots and their coverage."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.conflict_governance.issue_index import IssueIndex
from lightrag.conflict_governance.store import GovernanceStore

with patch.object(sys, "argv", [sys.argv[0]]):
    from lightrag.api.routers.knowledge_conflict_routes import (
        create_knowledge_conflict_routes,
    )

pytestmark = pytest.mark.offline
BASE = "/knowledge-conflicts/cpt"
HEADERS = {"X-API-Key": "fixture-key"}


def client_for(service, workspace=""):
    app = FastAPI()
    app.include_router(
        create_knowledge_conflict_routes(
            SimpleNamespace(conflict_governance=service, workspace=workspace),
            api_key="fixture-key",
        )
    )
    return TestClient(app)


def test_snapshot_identifies_its_source_even_when_local_ids_and_content_match(
    tmp_path, monkeypatch
):
    clients = []
    for batch, workspace in [
        (None, "original"),
        ("batch-a", "ws_a"),
        ("batch-b", "ws_b"),
    ]:
        if batch is None:
            monkeypatch.delenv("LIGHTRAG_MANAGED_BATCH_ID", raising=False)
        else:
            monkeypatch.setenv("LIGHTRAG_MANAGED_BATCH_ID", batch)
        store = GovernanceStore(tmp_path / f"{workspace}.sqlite3")
        store.enqueue("same-doc", "minutes.md", {"same-chunk": "A retained paragraph."})
        assert store.finish(store.take_job(), [])
        clients.append(
            (batch, workspace, client_for(SimpleNamespace(store=store), workspace))
        )

    headers = {
        **HEADERS,
        "X-Data-Batch-ID": "batch-forged",
        "LIGHTRAG-WORKSPACE": "forged",
    }
    first = {}
    for batch, workspace, client in clients:
        with client:
            scope = {"data_batch_id": batch, "workspace": workspace}
            status = client.get(f"{BASE}/status", headers=headers)
            assert status.status_code == 200
            assert status.json()["scope"] == scope
            for layout in ("paragraphs", "documents", "documents_all_sources"):
                response = client.get(
                    f"{BASE}/export",
                    headers=headers,
                    params={"layout": layout, "data_batch_id": "batch-forged"},
                )
                assert response.status_code == 200, response.text
                data = response.json()
                assert data["scope"] == data["manifest"]["scope"] == scope
                assert data["paragraphs"][0]["sources"][0]["doc_id"] == "same-doc"
                content = {
                    k: data[k]
                    for k in (
                        "paragraphs",
                        "documents",
                        "snapshot_id",
                        "document_snapshot_id",
                    )
                    if k in data
                }
                assert content == first.setdefault(layout, content)


@pytest.mark.parametrize("operation", ["status", "export"])
def test_authentication_precedes_optional_service_lookup(operation):
    with client_for(None) as client:
        assert client.get(f"{BASE}/{operation}").status_code in {401, 403}
        response = client.get(f"{BASE}/{operation}", headers=HEADERS)
        assert response.status_code == 503
        assert "disabled" in response.json()["detail"]


def test_real_snapshot_exposes_coverage_and_source_mapped_cpt_text(tmp_path):
    store = GovernanceStore(tmp_path / "governance.sqlite3")
    service = SimpleNamespace(
        store=store, backfill_state="complete", issue_backfill_state="running"
    )
    changed, untouched = "会议提议由员工自选。", "销售试点另议。"
    store.enqueue("minutes", "会议.md", {"m-1": changed + untouched})
    job = store.take_job()
    assert store.finish(
        job,
        [
            {
                "subject": "员工",
                "predicate": "激励期限",
                "value": "自选",
                "quote": changed,
            }
        ],
    )
    claim = store.claims_for_job(job["id"])[0]
    topic = store.create_topic("谁选择激励期限")
    store.set_topic_members(topic["id"], [claim["id"]])
    topic, lease = store.take_topic_generation()
    paragraph = "一次会议提出，员工可以自选激励期限。"
    assert store.finish_topic_generation(
        topic["id"],
        topic["revision"],
        lease,
        {
            "sentences": [{"text": paragraph, "evidence_ids": [claim["id"]]}],
            "current": [],
            "gaps": [],
            "critique": [],
        },
    )
    original = "  独立原文。\n保留换行。"
    store.enqueue("other", "另一份.md", {"o-1": original})
    assert store.finish(store.take_job(), [])
    store.stage("staged", "待整理.md", {"p-1": "尚未提交。"})

    with client_for(service) as client:
        status = client.get(f"{BASE}/status", headers=HEADERS)
        assert status.status_code == 200, status.text
        status_data = status.json()
        assert status_data["backfill"] == "complete"
        assert status_data["discovery"] == "running"
        assert status_data["summary"]["processed_documents"] == 2
        assert status_data["summary"]["pending_documents"] == 1
        assert status_data["summary"]["rewritten"] is None
        assert "paragraphs" not in status_data

        response = client.get(f"{BASE}/export", headers=HEADERS)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result == client.get(f"{BASE}/export", headers=HEADERS).json()
        assert result["snapshot_id"]
        assert result["discovery"] == "running"
        assert result["manifest"]["pending_extraction"] == ["staged"]
        assert result["summary"]["original"] == result["summary"]["rewritten"] == 1
        assert result["summary"]["residual"] == 1
        assert len(result["paragraphs"]) == 3
        by_kind = {row["kind"]: row for row in result["paragraphs"]}
        assert by_kind["original"]["text"] == original
        assert by_kind["residual"]["text"] == untouched
        assert by_kind["rewrite"]["text"] == paragraph
        source = by_kind["rewrite"]["sources"][0]
        assert source["doc_id"] == "minutes"
        assert source["chunk_id"] == "m-1"
        assert (changed + untouched)[source["start"] : source["end"]] == changed
        assert "documents" not in result
        docs = client.get(f"{BASE}/export?layout=documents", headers=HEADERS)
        assert docs.status_code == 200, docs.text
        layout = docs.json()
        assert layout["snapshot_id"] == result["snapshot_id"]
        assert layout["document_snapshot_id"]
        assert [d["text"] for d in layout["documents"]] == [
            paragraph + untouched,
            original,
        ]
        assert (
            client.get(f"{BASE}/export?layout=bad", headers=HEADERS).status_code == 422
        )


@pytest.mark.parametrize("separate", [False, True])
def test_uncertain_source_can_be_reviewed_and_decision_is_idempotent(
    tmp_path, separate
):
    store = GovernanceStore(tmp_path / "issues.sqlite3")
    index = IssueIndex(store)
    rows = []
    for k, text in enumerate(["员工可以自选激励期限。", "一线自己挑长奖或短奖。"]):
        store.enqueue(str(k), f"{k}.md", {str(k): text})
        job = store.take_job()
        store.finish(
            job,
            [{"subject": "员工", "predicate": "激励", "value": text, "quote": text}],
        )
        rows.extend(store.claims_for_job(job["id"]))
    index.index_claims(rows)
    with store._db() as db:
        original, incoming = [
            r[0]
            for r in db.execute("SELECT issue_id FROM issue_members ORDER BY claim_id")
        ]
    rid = rows[-1]["id"]
    index.record_uncertain([rid], [original], "两个措辞是否谈同一件事需要核对。")
    service = SimpleNamespace(
        store=store,
        topic_history=SimpleNamespace(issues=index, discovery_wake=asyncio.Event()),
    )
    url = "/knowledge-conflicts/issue-reviews"
    with client_for(service) as client:
        review = client.get(url, headers=HEADERS).json()[0]
        assert (
            review["claim"]["chunk_id"] == "1"
            and review["candidates"][0]["id"] == original
        )
        decision = {"issue_id": None if separate else original}
        for _ in range(2):
            assert client.post(
                f"{url}/{rid}/decision", headers=HEADERS, json=decision
            ).is_success
        assert client.get(url, headers=HEADERS).json() == []
        with store._db() as db:
            assert index._candidate_of(db, rid) == (incoming if separate else original)
