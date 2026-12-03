import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.conflict_governance.service import ConflictGovernance
from lightrag.conflict_governance.store import GovernanceStore

with patch.object(sys, "argv", [sys.argv[0]]):
    from lightrag.api.routers.knowledge_conflict_routes import (
        create_knowledge_conflict_routes,
    )
    from lightrag.api.routers.query_routes import create_query_routes

pytestmark = pytest.mark.offline


def test_correct_topic_moves_and_merges_sources_and_fences_stale_editions(tmp_path):
    store = GovernanceStore(tmp_path / "correct.sqlite3")
    ids = []
    for i in range(4):
        text = f"第{i}份纪要提出第{i}项建议。"
        store.enqueue(f"d{i}", f"d{i}.md", {f"c{i}": text})
        job = store.take_job()
        store.finish(
            job,
            [
                {
                    "subject": f"议案{i}",
                    "predicate": "建议",
                    "value": f"第{i}项建议",
                    "quote": text,
                }
            ],
        )
        ids.append(store.claims_for_job(job["id"])[0]["id"])

    def published(title, members):
        t = store.create_topic(title)
        t = store.set_topic_members(t["id"], members, t["revision"])
        report = {
            "sentences": [{"text": "一次会议提出建议。", "evidence_ids": members}],
            "gaps": [],
            "critique": [],
            "current": [],
        }
        t = store.save_topic_draft(t["id"], t["revision"], report)
        return store.publish_topic(t["id"], t["revision"], report, "原审核人", False)

    left, right = published("公司长期激励", ids[:3]), published("销售试点激励", ids[3:])
    rag = SimpleNamespace()
    svc = rag.conflict_governance = ConflictGovernance(rag, store)
    app = FastAPI()
    app.include_router(create_knowledge_conflict_routes(rag, "secret"))
    client = TestClient(app)
    base = "/knowledge-conflicts/topics"
    route = f"{base}/{left['id']}/correct-members"
    move = {
        "action": "move",
        "target_topic_id": right["id"],
        "source_revision": left["revision"],
        "target_revision": right["revision"],
        "actor": "归组审核人",
        "reason": "销售方案是试点。",
        "claim_ids": [ids[1]],
    }
    assert client.post(route, json=move).status_code in (401, 403)
    client.headers["X-API-Key"] = "secret"
    assert client.post(route, json={**move, "claim_ids": [999]}).status_code == 409
    response = client.post(route, json=move)
    assert response.status_code == 200, response.text
    event = response.json()
    assert client.post(route, json=move).json() == event
    src = store.topic(left["id"])
    dst = store.topic(right["id"])
    assert src["corrections"] == dst["corrections"] == [event]
    assert not src["published_valid"] and not dst["published_valid"]
    assert (
        src["history"]
        and dst["history"]
        and src["generation_status"] == dst["generation_status"] == "queued"
    )
    assert {r["id"] for r in src["members"]} == {ids[0], ids[2]}
    assert {r["id"] for r in dst["members"]} == {ids[1], ids[3]}
    index = svc.topic_history.issues
    with store._db() as db:
        target_issue = db.execute(
            "SELECT id FROM issue_candidates WHERE promoted_topic=?", (right["id"],)
        ).fetchone()[0]
        source_issue = db.execute(
            "SELECT id FROM issue_candidates WHERE promoted_topic=?", (left["id"],)
        ).fetchone()[0]
        assert index._candidate_of(db, ids[1]) == target_issue
        assert (
            db.execute(
                "SELECT count(*) FROM issue_terms WHERE issue_id=? AND claim_id=?",
                (target_issue, ids[1]),
            ).fetchone()[0]
            > 0
        )
    # Replaying stale automatic assignment and promotion cannot undo the operator's selection.
    index.apply_discovery(
        [
            {
                "issue_id": source_issue,
                "claim_ids": [ids[1]],
                "role": "assertion",
                "reason": "",
                "decisive": [],
            }
        ]
    )
    index.promote(source_issue, 1)
    assert ids[1] not in [m["id"] for m in store.topic(src["id"])["members"]]
    merge = {**move, "action": "merge", "claim_ids": [], "reason": "两者实为同一试点。"}
    assert client.post(route, json=merge).status_code == 409
    merge.update(source_revision=src["revision"], target_revision=dst["revision"])
    merged = client.post(route, json=merge).json()
    assert merged["moved_claim_ids"] == [ids[0], ids[2]]
    assert len(store.topic(src["id"])["history"]) == 1
    assert store.topic(src["id"])["merged_into"] == dst["id"]
    assert (
        next(t for t in store.topics() if t["id"] == src["id"])["merged_into"]
        == dst["id"]
    )
    assert set(r["id"] for r in store.topic(dst["id"])["members"]) == set(ids)
    assert store.offer_topic_claims(src["id"], [ids[1]])["members"] == []
    with pytest.raises(ValueError, match="归并"):
        store.set_topic_members(src["id"], ids)
    assert client.post(route, json=merge).json() == merged
    # The next import can find the surviving issue using the moved evidence.
    late_text = "另一份纪要再次提出第1项建议。"
    store.enqueue("late", "late.md", {"late-0": late_text})
    late_job = store.take_job()
    store.finish(
        late_job,
        [
            {
                "subject": "议案1",
                "predicate": "建议",
                "value": "第1项建议",
                "quote": late_text,
            }
        ],
    )
    (late,) = store.claims_for_job(late_job["id"])
    index.index_claims([late])
    hits = {r["id"] for r in index.recall([late])["other"]}
    assert target_issue in hits and source_issue not in hits
    index.apply_discovery(
        [
            {
                "issue_id": target_issue,
                "claim_ids": [late["id"]],
                "role": "proposal",
                "reason": "",
                "decisive": [],
            }
        ]
    )
    index.promote(target_issue, 1)
    assert late["id"] in [m["id"] for m in store.topic(dst["id"])["members"]]
    assert store.topic(src["id"])["members"] == []


def test_topic_review_to_qa_and_withdrawal(tmp_path):
    store = GovernanceStore(tmp_path / "topics.sqlite3")
    for filename, value in (("discussion", "500"), ("notice", "600")):
        quote = f"The travel limit is {value}."
        store.enqueue(filename, filename, {filename: quote})
        store.finish(
            store.take_job(),
            [
                {
                    "subject": "Staff",
                    "predicate": "travel limit",
                    "value": value,
                    "quote": quote,
                }
            ],
        )
    seed = store.cases("open", 1, 0)[0]
    rag = SimpleNamespace(
        chunks_vdb=SimpleNamespace(query=AsyncMock(return_value=[{"id": "notice"}]))
    )
    svc = rag.conflict_governance = ConflictGovernance(rag, store)
    svc.topic_history.discover = AsyncMock()
    svc.backfill_state = "complete"
    app = FastAPI()
    app.include_router(create_knowledge_conflict_routes(rag, "secret"))
    app.include_router(create_query_routes(rag, "secret"))
    client = TestClient(app)
    base = "/knowledge-conflicts/topics"
    assert client.get(base).status_code in {401, 403}
    client.headers["X-API-Key"] = "secret"

    def search(view, question="What changed?"):
        response = client.post(
            "/query/governed-data", json={"question": question, "view": view}
        )
        assert response.status_code == 200
        return response.json()["claims" if view == "claims" else "topics"]

    store.resolve(seed["id"], "keep_both", "Separate source statements", "reviewer")
    assert [r["value"] for r in search("claims")] == ["600"]
    t = client.post(base, json={"title": "Travel policy", "case_id": seed["id"]}).json()
    detail = base + f"/{t['id']}"
    case_topics = f"/knowledge-conflicts/cases/{seed['id']}/topics"
    related = client.get(case_topics).json()
    assert [(row["id"], row["title"]) for row in related] == [(t["id"], t["title"])]
    assert related[0]["summary_text"] is None
    assert client.get("/knowledge-conflicts/cases/999999/topics").status_code == 404
    assert client.get(detail).json()["revision"] == t["revision"]
    assert client.get(base + "/publications").json() == []
    citations = [c["id"] for c in t["members"]]
    report = {
        "sentences": [
            {"text": "Two different limits appear.", "evidence_ids": citations}
        ],
        "current": [
            {"text": "Notice gives a 600 limit.", "evidence_ids": [citations[-1]]}
        ],
        "gaps": [],
        "critique": [],
    }
    t = store.save_topic_draft(t["id"], t["revision"], report)
    assert search("history") == []
    assert search("claims") == []
    publish = {
        "report": report,
        "revision": t["revision"],
        "actor": "reviewer",
        "approve_current": False,
    }
    assert client.post(detail + "/publish", json=publish).status_code == 200
    assert client.post(detail + "/publish", json=publish).status_code == 409
    feed = client.get(
        base + "/publications", params={"view": "history", "topic_id": t["id"]}
    ).json()
    assert {m["id"] for m in feed[0]["sources"]} == set(citations)
    assert client.get(base + "/publications?view=current").json() == []
    assert search("history") == feed
    assert feed[0]["sentences"] == report["sentences"]
    for source in feed[0]["sources"]:
        assert set(source) == {"id", "chunk_id", "doc_id", "file_path", "start_offset"}
    assert {m["quote"] for m in client.get(detail).json()["members"]} == {
        "The travel limit is 500.",
        "The travel limit is 600.",
    }
    assert search("claims") == []
    assert search("current") == []
    rag.chunks_vdb.query.return_value = []
    assert search("history", "Two different limits appear") == feed
    assert search("current", "Two different limits appear") == []
    rag.chunks_vdb.query.return_value = [{"id": "notice"}]
    publish.update(revision=client.get(detail).json()["revision"], approve_current=True)
    assert client.post(detail + "/publish", json=publish).status_code == 200
    current = search("current")[0]
    assert current["sentences"] == report["current"]
    assert current["sources"][0].keys() == feed[0]["sources"][0].keys()
    store.remove_document("notice")
    assert search("history") == []
    assert search("current") == []
    assert search("claims") == []
    assert client.get(base + "/publications").json() == []
    assert client.get(detail).json()["published_valid"] is False
