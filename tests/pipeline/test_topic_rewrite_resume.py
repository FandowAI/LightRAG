"""Exercise the writer, durable snapshot and publication boundary together."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from lightrag.conflict_governance.store import GovernanceStore
from lightrag.conflict_governance.topic_service import TopicHistoryService

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
async def test_idle_draft_pollers_share_negative_result_and_wake_for_new_work(tmp_path):
    store = GovernanceStore(tmp_path / "idle.sqlite")
    svc = TopicHistoryService(SimpleNamespace(), store)
    count = 0
    take = store.take_topic_generation_window

    def counted(*args):
        nonlocal count
        count += 1
        return take(*args)

    store.take_topic_generation_window = counted
    assert await asyncio.gather(*(svc._poll_draft() for _ in range(20))) == [None] * 20
    assert count == 1
    svc.wake.set()
    assert await svc._poll_draft() is None
    assert count == 2


@pytest.mark.asyncio
async def test_failed_last_page_resumes_and_late_evidence_gets_a_separate_edition(
    tmp_path, monkeypatch
):
    for option in (
        "TOPIC_SUPPLEMENT",
        "REWRITE_REVIEW",
        "REWRITE_LLM_ENABLED",
        "DEBATE_LLM_ENABLED",
    ):
        monkeypatch.setenv("KNOWLEDGE_" + option, "false")
    monkeypatch.setenv("KNOWLEDGE_REWRITE_MAX_BLOCKS", "2")
    store = GovernanceStore(tmp_path / "topic.sqlite")
    ids = []
    for name in "甲乙丙丁戊己":
        quote = f"{name}组建议安排设备维护。"
        store.enqueue(name, name + ".md", {name: quote})
        job = store.take_job()
        assert store.finish(
            job,
            [{"subject": name, "predicate": "建议", "value": "维护", "quote": quote}],
        )
        ids.append(store.claims_for_job(job["id"])[0]["id"])
    topic_id = store.create_topic("设备维护安排")["id"]
    store.offer_topic_claims(topic_id, ids[:2])
    draft_calls = []
    fail_on = ids[4]
    append_during_write = False

    async def model(prompt, **kwargs):
        nonlocal append_during_write
        packet = json.loads(prompt.splitlines()[-1])
        if "new_lines" in packet:
            return json.dumps(
                {
                    "links": [
                        {"kind": "independent", "new_line": i}
                        for i in range(len(packet["new_lines"]))
                    ]
                }
            )
        page = [row["id"] for row in packet["members"]]
        draft_calls.append(page)
        if fail_on in page:
            raise TimeoutError("test provider unavailable")
        if append_during_write:
            store.offer_topic_claims(topic_id, ids[5:])
            append_during_write = False
        lines = [
            {"text": r["quote"], "evidence_ids": [r["id"]]} for r in packet["members"]
        ]
        return json.dumps(
            {
                "sentences": lines,
                "current": [],
                "gaps": [],
                "review_needed": False,
                "unverified_pairs": [],
                "focus": {
                    "kind": "互补说明",
                    "question": "如何安排设备维护？",
                    "positions": [{"label": "讨论意见", **lines[0]}],
                },
            },
            ensure_ascii=False,
        )

    rag = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=list),
        _role_llm_states={"extract": SimpleNamespace(wrapped=model)},
    )
    svc = TopicHistoryService(rag, store)

    def lease():
        return store.take_topic_generation_window(1, svc.rewrite_blocks)

    def published_sources():
        with store._db() as db:
            rows = db.execute(
                "SELECT report FROM history_publications WHERE topic_id=? AND valid=1",
                (topic_id,),
            ).fetchall()
            assert len(rows) == 1
            return {
                i
                for line in json.loads(rows[0][0])["sentences"]
                for i in line["evidence_ids"]
            }

    await svc._generate(*lease())
    assert published_sources() == set(ids[:2])
    store.offer_topic_claims(topic_id, ids[2:5])
    frozen, token = lease()
    with pytest.raises(TimeoutError):
        await svc._generate(frozen, token)
    assert store.fail_topic_generation(
        topic_id, frozen["revision"], token, "TimeoutError"
    )
    assert published_sources() == set(ids[:2])

    # Restart with a fresh service and ledger connection, preserving the last accepted page.
    store = GovernanceStore(tmp_path / "topic.sqlite")
    svc = TopicHistoryService(rag, store)
    store.request_topic_generation(topic_id)
    fail_on = None
    append_during_write = True
    draft_calls.clear()
    await svc._generate(*lease())
    assert draft_calls == [[ids[4]]]
    assert published_sources() == set(ids[:5])
    await svc._generate(*lease())
    assert draft_calls == [[ids[4]], [ids[5]]]
    assert published_sources() == set(ids)
    assert lease() is None
    with store._db() as db:
        assert (
            db.execute("SELECT count(*) FROM history_publications").fetchone()[0] == 3
        )
