"""Automatic issue discovery: adjudication, promotion, failure durability, scale."""

import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest

from lightrag.conflict_governance.detection import extract_claims
from lightrag.conflict_governance.store import GovernanceStore
from lightrag.conflict_governance.topic_service import TopicHistoryService

pytestmark = pytest.mark.offline


async def until(load, timeout=5):
    async def poll():
        while True:
            value = await asyncio.to_thread(load)
            if value:
                return value
            await asyncio.sleep(0.02)

    return await asyncio.wait_for(poll(), timeout)


def add(store, doc, text, subject, predicate, value, role=None, reason=None):
    store.enqueue(doc, doc + ".md", {doc + "-0": text})
    job = store.take_job()
    claim = {"subject": subject, "predicate": predicate, "value": value, "quote": text}
    if role:
        claim["role"] = role
    if reason:
        claim["reason"] = reason
    assert store.finish(job, [claim])
    row = store.claims_for_job(job["id"])[0]
    return job, {**claim, "id": row["id"]}


def service(store, answer):
    calls = []

    async def complete(prompt, **kwargs):
        calls.append(prompt)
        result = answer(prompt)
        if isinstance(result, Exception):
            raise result
        return result

    rag = SimpleNamespace(
        _role_llm_states={"extract": SimpleNamespace(wrapped=complete)}
    )
    return TopicHistoryService(rag, store), calls


async def drain(svc):
    row = svc.issues.take_discovery_job()
    assert row is not None
    await svc.process_discovery(row)


def issue_of(store, claim_id):
    with store._db() as db:
        return db.execute(
            "SELECT issue_id FROM issue_members WHERE claim_id=?", (claim_id,)
        ).fetchone()[0]


@pytest.mark.asyncio
async def test_complementary_reason_joins_a_promoted_issue_and_queues_regeneration(
    tmp_path,
):
    store = GovernanceStore(tmp_path / "w.sqlite3")

    def answer(prompt):
        return json.dumps({"assignments": []})

    svc, calls = service(store, answer)
    first_job, first = add(
        store,
        "a",
        "会上建议允许员工自行选择激励期限。",
        "员工",
        "选择激励期限",
        "允许",
        role="proposal",
    )
    await svc.observe_job(first_job, [first], [])
    await drain(svc)
    # A lone proposal stays raw: one passage is not enough to open a topic.
    assert store.topics() == []
    target = issue_of(store, first["id"])

    second_job, second = add(
        store,
        "b",
        "一线认为激励期限由自己挑选更灵活。",
        "一线",
        "挑选激励期限",
        "自行",
        role="reason",
        reason="更灵活",
    )

    def answer(prompt):
        return json.dumps(
            {
                "assignments": [
                    {
                        "claim_ids": [second["id"]],
                        "issue_id": target,
                        "role": "reason",
                        "reason": "更灵活",
                        "decisive": [],
                    }
                ]
            }
        )

    svc, calls = service(store, answer)
    await svc.observe_job(second_job, [second], [])
    await drain(svc)
    assert len(calls) == 1  # one adjudication for the related chunk
    (topic,) = store.topics()
    assert topic["member_count"] == 2 and topic["generation_status"] == "queued"
    with store._db() as db:
        reason = db.execute(
            "SELECT reason FROM issue_members WHERE issue_id=? AND claim_id=?",
            (target, second["id"]),
        ).fetchone()[0]
    assert reason == "更灵活"
    assert store.cases("open") == []


@pytest.mark.asyncio
async def test_provider_failure_keeps_candidates_and_requeues_the_discovery_job(
    tmp_path,
):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    svc, _ = service(store, lambda prompt: json.dumps({"assignments": []}))
    first_job, first = add(
        store, "a", "员工可自选激励期限。", "员工", "激励期限", "自选"
    )
    await svc.observe_job(first_job, [first], [])
    await drain(svc)

    second_job, second = add(
        store, "b", "激励期限也可由一线自行挑选。", "一线", "激励期限", "自行"
    )
    boom = service(store, lambda prompt: RuntimeError("provider down"))
    await boom[0].observe_job(second_job, [second], [])
    await drain(boom[0])
    counts = boom[0].issues.discovery_counts()
    assert counts == {"done": 1, "queued": 1}
    assert boom[0].issues.stats()["candidates"] == {"open": 2}
    # An unassigned claim keeps its own candidate: an unsure model never merges it.
    assert issue_of(store, second["id"]) != issue_of(store, first["id"])
    assert store.topics() == []


@pytest.mark.asyncio
async def test_backfill_builds_the_index_and_adjudicates_old_documents(tmp_path):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    _first_job, first = add(
        store, "a", "员工可自选激励期限。", "员工", "激励期限", "自选"
    )
    _second_job, second = add(
        store, "b", "激励期限应统一执行。", "员工", "激励期限", "统一"
    )

    def answer(prompt):
        return json.dumps({"assignments": []})

    svc, _ = service(store, answer)
    assert await svc.backfill_issues() is True
    assert svc.issues.stats()["indexed_claims"] == 2
    assert await svc.backfill_issues() is False
    assert svc.backfill_state == "complete"
    first_issue = issue_of(store, first["id"])

    def answer(prompt):
        return json.dumps(
            {
                "assignments": [
                    {
                        "claim_ids": [second["id"]],
                        "issue_id": first_issue,
                        "role": "assertion",
                        "reason": "",
                        "decisive": [],
                    }
                ]
            }
        )

    svc, _ = service(store, answer)
    await drain(svc)
    await drain(svc)
    (topic,) = store.topics()
    assert topic["member_count"] == 2


@pytest.mark.asyncio
async def test_recall_over_a_thousand_documents_stays_bounded(tmp_path):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    from lightrag.conflict_governance.issue_index import IssueIndex

    index = IssueIndex(store)
    with store._db(write=True) as db:
        for i in range(1000):
            doc, chunk = f"bulk-{i}", f"bulk-{i}-0"
            if i == 0:
                text, subject, predicate = (
                    "第0份材料提出让员工自行选择激励期限。",
                    "员工",
                    "选择激励期限",
                )
            else:
                text, subject, predicate = (
                    f"第{i}份材料记载主题词{i}号事项。",
                    f"主题词{i}",
                    "事项",
                )
            job_id = db.execute(
                "INSERT INTO jobs(doc_id,chunk_id,file_path,text,state) VALUES(?,?,?,?,?)",
                (doc, chunk, doc + ".md", text, "done"),
            ).lastrowid
            db.execute(
                """INSERT INTO claims(job_id,topic,subject,predicate,value,scope,quote,start_offset)
                VALUES(?,?,?,?,?,?,?,0)""",
                (
                    job_id,
                    f"{subject}::{predicate}",
                    subject,
                    predicate,
                    str(i),
                    "",
                    text,
                ),
            )
    index.index_claims(index.pending_claims(2000))
    _late_job, late = add(
        store,
        "late",
        "第1001份材料再次讨论激励期限由员工自行挑选。",
        "员工",
        "选择激励期限",
        "自行",
    )
    index.index_claims(index.pending_claims())
    recalled = index.recall([late])
    assert len(recalled["other"]) <= 8
    with store._db() as db:
        early_id = db.execute(
            "SELECT id FROM issue_candidates WHERE fingerprint=?", ("claim:1",)
        ).fetchone()[0]
        unrelated = db.execute(
            "SELECT issue_id FROM issue_members WHERE claim_id=500"
        ).fetchone()[0]
    assert recalled["other"][0]["id"] == early_id
    assert unrelated not in [row["id"] for row in recalled["other"]]


@pytest.mark.asyncio
async def test_interrupted_promotion_is_reopened_and_can_run_again(tmp_path):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    from lightrag.conflict_governance.issue_index import IssueIndex

    index = IssueIndex(store)
    _first_job, first = add(
        store, "a", "员工可自选激励期限。", "员工", "激励期限", "自选"
    )
    _second_job, second = add(
        store, "b", "激励期限也可由一线自行挑选。", "一线", "激励期限", "自行"
    )
    index.index_claims([first, second])
    issue = issue_of(store, first["id"])
    index.apply_discovery(
        [
            {
                "claim_ids": [second["id"]],
                "issue_id": issue,
                "role": "assertion",
                "reason": "",
                "decisive": [],
            }
        ]
    )
    with store._db(write=True) as db:
        db.execute("""CREATE TRIGGER fail_promotion BEFORE INSERT ON history_members
            BEGIN SELECT RAISE(ABORT, 'interrupted handoff'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="interrupted handoff"):
        index.promote(issue, 1)
    assert store.topics() == []
    view = index.promotion_view(issue)
    assert view["status"] == "open" and view["ready"] is True
    with store._db(write=True) as db:
        db.execute("DROP TRIGGER fail_promotion")
    one, two = await asyncio.gather(
        *(asyncio.to_thread(index.promote, issue, 1) for _ in range(2))
    )
    assert one == two
    (topic,) = store.topics()
    assert topic["member_count"] == 2 and topic["generation_status"] == "queued"


def test_promotion_preserves_every_member_including_late_ballot(tmp_path):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    svc, _ = service(store, lambda _: "")
    index = svc.issues
    with store._db(write=True) as db:
        issue = db.execute("""INSERT INTO issue_candidates(fingerprint,title,created_at,updated_at)
                              VALUES('test','激励期限',0,0)""").lastrowid
        for n in range(121):
            quote = f"第{n}条补充意见" if n != 120 else "会议表决采用自选方案。"
            job_id = db.execute(
                """INSERT INTO jobs(doc_id,chunk_id,file_path,text,state)
                VALUES('doc',?,'doc.md',?,'done')""",
                (f"chunk-{n}", quote),
            ).lastrowid
            claim_id = db.execute(
                """INSERT INTO claims(job_id,topic,subject,predicate,value,scope,quote,start_offset)
                VALUES(?,'员工::激励期限','员工','激励期限',?,'',?,0)""",
                (job_id, quote, quote),
            ).lastrowid
            db.execute(
                """INSERT INTO issue_members(issue_id,claim_id,role,reason,created_at)
                          VALUES(?,?,?,'',0)""",
                (issue, claim_id, "decision" if n == 120 else "proposal"),
            )
    tid = index.promote(issue, 1)
    assert len(store.topic(tid)["members"]) == 121
    assert index.promote(issue, 1) == tid
    assert store.topic(tid)["members"][-1]["quote"] == "会议表决采用自选方案。"


@pytest.mark.asyncio
async def test_discovery_renews_until_handoff_and_retries_handoff_failure(
    tmp_path, monkeypatch
):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    svc, _ = service(store, lambda _: "")
    job, claim = add(
        store, "late", "会上建议自选激励期限。", "员工", "激励期限", "自选"
    )
    await svc.observe_job(job, [claim], [])
    index = svc.issues
    index.lease_seconds = 0.6
    entered, renewed = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()
    renew = index.renew_discovery_job

    def track_renew(context):
        result = renew(context)
        if result:
            loop.call_soon_threadsafe(renewed.set)
        return result

    async def interrupted(ids, context):
        entered.set()
        await renewed.wait()
        assert index.discovery_counts() == {"running": 1}
        raise RuntimeError("injected promotion failure")

    monkeypatch.setattr(index, "renew_discovery_job", track_renew)
    monkeypatch.setattr(svc, "promote_issues", interrupted)
    await asyncio.wait_for(drain(svc), 5)
    assert entered.is_set() and renewed.is_set()
    assert index.discovery_counts() == {"queued": 1}


@pytest.mark.asyncio
async def test_pre_generation_supplement_adds_one_validated_decisive_hit(tmp_path):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    _first_job, first = add(
        store, "a", "会上建议员工自选激励期限。", "员工", "选择激励期限", "允许"
    )
    _second_job, second = add(
        store,
        "b",
        "会议表决决定采用自选激励期限方案。",
        "会议",
        "表决",
        "采用自选激励期限方案",
    )
    topic = store.create_topic("员工能否自选激励期限")
    store.set_topic_members(topic["id"], [first["id"]], topic["revision"])
    store.request_topic_generation(topic["id"])

    def answer(prompt):
        return json.dumps({"ids": [second["id"]]})

    svc, calls = service(store, answer)
    leased, token = store.take_topic_generation()
    # Added evidence starts a new edition, so the leased writer must stand down.
    assert await svc._supplement_topic(leased, token) is False
    detail = store.topic(topic["id"])
    assert {m["id"] for m in detail["members"]} == {first["id"], second["id"]}
    assert len(calls) == 1
    # The new edition is already marked done: no second selection, writer may proceed.
    assert not svc.issues.complete_supplement(
        leased["id"], leased["revision"], token, []
    )
    leased, token = store.take_topic_generation()
    assert await svc._supplement_topic(leased, token) is True
    assert len(calls) == 1


@pytest.mark.parametrize("separate", [False, True])
def test_supplement_respects_pending_or_separate_human_membership(tmp_path, separate):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    svc, _ = service(store, lambda _: "")
    index = svc.issues
    _, first = add(store, "a", "员工可自选激励期限。", "员工", "激励期限", "自选")
    _, second = add(
        store, "b", "销售团队试点自选激励期限。", "销售", "试点激励期限", "自选"
    )
    index.index_claims([first, second])
    issue = issue_of(store, first["id"])
    topic = store.create_topic("员工激励期限由谁决定")
    store.offer_topic_claims(topic["id"], [first["id"]])
    index.mark_promoted(issue, topic["id"])
    index.record_uncertain([second["id"]], [issue], "请核实试点适用范围")
    if separate:
        index.decide_membership(second["id"], None)
    leased, token = store.take_topic_generation()
    assert index.complete_supplement(
        topic["id"], leased["revision"], token, [second["id"]]
    )
    assert [row["id"] for row in store.topic(topic["id"])["members"]] == [first["id"]]


@pytest.mark.asyncio
async def test_supplement_runs_before_the_writer_sees_the_topic(tmp_path, monkeypatch):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    _first_job, first = add(
        store, "a", "会上建议员工自选激励期限。", "员工", "选择激励期限", "允许"
    )
    _second_job, second = add(
        store,
        "b",
        "会议表决决定采用自选激励期限方案。",
        "会议",
        "表决",
        "采用自选激励期限方案",
    )
    topic = store.create_topic("员工能否自选激励期限")
    store.set_topic_members(topic["id"], [first["id"]], topic["revision"])
    store.request_topic_generation(topic["id"])
    seen = {}

    async def fake_report(title, members, complete, search=None):
        seen["ids"] = {m["id"] for m in members}
        return {
            "sentences": [
                {
                    "text": "讨论后决定采用自选激励期限方案。",
                    "evidence_ids": sorted(seen["ids"]),
                }
            ],
            "current": [],
            "gaps": [],
            "critique": [],
        }

    from lightrag.conflict_governance import topic_writer

    monkeypatch.setattr(topic_writer, "generate_topic_report", fake_report)
    svc, _ = service(store, lambda prompt: json.dumps({"ids": [second["id"]]}))
    worker = asyncio.create_task(svc.run())
    try:
        await until(lambda: store.topic_publications(), 5)
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
    assert seen["ids"] == {first["id"], second["id"]}


@pytest.mark.asyncio
async def test_extraction_keeps_only_a_grounded_role_and_reason():
    text = "会上建议允许员工自行选择激励期限，理由是更灵活。"
    response = json.dumps(
        [
            {
                "subject": "员工",
                "predicate": "选择激励期限",
                "value": "允许",
                "quote": "会上建议允许员工自行选择激励期限",
                "role": "提议",
                "reason": "更灵活",
            }
        ],
        ensure_ascii=False,
    )

    async def llm(prompt, **kwargs):
        return response

    (claim,) = await extract_claims(text, llm)
    assert claim["role"] == "proposal" and claim["reason"] == "更灵活"

    fabricated = response.replace("更灵活", "没有这句")

    async def bad(prompt):
        return fabricated

    (claim,) = await extract_claims(text, bad)
    assert "reason" not in claim
