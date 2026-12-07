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
@pytest.mark.parametrize(
    "threshold,second_score,graph,quote,expected_calls",
    [
        pytest.param(0.5, 0.49, False, "行政部补充招聘资料。", 0, id="all-weak"),
        pytest.param(0.5, 0.50, False, "行政部补充招聘资料。", 1, id="at-threshold"),
        pytest.param(0.5, None, False, "行政部补充招聘资料。", 1, id="unknown-score"),
        pytest.param(0.5, 0.30, True, "行政部补充招聘资料。", 1, id="graph-match"),
        pytest.param(0.0, 0.30, False, "行政部补充招聘资料。", 1, id="gate-disabled"),
        pytest.param(0.5, 0.30, False, "撤回上次决定的招聘方案。", 1, id="withdrawal"),
        pytest.param(0.5, 0.30, False, "议案HR-17调整招聘材料。", 1, id="agenda-id"),
    ],
)
async def test_discovery_filters_a_complete_candidate_group_after_restart(
    tmp_path, monkeypatch, threshold, second_score, graph, quote, expected_calls
):
    monkeypatch.setenv("KNOWLEDGE_ISSUE_DISCOVERY_MIN_COSINE", str(threshold))
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    enqueue, _ = service(store, lambda _: "")
    add(store, "a", "研发组登记专利。", "软件", "授权", "专利")
    # B and C discuss recruitment materials across different departments.
    # This leaves a genuine comparison for the optional chunk-cosine gate.
    add(store, "b", "人事部整理招聘资料。", "人事部", "整理招聘资料", "招聘资料")
    enqueue.issues.index_claims(enqueue.issues.pending_claims())
    job, claim = add(store, "c", quote, "行政部", "补充招聘资料", "招聘")
    job["nearby_cosines"] = {"a-0": 0.25}
    if second_score is not None:
        job["nearby_cosines"]["b-0"] = second_score
    if graph:
        job["graph_neighbors"] = ["b-0"]
    await enqueue.observe_job(job, [claim], ["a-0", "b-0"])

    # The worker receives only the persisted job, never the in-memory scores.
    worker, calls = service(store, lambda _: json.dumps({"assignments": []}))
    await drain(worker)
    assert len(calls) == expected_calls
    assert worker.issues.discovery_counts() == {"done": 1}
    assert worker.issues.verified_claims([claim["id"]])[0]["quote"] == quote
    if not expected_calls:
        assert worker.issues.membership_reviews(10, 0) == []


@pytest.mark.asyncio
async def test_same_subject_and_field_override_low_chunk_cosine(tmp_path, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_ISSUE_DISCOVERY_MIN_COSINE", "0.6")
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    svc, calls = service(store, lambda _: json.dumps({"assignments": []}))
    add(store, "a", "客房费用最高300元。", "住宿", "住宿费限额", "300元")
    svc.issues.index_claims(svc.issues.pending_claims())
    job, claim = add(
        store, "b", "出差的住宿费上限为500元。", "住宿", "住宿费上限", "500元"
    )
    job["nearby_cosines"] = {"a-0": 0.25}
    await svc.observe_job(job, [claim], ["a-0"])
    await drain(svc)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_weak_cosine_cannot_hide_a_field_missing_from_topic_examples(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("KNOWLEDGE_ISSUE_DISCOVERY_MIN_COSINE", "0.6")
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    svc, calls = service(store, lambda _: json.dumps({"assignments": []}))
    claims = [
        {
            "subject": "住宿",
            "predicate": "金额",
            "value": "100元",
            "quote": "住宿金额100元。",
        },
        {
            "subject": "住宿",
            "predicate": "凭证",
            "value": "发票",
            "quote": "住宿凭证为发票。",
        },
    ]
    store.enqueue("old", "old.md", {"old-0": "".join(c["quote"] for c in claims)})
    job = store.take_job()
    assert store.finish(job, claims)
    indexed = store.claims_for_job(job["id"])
    svc.issues.index_claims(indexed)
    svc.issues.apply_discovery(
        [
            {
                "issue_id": issue_of(store, indexed[0]["id"]),
                "claim_ids": [row["id"] for row in indexed],
                "role": "assertion",
            }
        ]
    )

    job, claim = add(store, "new", "住宿金额500元。", "住宿", "金额", "500元")
    job["nearby_cosines"] = {"old-0": 0.25}
    await svc.observe_job(job, [claim], ["old-0"])
    await drain(svc)
    assert len(calls) == 1
    (candidate,) = json.loads(calls[0].splitlines()[-1])["candidates"]
    assert candidate["members"] == 2
    assert candidate["examples"][0]["quote"] == "住宿金额100元。"


@pytest.mark.asyncio
async def test_low_cosine_keeps_adjacent_ballot_even_when_it_has_no_claim(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("KNOWLEDGE_ISSUE_DISCOVERY_MIN_COSINE", "0.6")
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    svc, calls = service(store, lambda _: json.dumps({"assignments": []}))
    add(store, "old", "财务部核算租金。", "资产", "租赁", "租金")
    svc.issues.index_claims(svc.issues.pending_claims())
    quote = "行政部补充招聘资料。"
    ballot = "会议表决一致通过。"
    store.enqueue("new", "new.md", {"new-chunk-0": quote, "new-chunk-1": ballot})
    job = store.take_job()
    assert job["chunk_id"] == "new-chunk-0"
    claim = {"subject": "招聘", "predicate": "材料", "value": "资料", "quote": quote}
    assert store.finish(job, [claim])
    assert store.finish(store.take_job(), [])
    job["nearby_cosines"] = {"old-0": 0.25}
    await svc.observe_job(job, [claim], ["old-0"])
    await drain(svc)
    assert len(calls) == 1
    packet = json.loads(calls[0].splitlines()[-1])
    assert any(ballot in window["text"] for window in packet["adjacent"])


@pytest.mark.asyncio
async def test_high_chunk_cosine_and_shared_department_alone_do_not_use_the_model(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("KNOWLEDGE_ISSUE_DISCOVERY_MIN_COSINE", "0")
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    svc, calls = service(store, lambda _: json.dumps({"assignments": []}))
    add(store, "old", "采购部为货梯更换钢索。", "采购部", "货梯检修", "更换钢索")
    svc.issues.index_claims(svc.issues.pending_claims())
    job, claim = add(store, "new", "采购部订购冬装。", "采购部", "订购冬装", "冬装")
    job["nearby_cosines"] = {"old-0": 0.95}
    job["graph_neighbors"] = ["old-0"]

    await svc.observe_job(job, [claim], ["old-0"])
    await drain(svc)

    assert svc.issues.discovery_counts() == {"done": 1}
    assert calls == []
    assert svc.issues.membership_reviews(10, 0) == []


@pytest.mark.asyncio
async def test_two_unrelated_decisions_in_one_chunk_do_not_trigger_a_self_comparison(
    tmp_path,
):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    svc, calls = service(store, lambda _: json.dumps({"assignments": []}))
    claims = [
        {
            "subject": "采购部",
            "predicate": "订购冬装",
            "value": "购置",
            "quote": "采购部决定订购冬装。",
            "role": "decision",
        },
        {
            "subject": "车间",
            "predicate": "货梯检修",
            "value": "停机",
            "quote": "车间批准货梯停机检修。",
            "role": "approval",
        },
    ]
    store.enqueue(
        "minutes", "minutes.md", {"minutes-0": "".join(row["quote"] for row in claims)}
    )
    job = store.take_job()
    assert store.finish(job, claims)
    await svc.observe_job(job, claims, [])
    await drain(svc)

    assert svc.issues.discovery_counts() == {"done": 1}
    assert calls == []
    assert (
        len({issue_of(store, row["id"]) for row in store.claims_for_job(job["id"])})
        == 2
    )


@pytest.mark.asyncio
async def test_shared_motion_opposing_votes_outrank_unrelated_nearest_chunk(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    svc, calls = service(store, lambda _: json.dumps({"assignments": []}))
    old_vote = "采购部批准议案 PP-314，冷链货物无需二次检验。"
    _, vote = add(store, "vote", old_vote, "采购部", "冷链复检", "无需")
    add(store, "uniform", "采购部订购冬装。", "采购部", "订购冬装", "冬装")
    svc.issues.index_claims(svc.issues.pending_claims())
    vote_id = issue_of(store, vote["id"])
    job, claim = add(
        store,
        "new",
        "法务部否决 PP-314，要求冷链到仓后复检。",
        "法务部",
        "到仓检验",
        "复检",
    )
    job["nearby_cosines"] = {"uniform-0": 0.98, "vote-0": 0.12}
    await svc.observe_job(job, [claim], ["uniform-0", "vote-0"])
    await drain(svc)

    (prompt,) = calls
    (candidate,) = json.loads(prompt.splitlines()[-1])["candidates"]
    assert candidate["id"] == vote_id
    assert candidate["examples"][0]["quote"] == old_vote
    (review,) = svc.issues.membership_reviews(10, 0)
    assert review["id"] == claim["id"]
    assert [item["id"] for item in review["candidates"]] == [vote_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("assign_to_other_claims_candidate", [False, True])
async def test_each_claim_can_only_be_sent_for_review_against_its_own_matches(
    tmp_path, assign_to_other_claims_candidate
):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")

    def answer(prompt):
        if not assign_to_other_claims_candidate:
            return json.dumps({"assignments": []})
        packet = json.loads(prompt.splitlines()[-1])
        assert {row["id"] for row in packet["new_claims"]} == {
            cold_claim["id"],
            rail_claim["id"],
        }
        return json.dumps(
            {
                "assignments": [
                    {
                        "claim_ids": [cold_claim["id"]],
                        "issue_id": rail_issue,
                        "role": "assertion",
                    }
                ]
            }
        )

    svc, calls = service(store, answer)
    _, cold = add(
        store, "chill", "CR-88 要求冷藏在七度以下。", "药品", "冷藏温度", "七度"
    )
    _, rail = add(store, "rail", "RY-19 要求凭票补登积分。", "旅客", "积分补登", "凭票")
    svc.issues.index_claims(svc.issues.pending_claims())
    cold_issue, rail_issue = issue_of(store, cold["id"]), issue_of(store, rail["id"])
    claims = [
        {
            "subject": "仓库",
            "predicate": "冷藏温度",
            "value": "六度",
            "quote": "CR-88 指定六度冷藏。",
        },
        {
            "subject": "售票处",
            "predicate": "补登积分",
            "value": "电子票",
            "quote": "RY-19 新增电子票补登。",
        },
        {
            "subject": "市场部",
            "predicate": "印制年历",
            "value": "百份",
            "quote": "市场部印制年历一百份。",
        },
    ]
    store.enqueue("new", "new.md", {"new-0": "".join(row["quote"] for row in claims)})
    job = store.take_job()
    assert store.finish(job, claims)
    cold_claim, rail_claim, unrelated = store.claims_for_job(job["id"])
    await svc.observe_job(job, claims, ["chill-0", "rail-0"])
    await drain(svc)

    packets = [json.loads(prompt.splitlines()[-1]) for prompt in calls]
    assert {row["id"] for packet in packets for row in packet["new_claims"]} == {
        cold_claim["id"],
        rail_claim["id"],
    }
    assert {
        row["id"]: set(row["candidate_ids"])
        for packet in packets
        for row in packet["new_claims"]
    } == {cold_claim["id"]: {cold_issue}, rail_claim["id"]: {rail_issue}}
    reviews = {
        review["id"]: {c["id"] for c in review["candidates"]}
        for review in svc.issues.membership_reviews(10, 0)
    }
    assert reviews == {
        cold_claim["id"]: {cold_issue},
        rail_claim["id"]: {rail_issue},
    }
    assert issue_of(store, cold_claim["id"]) not in {cold_issue, rail_issue}
    assert (
        svc.issues.verified_claims([unrelated["id"]])[0]["quote"] == unrelated["quote"]
    )


@pytest.mark.asyncio
async def test_budget_splits_long_claims_and_keeps_adjacent_vote(tmp_path, monkeypatch):
    budget = 2500
    monkeypatch.setenv("KNOWLEDGE_ISSUE_DISCOVERY_PROMPT_TOKENS", str(budget))
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    svc, calls = service(store, lambda _: json.dumps({"assignments": []}))
    svc.rag.tokenizer = SimpleNamespace(encode=list)
    _, prior = add(
        store,
        "prior",
        "议案 GW-22 的冷链采样流程要求逐车抽检。",
        "冷链采样",
        "抽检流程",
        "逐车",
    )
    svc.issues.index_claims(svc.issues.pending_claims())
    prior_issue = issue_of(store, prior["id"])
    detail = '承运人填写"交接单"，登记样品编号与冷藏箱的温度。' * 15
    claims = [
        {
            "subject": f"第{i}号仓库",
            "predicate": "冷链采样程序",
            "value": "每车留样",
            "quote": f"议案 GW-22 在第{i}号仓库执行，每车需留样。{detail}",
        }
        for i in range(1, 10)
    ]
    ballot = "表决一致通过 GW-22 逐车留样。"
    store.enqueue(
        "new",
        "new.md",
        {
            "new-chunk-0": "\n".join(claim["quote"] for claim in claims),
            "new-chunk-1": "现场人员核对资料。" * 200 + ballot,
        },
    )
    job = store.take_job()
    assert job["chunk_id"] == "new-chunk-0"
    assert store.finish(job, claims)
    assert store.finish(store.take_job(), [])
    expected_ids = {row["id"] for row in store.claims_for_job(job["id"])}
    await svc.observe_job(job, claims, ["prior-0"])
    await drain(svc)

    assert svc.issues.discovery_counts() == {"done": 1}
    assert len(calls) > 1
    assert max(len(svc.rag.tokenizer.encode(prompt)) for prompt in calls) <= budget
    packets = [json.loads(prompt.splitlines()[-1]) for prompt in calls]
    compared = {
        row["id"]
        for packet in packets
        if any(candidate["id"] == prior_issue for candidate in packet["candidates"])
        for row in packet["new_claims"]
    }
    assert compared == expected_ids
    assert any(ballot in w["text"] for packet in packets for w in packet["adjacent"])


@pytest.mark.asyncio
async def test_more_independent_motions_than_slots_still_get_their_own_comparisons(
    tmp_path, monkeypatch
):
    from lightrag.conflict_governance import discovery_context, topic_service

    limit = 8
    monkeypatch.setattr(topic_service, "MAX_PACKET_ISSUES", limit)
    monkeypatch.setattr(discovery_context, "MAX_PACKET_ISSUES", limit)
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    svc, calls = service(store, lambda _: json.dumps({"assignments": []}))
    subjects = [
        ("CR-88", "药库", "冷藏温度", "七度", "五度"),
        ("RY-19", "客运", "积分补登", "凭票", "实名"),
        ("LW-55", "车间", "设备检修", "停机", "轮修"),
        ("VT-34", "校办", "档案解密", "不公开", "公开"),
        ("PB-21", "茶园", "灌溉周期", "一周", "三天"),
        ("SN-76", "矿区", "井口照明", "常亮", "感应"),
        ("DH-15", "展馆", "布展时间", "清晨", "傍晚"),
        ("NM-25", "渔场", "捕捞网眼", "三寸", "两寸"),
        ("XF-33", "剧院", "入场验证", "原票", "扫码"),
        ("MB-84", "果园", "苗木间距", "四米", "两米"),
    ]
    proposals = {}
    claims = []
    for ref, subject, predicate, old, new in subjects:
        _, historical = add(
            store,
            ref,
            f"{ref} 的{subject}{predicate}为{old}。",
            subject,
            predicate,
            old,
        )
        proposals[ref] = historical["id"]
        claims.append(
            {
                "subject": subject,
                "predicate": predicate,
                "value": new,
                "quote": f"{ref} 将{subject}{predicate}改为{new}。",
            }
        )
    svc.issues.index_claims(svc.issues.pending_claims())
    store.enqueue("new", "new.md", {"new-0": "".join(row["quote"] for row in claims)})
    job = store.take_job()
    assert store.finish(job, claims)
    new_ids = [row["id"] for row in store.claims_for_job(job["id"])]
    await svc.observe_job(job, claims, [ref + "-0" for ref in proposals])
    await drain(svc)

    packets = [json.loads(prompt.splitlines()[-1]) for prompt in calls]
    assert len(packets) >= 2
    assert all(len(packet["candidates"]) <= limit for packet in packets)
    seen = {
        (row["id"], c["id"])
        for packet in packets
        for row in packet["new_claims"]
        for c in packet["candidates"]
    }
    assert all(
        (claim_id, issue_of(store, old_id)) in seen
        for claim_id, old_id in zip(new_ids, proposals.values(), strict=True)
    )


@pytest.mark.asyncio
async def test_each_fact_reviews_at_most_three_of_many_plausible_histories(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    svc, calls = service(store, lambda _: json.dumps({"assignments": []}))
    for i in range(7):
        add(
            store,
            f"old-{i}",
            f"LY-26 的油压上限为{i + 5}兆帕。",
            "泵站",
            "油压上限",
            f"{i + 5}兆帕",
        )
    svc.issues.index_claims(svc.issues.pending_claims())
    job, claim = add(
        store, "new", "LY-26 将油压上限提高到十二兆帕。", "泵站", "油压上限", "十二兆帕"
    )
    await svc.observe_job(job, [claim], [f"old-{i}-0" for i in range(7)])
    await drain(svc)

    packets = [json.loads(prompt.splitlines()[-1]) for prompt in calls]
    seen = {candidate["id"] for packet in packets for candidate in packet["candidates"]}
    assert len(seen) == 3
    (review,) = svc.issues.membership_reviews(10, 0)
    assert review["id"] == claim["id"]
    assert {candidate["id"] for candidate in review["candidates"]} == seen


@pytest.mark.asyncio
async def test_contradictory_split_page_assignments_do_not_merge_two_historical_issues(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("KNOWLEDGE_ISSUE_DISCOVERY_PROMPT_TOKENS", "1650")
    store = GovernanceStore(tmp_path / "ledger.sqlite3")

    def pick_first(prompt):
        packet = json.loads(prompt.splitlines()[-1])
        return json.dumps(
            {
                "assignments": [
                    {
                        "claim_ids": [packet["new_claims"][0]["id"]],
                        "issue_id": packet["candidates"][0]["id"],
                        "role": "assertion",
                    }
                ]
            }
        )

    svc, calls = service(store, pick_first)
    svc.rag.tokenizer = SimpleNamespace(encode=list)
    older = []
    for doc, value in [("north", "七度"), ("south", "五度")]:
        text = (
            f"{doc} 药品冷藏温度上限为{value}。"
            + "承运人持续记录到货前储藏温度，从交货时开始逐箱采集读数。" * 15
        )
        _, claim = add(store, doc, text, "药品", "冷藏温度上限", value)
        older.append(claim["id"])
    svc.issues.index_claims(svc.issues.pending_claims())
    original = [issue_of(store, cid) for cid in older]
    assert len(set(original)) == 2
    job, new = add(
        store,
        "new",
        "仓储通知将药品冷藏温度上限改为六度。",
        "药品",
        "冷藏温度上限",
        "六度",
    )
    await svc.observe_job(job, [new], ["north-0", "south-0"])
    await drain(svc)

    assert svc.issues.discovery_counts() == {"done": 1}
    assert len(calls) >= 2
    assert [issue_of(store, cid) for cid in older] == original
    assert issue_of(store, new["id"]) not in original
    (review,) = svc.issues.membership_reviews(10, 0)
    assert review["id"] == new["id"]
    assert {candidate["id"] for candidate in review["candidates"]} == set(original)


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
