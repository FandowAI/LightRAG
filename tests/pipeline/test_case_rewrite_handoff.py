"""Pairs do not require a five-call debate to reach concrete-issue writing."""

import json
from types import SimpleNamespace

import pytest

from lightrag.conflict_governance.cpt_export import export_cpt
from lightrag.conflict_governance.store import GovernanceStore
from lightrag.conflict_governance.topic_service import TopicHistoryService

pytestmark = pytest.mark.offline
TITLE = "培训材料预算是多少？"
OFFERS = ["甲份记录的培训材料预算为500元。", "乙份记录的培训材料预算为650元。"]
SUMMARY = "两份记录分别记载培训材料预算为500元和650元。"


def add_two(store):
    store.enqueue("d", "内部汇编.md", {"d-0": "".join(OFFERS)}, expected_chunks=1)
    job = store.take_job()
    claims = [
        dict(
            subject="培训材料", predicate="预算金额", value=value, quote=quote, scope=""
        )
        for value, quote in zip(["500元", "650元"], OFFERS)
    ]
    assert store.finish(job, claims, queue_debates=False, discover_issues=True)
    (case,) = store.cases("open")
    assert store.get_debate(case["id"])["status"] == "none"
    return job, claims, case


@pytest.mark.asyncio
@pytest.mark.parametrize("confirm", [True, False])
async def test_two_same_chunk_claims_are_compared_without_a_debate(
    tmp_path, monkeypatch, confirm
):
    store = GovernanceStore(tmp_path / "test.sqlite3")
    monkeypatch.setenv("KNOWLEDGE_REWRITE_LLM_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_DEBATE_LLM_ENABLED", "false")
    monkeypatch.setenv("KNOWLEDGE_TOPIC_SUPPLEMENT", "false")
    monkeypatch.setenv("KNOWLEDGE_REWRITE_REVIEW", "false")
    calls = []

    async def model(prompt, **kwargs):
        packet = json.loads(prompt.splitlines()[-1])
        if "new_claims" in packet:
            calls.append("discovery")
            ids = [r["id"] for r in packet["new_claims"]]
            assert len(ids) == 2
            return json.dumps(
                {
                    "assignments": [
                        {
                            "claim_ids": ids,
                            "title": TITLE,
                            "kind": "issue",
                            "role": "assertion",
                            "reason": "",
                            "decisive": [],
                        }
                    ]
                    if confirm
                    else []
                }
            )
        calls.append("rewrite")
        ids = [r["id"] for r in packet["members"]]
        return json.dumps(
            {
                "sentences": [{"text": SUMMARY, "evidence_ids": ids}],
                "current": [],
                "gaps": [],
                "unverified_pairs": [],
                "review_needed": False,
                "focus": {
                    "kind": "证据不足",
                    "question": TITLE,
                    "positions": [
                        {"label": "两份记录", "text": SUMMARY, "evidence_ids": ids}
                    ],
                },
            }
        )

    svc = TopicHistoryService(
        SimpleNamespace(_role_llm_states={"extract": SimpleNamespace(wrapped=model)}),
        store,
    )
    job, claims, case = add_two(store)
    await svc.observe_job(job, claims, [])
    await svc.process_discovery(svc.issues.take_discovery_job())
    assert calls == ["discovery"]
    assert store.get_debate(case["id"])["status"] == "none"
    if confirm:
        await svc._generate(*store.take_topic_generation())
        assert calls == ["discovery", "rewrite"]
        (paragraph,) = export_cpt(store)["paragraphs"]
        assert paragraph["kind"] == "rewrite" and paragraph["text"] == SUMMARY
    else:
        assert store.topics() == []
    assert store.get_case(case["id"])["status"] == "open"


def test_manual_finding_creates_one_writer_task_and_late_discovery_reuses_it(tmp_path):
    from lightrag.conflict_governance.issue_index import IssueIndex

    store = GovernanceStore(tmp_path / "test.sqlite3")
    job, _, case = add_two(store)
    store.resolve(case["id"], "choose_right", "核实预算决议", "经办人")
    store.resolve(case["id"], "choose_right", "核实预算决议", "经办人")
    topic, token = store.take_topic_generation()
    ids = [r["id"] for r in topic["members"]]
    assert ids == [case["left"]["id"], case["right"]["id"]]
    assert store.finish_topic_generation(
        topic["id"],
        topic["revision"],
        token,
        {
            "sentences": [{"text": SUMMARY, "evidence_ids": ids}],
            "current": [],
            "gaps": [],
            "critique": [],
        },
    )
    (paragraph,) = export_cpt(store)["paragraphs"]
    assert SUMMARY in paragraph["text"] and "经核实" in paragraph["text"]
    index = IssueIndex(store)
    index.index_claims(store.claims_for_job(job["id"]))
    (target,) = index.apply_discovery(
        [
            {
                "claim_ids": ids,
                "title": TITLE,
                "role": "assertion",
                "kind": "issue",
            }
        ]
    )
    assert index.promote(target, min_docs=1) == topic["id"]
    assert len(store.topics()) == 1 and store.take_topic_generation() is None
