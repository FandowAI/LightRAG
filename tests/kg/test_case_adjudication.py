"""Case recommendations become durable, retrievable decisions using their original citations."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from lightrag.conflict_governance.store import GovernanceStore

pytestmark = pytest.mark.offline


def add(s, doc, value):
    quote = f"住宿标准是{value}。"
    s.enqueue(doc, doc, {doc: quote})
    job = s.take_job()
    s.finish(
        job, [dict(subject="住宿费", predicate="金额", value=value, quote=quote)], True
    )


def done(
    s, action, rewrite="两份材料分别记载500元和650元。", question="住宿标准如何变化？"
):
    case, token = s.take_debate()
    ids = [case["left"]["id"], case["right"]["id"]]
    result = dict(
        recommendation=action,
        rationale="两条来源适用范围有待核实。",
        missing_evidence="正式适用范围" if action == "defer" else "",
        rounds=[dict(role="主持人", evidence_ids=ids)],
        rewrite=rewrite,
        rewrite_title=question,
    )
    assert s.settle_debate(case["id"], token, "completed", result)
    return case["id"]


def pair(tmp_path):
    s = GovernanceStore(tmp_path / "test.sqlite3")
    add(s, "old", "500元")
    add(s, "new", "650元")
    return s


@pytest.mark.parametrize(
    "action", ["keep_both", "choose_left", "choose_right", "merge", "defer"]
)
def test_automatic_verdict_uses_debate_and_survives_restart(tmp_path, action):
    s = pair(tmp_path)
    cid = done(s, action)
    reopened = GovernanceStore(s.path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(
            pool.map(lambda _: reopened.apply_completed_debate(cid), range(2))
        ) == [False, True]
    case = s.get_case(cid)
    assert case["status"] == ("resolved" if action == "keep_both" else "open")
    assert len(case["history"]) == 1 and case["decision"]["actor"] == "AI 辩论自动裁决"
    assert case["decision"]["action"] == (
        "keep_both" if action == "keep_both" else "defer"
    )
    assert s.get_debate(cid)["result"]["recommendation"] == action
    assert s.reconcile_debates() == 0
    if action == "keep_both":
        assert s.topic_publications() == []
        assert not s.resolve_rewrite_chunks(["old", "new"])
        return
    (version,) = s.topic_publications()
    assert version["origin"] == "ai" and version["report"]["current"] == []
    assert version["report"]["sentences"][0]["evidence_ids"] == [
        case["left"]["id"],
        case["right"]["id"],
    ]
    chunks = s.resolve_rewrite_chunks(["old", "new"])
    assert chunks["old"] == chunks["new"] and len(chunks["new"]) == 1
    if action == "defer":
        assert version["report"]["gaps"] == ["正式适用范围"]
        assert "正式适用范围" in case["decision"]["rationale"]
        assert (
            "500元" in chunks["old"][0]["content"]
            and "650元" in chunks["old"][0]["content"]
        )
    s.remove_document("old")
    assert s.topic_publications() == []


def test_advice_without_rewrite_is_requeued_and_manual_hold_survives(tmp_path):
    s = pair(tmp_path)
    cid = done(s, "merge", rewrite=None)
    assert s.reconcile_debates() == 0 and s.get_debate(cid)["phase"] == "queued"
    done(s, "merge")
    s.resolve(cid, "defer", "等待权威文件", "审核人")
    assert s.apply_completed_debate(cid) is False and s.topic_publications() == []
    assert s.get_case(cid)["decision"]["actor"] == "审核人"


def test_failure_rolls_back_case_and_publication(tmp_path, monkeypatch):
    s = pair(tmp_path)
    cid = done(s, "merge")

    def offline(*args):
        raise RuntimeError("disk unavailable")

    monkeypatch.setattr(s, "_record_case_decision", offline)
    with pytest.raises(RuntimeError):
        s.apply_completed_debate(cid)
    assert s.get_case(cid)["status"] == "open" and s.topics() == []
    assert not s.resolve_rewrite_chunks(["old", "new"])


def test_malformed_completed_result_does_not_hold_up_other_cases(tmp_path):
    s = pair(tmp_path)
    add(s, "third", "800元")
    malformed = done(s, "merge")
    valid = done(s, "keep_both")
    with s._db(write=True) as db:
        db.execute("UPDATE case_debates SET result='{' WHERE case_id=?", (malformed,))
    assert s.reconcile_debates() == 1
    assert s.get_debate(malformed)["error"] == "InvalidCaseAdjudication"
    assert s.get_case(malformed)["status"] == "open"
    assert s.get_case(valid)["status"] == "resolved"
