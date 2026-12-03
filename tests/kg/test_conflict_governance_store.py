from concurrent.futures import ThreadPoolExecutor

import pytest

from lightrag.conflict_governance import store as ledger

pytestmark = pytest.mark.offline


def claim(value):
    return {
        "subject": "员工",
        "predicate": "住宿费上限",
        "value": value,
        "scope": "出差",
        "quote": f"员工出差住宿费上限为{value}。",
    }


def add(store, source, value):
    item = claim(value)
    store.enqueue(source, f"{source}.md", {source + "-c": item["quote"]})
    assert store.finish(store.take_job(), [item])


def two_sources(tmp_path):
    store = ledger.GovernanceStore(tmp_path / "w.sqlite3")
    add(store, "a", "500元")
    add(store, "b", "650元")
    (case,) = store.cases("open", 10, 0)
    return store, case


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("choose_left", ["500元"]),
        ("choose_right", ["650元"]),
        ("keep_both", ["500元", "650元"]),
        ("merge", ["按岗位分级执行"]),
        ("defer", []),
    ],
)
def test_resolution_projection_and_replay(tmp_path, action, expected):
    store, case = two_sources(tmp_path)
    args = (
        case["id"],
        action,
        "已核对文件",
        "审核员",
        expected[0] if action == "merge" else "",
    )
    result = store.resolve(*args)
    assert store.resolve(*args) == result
    assert len(result["history"]) == 1
    assert result["status"] == ("open" if action == "defer" else "resolved")
    items = store.effective_claims(30, 0)
    assert [item["value"] for item in items] == expected
    assert store.effective_for_chunks(["a-c", "b-c"], 30) == items
    if action == "merge":
        assert [source["file_path"] for source in items[0]["sources"]] == [
            "a.md",
            "b.md",
        ]
    if action != "defer":
        with pytest.raises(ValueError):
            store.resolve(case["id"], "defer", "different decision", "other reviewer")


def test_three_way_open_case_and_incompatible_merge_do_not_publish(tmp_path):
    store, first = two_sources(tmp_path)
    store.resolve(first["id"], "merge", "依据岗位", "负责人", "按岗位分级执行")
    add(store, "c", "800元")
    assert store.effective_claims(20, 0) == []
    pending = store.cases("open", 20, 0)
    assert len(pending) == 2
    for case in pending:
        store.resolve(case["id"], "choose_right", "已核实文件替代关系", "负责人")
    assert [r["value"] for r in store.effective_claims(20, 0)] == ["800元"]


def test_withdrawing_winner_requires_fresh_authority_to_restore_old_value(tmp_path):
    store, case = two_sources(tmp_path)
    store.resolve(case["id"], "choose_right", "修订版已生效", "财务")
    store.remove_document("b")
    assert store.effective_claims(10, 0) == []
    (review,) = store.withdrawal_reviews(10, 0)
    assert review["claim"]["value"] == "500元"
    store.confirm_survivor(review["id"], "财务", "已核对恢复旧标准的通知")
    assert [r["value"] for r in store.effective_claims(10, 0)] == ["500元"]


def test_open_case_only_holds_its_scope_and_speaker_comments_are_not_cases(tmp_path):
    store, _ = two_sources(tmp_path)
    other = {**claim("900元"), "scope": "海外"}
    for i, item in enumerate(
        [
            other,
            *[
                {
                    "subject": "黎文祥",
                    "predicate": "观点",
                    "value": f"第{i}次会议讨论的激励方案",
                    "quote": f"第{i}次会议讨论的激励方案。",
                }
                for i in range(17)
            ],
        ]
    ):
        store.enqueue(str(i), "会议.md", {str(i): item["quote"]})
        assert store.finish(store.take_job(), [item], discover_issues=True)
    assert len(store.cases("open", 200, 0)) == 1
    assert "900元" in {r["value"] for r in store.effective_claims(100, 0)}


def test_same_identifier_new_text_retires_only_at_commit_and_recovery_honors_withdrawal(
    tmp_path,
):
    store = ledger.GovernanceStore(tmp_path / "history.sqlite3")
    first, second = claim("500元"), claim("650元")
    for method, expected in [(store.enqueue, first), (store.stage, second)]:
        method("policy", "p.md", {"c": expected["quote"]}, expected_chunks=1)
        if expected is first:
            assert store.finish(store.take_job(), [first])
    assert [r["value"] for r in store.effective_claims(10, 0)] == ["500元"]
    store.enqueue("policy", "p.md", {"c": second["quote"]}, expected_chunks=1)
    assert store.finish(store.take_job(), [second])
    assert [r["value"] for r in store.effective_claims(10, 0)] == ["650元"]
    store.remove_document("policy")
    store.enqueue("policy", "p.md", {"c": first["quote"]}, recovery=True)
    store.record_recovery_gap("policy", "MissingSource")
    assert store.take_job() is None and store.recovery_gaps() == []


@pytest.mark.parametrize("new_id", ["old-chunk", "new-chunk"])
def test_recovery_of_revised_content_reconciles_ids_and_positions(tmp_path, new_id):
    from lightrag.conflict_governance.cpt_export import export_cpt

    store = ledger.GovernanceStore(tmp_path / "revision.sqlite3")
    store.enqueue("a", "a.md", {"old-chunk": "早先的原文"})
    assert store.finish(store.take_job(), [])
    fence = store.recovery_fence("a")
    fresh = {"content": "变更后的整段", "source_char_start": 1, "source_char_end": 7}
    store.enqueue(
        "a", "a.md", {new_id: fresh}, recovery=True, expected_chunks=1, fence=fence
    )
    with pytest.raises(ValueError, match="changed"):
        store.enqueue(
            "a",
            "a.md",
            {"old-chunk": "过时重放"},
            recovery=True,
            expected_chunks=1,
            fence=fence,
        )
    assert store.finish(store.take_job(), [])
    snap = export_cpt(store)
    assert snap["summary"]["pending_documents"] == 0
    assert [row["text"] for row in snap["paragraphs"]] == [fresh["content"]]


def test_retrieval_reports_pending_matched_evidence_instead_of_old_answer(tmp_path):
    store = ledger.GovernanceStore(tmp_path / "w.sqlite3")
    add(store, "a", "500元")
    store.stage("b", "b.md", {"b-c": claim("650元")["quote"]})
    with pytest.raises(ledger.EvidenceNotReady):
        store.effective_for_chunks(["a-c", "b-c"], 10)
    assert store.effective_for_chunks(["a-c"], 10)[0]["value"] == "500元"


def test_query_for_other_parent_of_merge_cannot_return_rewritten_source(tmp_path):
    store, case = two_sources(tmp_path)
    store.resolve(case["id"], "merge", "已检查适用范围", "财务", "按人员分级")
    assert [r["kind"] for r in store.effective_for_chunks(["b-c"], 10)] == ["merge"]
    topic = store.create_topic("关于原方案的讨论")
    claim_id = case["left"]["id"]
    topic = store.set_topic_members(topic["id"], [claim_id], topic["revision"])
    store.save_topic_draft(
        topic["id"],
        topic["revision"],
        {
            "sentences": [{"text": "会上讨论了住宿上限。", "evidence_ids": [claim_id]}],
            "current": [],
            "gaps": [],
            "critique": [],
        },
    )
    assert store.effective_for_chunks(["b-c"], 10) == []
    assert store.effective_claims(10, 0) == []


def test_concurrent_completions_deduplicate_cases_and_store_restart(tmp_path):
    path = tmp_path / "same.sqlite3"
    store = ledger.GovernanceStore(path)
    pairs = []
    for source, value in (("a", "500元"), ("b", "650元")):
        item = claim(value)
        store.enqueue(source, source, {source: item["quote"]})
        pairs.append((store.take_job(), [item]))
    with ThreadPoolExecutor(max_workers=2) as threads:
        assert all(threads.map(lambda pair: store.finish(*pair), pairs))
    reopened = ledger.GovernanceStore(path)
    for job, claims in pairs:
        assert not reopened.finish(job, claims)
        reopened.enqueue(
            job["doc_id"], job["file_path"], {job["chunk_id"]: job["text"]}
        )
    assert reopened.take_job() is None
    assert len(reopened.cases("open", 30, 0)) == 1


def test_withdrawal_fences_inflight_job_even_after_same_source_is_reimported(tmp_path):
    store = ledger.GovernanceStore(tmp_path / "w.sqlite3")
    item = claim("650元")
    store.enqueue("p", "policy.md", {"c": item["quote"]})
    old = store.take_job()
    store.remove_document("p")
    store.enqueue("p", "policy.md", {"c": item["quote"]})
    assert not store.finish(old, [item])
    assert store.finish(store.take_job(), [item])
    store.clear()
    assert store.status()["claims"] == 0


def test_lease_and_failed_jobs_have_bounded_retries(tmp_path, monkeypatch):
    store = ledger.GovernanceStore(tmp_path / "w.sqlite3")
    now = [100.0]
    monkeypatch.setattr(ledger.time, "time", lambda: now[0])
    item = claim("500元")
    store.stage("p", "p.md", {"c": item["quote"]})
    assert store.take_job() is None
    store.enqueue("p", "p.md", {"c": item["quote"]})
    old = store.take_job()
    assert store.renew(old)
    now[0] += store.lease_seconds + 1
    new = store.take_job()
    assert not store.renew(old) and not store.finish(old, [item])
    store.fail(new, "invalid response")
    now[0] += 60
    store.fail(store.take_job(), "invalid response")
    assert store.take_job() is None and store.status()["jobs"]["failed"] == 1
    assert store.retry_failed() == 1
    assert store.finish(store.take_job(), [item])
