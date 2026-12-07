"""Effective CPT corpus and provenance against a real SQLite workspace."""

import pytest

from lightrag.conflict_governance.cpt_export import cpt_status, export_cpt
from lightrag.conflict_governance.store import GovernanceStore

pytestmark = pytest.mark.offline


def finish(store, quotes=()):
    job = store.take_job()
    assert job
    claims = [
        {"subject": "公司", "predicate": key, "value": quote, "quote": quote}
        for key, quote in quotes
    ]
    assert store.finish(job, claims)
    return [row["id"] for row in store.claims_for_job(job["id"])]


def publish(store, title, ids, body):
    topic = store.create_topic(title)
    store.set_topic_members(topic["id"], ids)
    topic, token = store.take_topic_generation()
    assert store.finish_topic_generation(
        topic["id"],
        topic["revision"],
        token,
        {
            "sentences": [{"text": body, "evidence_ids": ids}],
            "current": [],
            "gaps": [],
            "critique": [],
        },
    )
    return topic["id"]


def positioned(text, start, ordinal):
    return {
        "content": text,
        "source_char_start": start,
        "source_char_end": start + len(text),
        "chunk_order_index": ordinal,
    }


def test_mixed_chunk_two_issues_neighbor_quote_and_exact_source_maps(tmp_path):
    store = GovernanceStore(tmp_path / "gov.db")
    vote, trial, intro, tail = (
        "公司表决通过自选。",
        "销售试行三个月。",
        "议案如下。",
        "后勤搬迁。",
    )
    one, two = intro + vote, vote + trial + tail
    store.enqueue(
        "A",
        "纪要.md",
        {
            "first": positioned(one, 0, 0),
            "next": positioned(two, len(intro), 1),
        },
        expected_chunks=2,
    )
    # The decisive claim is only extracted from the second chunk; the first
    # contains the same physical passage across its overlap.
    finish(store)
    vote_id, trial_id = finish(store, [("公司选择权", vote), ("销售试点", trial)])
    t1 = publish(store, "谁来定", [vote_id], "核对表决后，公司决定由员工自选。")
    t2 = publish(store, "销售", [trial_id], "销售团队单独试行。")
    result = export_cpt(store)
    ps = result["paragraphs"]
    assert [p["text"] for p in ps] == [
        intro,
        tail,
        "核对表决后，公司决定由员工自选。",
        "销售团队单独试行。",
    ]
    assert [(p["topic_id"], p["sources"][0]["claim_id"]) for p in ps[2:]] == [
        (t1, vote_id),
        (t2, trial_id),
    ]
    for p in ps:
        s = p["sources"][0]
        raw = {"first": one, "next": two}[s["chunk_id"]][s["start"] : s["end"]]
        assert (intro + vote + trial + tail)[s["doc_start"] : s["doc_end"]] == raw
    assert result["manifest"]["documents"][0]["overlaps"][0]["basis"] == "position"
    assert result == export_cpt(store)


def test_partial_files_withdrawal_and_independent_original(tmp_path):
    store = GovernanceStore(tmp_path / "g.db")
    text = "  单独一份，不应改写！  "
    store.enqueue("standalone", "a.md", {"only": text})
    finish(store)
    store.enqueue("partial", "b.md", {"one": "这只是该文件的第一块"}, expected_chunks=2)
    finish(store)
    store.declare_document("missing", 3)
    store.stage("staged", "c.md", {"staged": "尚未入库"})
    result = export_cpt(store)
    assert [p["text"] for p in result["paragraphs"]] == [text]
    assert cpt_status(store)["pending_documents"] == 3
    assert result["manifest"]["pending_extraction"] == ["missing", "partial", "staged"]
    store.enqueue("partial", "b.md", {"two": "现在全部保存"}, expected_chunks=2)
    finish(store)
    assert export_cpt(store)["summary"]["original"] == 3
    store.remove_document("standalone")
    after = export_cpt(store)
    assert text not in [p["text"] for p in after["paragraphs"]]


def test_new_member_waits_without_duplicate_or_loss_of_unrelated_sentences(tmp_path):
    store = GovernanceStore(tmp_path / "g.db")
    store.enqueue("old", "old.md", {"a": "Old decision."})
    (old,) = finish(store, [("one", "Old decision.")])
    tid = publish(store, "Decision", [old], "The first account.")
    store.enqueue("late", "late.md", {"late": "Independent. New decision."})
    (late,) = finish(store, [("unrelated-key", "New decision.")])
    store.offer_topic_claims(tid, [late])
    pending = export_cpt(store)
    assert [p["text"] for p in pending["paragraphs"]] == [
        "Independent. ",
        "The first account.",
    ]
    assert pending["summary"]["pending_topic_documents"] == 1
    topic, token = store.take_topic_generation()
    assert store.finish_topic_generation(
        tid,
        topic["revision"],
        token,
        {
            "sentences": [
                {"text": "Both accounts in one paragraph.", "evidence_ids": [old, late]}
            ],
            "current": [],
            "critique": [],
            "gaps": [],
        },
    )
    final = export_cpt(store)
    assert [p["text"] for p in final["paragraphs"]] == [
        "Independent. ",
        "Both accounts in one paragraph.",
    ]
    assert final["summary"]["pending_documents"] == 0
    store.remove_document("late")
    assert "Both accounts in one paragraph." not in [
        p["text"] for p in export_cpt(store)["paragraphs"]
    ]


def test_legacy_boundary_does_not_remove_identical_non_neighbour(tmp_path):
    store = GovernanceStore(tmp_path / "g.db")
    shared = "相邻块中交叠保留一次的这句原文。"
    chunks = {
        "A-chunk-000": "开头。" + shared,
        "A-chunk-001": shared + "结尾。",
        "A-chunk-003": shared,
    }
    store.enqueue("A", "a.md", chunks)
    for _ in chunks:
        finish(store)
    result = export_cpt(store)
    assert [p["text"] for p in result["paragraphs"]] == [
        "开头。" + shared,
        "结尾。",
        shared,
    ]
    overlaps = result["manifest"]["documents"][0]["overlaps"]
    assert len(overlaps) == 1 and overlaps[0]["basis"] == "legacy_boundary"


def test_document_layout_splices_local_rewrite_and_keeps_cross_file_history_once(
    tmp_path,
):
    store = GovernanceStore(tmp_path / "documents.db")
    intro, vote, tail, joint, end = (
        "开头**",
        "旧说法",
        "**。",
        "甲的意见。",
        "单独事项。",
    )
    first = intro + vote + tail
    last = joint + end
    store.enqueue(
        "A",
        "甲.md",
        {
            "z": positioned(first, 0, 0),
            "a": positioned(last, len(first), 1),
        },
    )
    a_ids = []
    for _ in range(2):
        job = store.take_job()
        quote = vote if job["chunk_id"] == "z" else joint
        store.finish(
            job,
            [{"subject": "会议", "predicate": quote, "value": quote, "quote": quote}],
        )
        a_ids.extend(store.claims_for_job(job["id"]))
    by_quote = {r["quote"]: r["id"] for r in a_ids}
    store.enqueue("B", "乙.md", {"b": "乙的意见。"})
    (bid,) = finish(store, [("记录", "乙的意见。")])
    publish(store, "同文议题", [by_quote[vote]], "新说法")
    publish(store, "跨文议题", [bid, by_quote[joint]], "甲乙均有讨论。")
    store.stage("pending", "等待.md", {"hidden": "尚未入库。"})

    base = export_cpt(store)
    result = export_cpt(store, layout="documents")
    assert all(base[k] == result[k] for k in base)
    assert result == export_cpt(store, layout="documents")
    assert [doc["text"] for doc in result["documents"]] == [
        "开头**新说法**。\n\n单独事项。",
        "甲乙均有讨论。",
    ]
    source, topic = result["document_manifest"]
    assert source["order_basis"] == "document_offsets"
    assert source["title"] == "甲.md"
    assert topic["kind"] == "topic" and topic["title"] == "跨文议题"
    assert [x["doc_id"] for x in topic["source_documents"]] == ["A", "B"]
    para_text = {p["id"]: p["text"] for p in result["paragraphs"]}
    emitted = []
    for doc, manifest in zip(result["documents"], result["document_manifest"]):
        emitted.extend(doc["paragraph_ids"])
        for r in manifest["paragraph_ranges"]:
            assert doc["text"][r["start"] : r["end"]] == para_text[r["paragraph_id"]]
    assert sorted(emitted) == sorted(para_text)


def test_all_sources_repeats_rewrite_at_each_cited_chunk(tmp_path):
    store = GovernanceStore(tmp_path / "all-sources.db")
    store.enqueue(
        "A",
        "a.md",
        {
            "z": positioned("A[one two]", 0, 0),
            "a": positioned("B[three]", 10, 1),
        },
    )
    ids = []
    for _ in range(2):
        job = store.take_job()
        # The first chunk has two citations for one rewrite.
        quotes = ["two", "one"] if job["chunk_id"] == "z" else ["three"]
        assert store.finish(
            job,
            [
                {"subject": "meeting", "predicate": q, "value": q, "quote": q}
                for q in quotes
            ],
        )
        ids.extend(row["id"] for row in store.claims_for_job(job["id"]))
    store.enqueue("B", "b.md", {"legacy": "C[four]"})
    ids.extend(finish(store, [("decision", "four")]))
    publish(store, "Decision", ids, "Final")

    result = export_cpt(store, layout="documents_all_sources")
    assert result == export_cpt(store, layout="documents_all_sources")
    assert [d["id"] for d in result["documents"]] == ["source:A", "source:B"]
    first, second = result["documents"]
    # The raw closing bracket after the second quote stays separated by the
    # withheld gap, according to the existing document layout rules.
    assert first["text"] == "A[Final\n\n]B[Final]"
    assert second["text"] == "C[Final]"
    anchors = []
    for doc, manifest in zip(result["documents"], result["document_manifest"]):
        for span in manifest["paragraph_ranges"]:
            if "anchor_source" in span:
                source = span["anchor_source"]
                anchors.append((source["doc_id"], source["chunk_id"], source["start"]))
                assert doc["text"][span["start"] : span["end"]] == "Final"
    assert anchors == [("A", "z", 2), ("A", "a", 2), ("B", "legacy", 2)]
    assert result["summary"]["rewrite"] == 1


def test_document_layout_joins_contiguous_chunks_and_marks_old_order(tmp_path):
    store = GovernanceStore(tmp_path / "ordering.db")
    store.enqueue(
        "A",
        "甲.md",
        {"second": positioned("相连。", 2, 1), "first": positioned("两块", 0, 0)},
    )
    store.enqueue("B", "乙.md", {"older": "第一块。", "newer": "第二块。"})
    for _ in range(4):
        finish(store)
    result = export_cpt(store, layout="documents")
    assert [d["text"] for d in result["documents"]] == [
        "两块相连。",
        "第一块。\n\n第二块。",
    ]
    assert result["document_manifest"][1]["order_basis"] == "chunk_order_then_ledger"


def test_additive_rewrite_committed_during_export_stays_out_of_snapshot(
    tmp_path, monkeypatch
):
    import lightrag.conflict_governance.cpt_export as module

    store = GovernanceStore(tmp_path / "g.db")
    store.enqueue("a", "a.md", {"a": "Original."})
    (a,) = finish(store, [("proposal", "Original.")])
    inventory = module._inventory

    def concurrent_update(db):
        info = inventory(db)  # the reader has pinned its snapshot
        publish(store, "Issue", [a], "Revised.")
        return info

    with monkeypatch.context() as hook:
        hook.setattr(module, "_inventory", concurrent_update)
        before = export_cpt(store)
    after = export_cpt(store)
    assert [p["text"] for p in before["paragraphs"]] == ["Original."]
    assert [p["text"] for p in after["paragraphs"]] == ["Revised."]
    assert before["snapshot_id"] != after["snapshot_id"]


def test_missing_and_failed_discovery_are_distinct_from_completed_extraction(tmp_path):
    from lightrag.conflict_governance.issue_index import IssueIndex

    store = GovernanceStore(tmp_path / "g.db")
    index = IssueIndex(store)
    store.enqueue("one", "one.md", {"a": "保留这条原文。"})
    finish(store)
    assert cpt_status(store)["processed_documents"] == 1
    assert cpt_status(store)["pending_extraction_documents"] == 0
    assert cpt_status(store)["pending_discovery_documents"] == 1
    assert export_cpt(store)["paragraphs"] == []
    index.queue_unobserved_jobs()
    job = index.take_discovery_job()
    index.settle_discovery_job(job, "done")
    after = export_cpt(store)
    assert after["summary"]["pending_documents"] == 0
    assert [p["text"] for p in after["paragraphs"]] == ["保留这条原文。"]


def test_first_promotion_preserves_previously_eligible_original_until_commit(tmp_path):
    from lightrag.conflict_governance.issue_index import IssueIndex

    store = GovernanceStore(tmp_path / "g.db")
    index = IssueIndex(store)
    store.enqueue("early", "early.md", {"a": "Earlier original."})
    (a,) = finish(store, [("proposal", "Earlier original.")])
    index.queue_unobserved_jobs()
    index.settle_discovery_job(index.take_discovery_job(), "done")
    before = export_cpt(store)
    assert [p["text"] for p in before["paragraphs"]] == ["Earlier original."]
    store.enqueue("late", "late.md", {"b": "Later change."})
    (b,) = finish(store, [("proposal", "Later change.")])
    index.queue_unobserved_jobs()
    topic = store.create_topic("What changed?")
    store.offer_topic_claims(topic["id"], [a, b])
    index.settle_discovery_job(index.take_discovery_job(), "done")
    before_first_rewrite = export_cpt(store)
    assert before_first_rewrite["paragraphs"] == before["paragraphs"]
    assert before_first_rewrite["manifest"]["withheld_documents"] == ["late"]
    assert before_first_rewrite["summary"]["withheld_documents"] == 1
    assert before_first_rewrite["summary"]["pending_topic_documents"] == 2
    leased, token = store.take_topic_generation()
    store.finish_topic_generation(
        leased["id"],
        leased["revision"],
        token,
        {
            "sentences": [{"text": "Both positions.", "evidence_ids": [a, b]}],
            "current": [],
            "critique": [],
            "gaps": [],
        },
    )
    assert [p["text"] for p in export_cpt(store)["paragraphs"]] == ["Both positions."]
    # The standalone receipt cannot resurrect the early source after the
    # already published replacement lost its other source on withdrawal.
    store.remove_document("late")
    assert export_cpt(store)["paragraphs"] == []


def test_manual_early_selection_keeps_raw_then_switches_only_cited_spans(tmp_path):
    from lightrag.conflict_governance.issue_index import IssueIndex

    store = GovernanceStore(tmp_path / "early.db")
    index = IssueIndex(store)
    first, second, unrelated = (
        "讨论由公司安排期限。",
        "也有人主张员工自选。",
        "仓库搬迁。",
    )
    store.enqueue(
        "same",
        "same.md",
        {"mixed": first + unrelated, "proposal": second},
        expected_chunks=2,
    )
    (one,) = finish(store, [("安排期限", first)])
    (two,) = finish(store, [("自选", second)])
    index.queue_unobserved_jobs()
    topic = store.create_topic("激励期限由谁决定？")
    store.set_topic_members(topic["id"], [one, two])
    while job := index.take_discovery_job():
        index.settle_discovery_job(job, "done")
    interim = export_cpt(store)
    assert [p["text"] for p in interim["paragraphs"]] == [first + unrelated, second]
    assert (
        interim["summary"]["withheld_documents"]
        == cpt_status(store)["withheld_documents"]
        == 0
    )
    assert interim["summary"]["pending_documents"] == 1
    leased, token = store.take_topic_generation()
    assert store.finish_topic_generation(
        leased["id"],
        leased["revision"],
        token,
        {
            "sentences": [{"text": "两种提议均见于纪要。", "evidence_ids": [one, two]}],
            "current": [],
            "critique": [],
            "gaps": [],
        },
    )
    assert [p["text"] for p in export_cpt(store)["paragraphs"]] == [
        unrelated,
        "两种提议均见于纪要。",
    ]
    store.remove_document("same")
    assert export_cpt(store)["paragraphs"] == []


def test_settled_raw_without_claims_survives_paused_revisit_and_unseen_source_stays_held(
    tmp_path,
):
    from lightrag.conflict_governance.issue_index import IssueIndex

    store = GovernanceStore(tmp_path / "paused.db")
    index = IssueIndex(store)
    store.enqueue("minutes", "notes.md", {"a": "已放行但没有任何观点的会场记录。"})
    finish(store)
    index.queue_unobserved_jobs()
    index.settle_discovery_job(index.take_discovery_job(), "done")
    before = export_cpt(store)
    with store._db(write=True) as db:
        db.execute("UPDATE issue_jobs SET state='queued' WHERE doc_id='minutes'")
    store.enqueue("unseen", "new.md", {"b": "待核对的内容。"})
    finish(store)
    index.queue_unobserved_jobs()
    for state in ("queued", "failed"):
        with store._db(write=True) as db:
            db.execute("UPDATE issue_jobs SET state=?", (state,))
        after = export_cpt(store)
        assert before["paragraphs"] == after["paragraphs"]
        assert after["manifest"]["pending_discovery"] == ["minutes", "unseen"]
        assert after["manifest"]["withheld_documents"] == ["unseen"]
        assert (
            cpt_status(store)["withheld_documents"]
            == after["summary"]["withheld_documents"]
            == 1
        )
        assert cpt_status(store)["pending_documents"] == 2
    store.remove_document("minutes")
    assert not export_cpt(store)["paragraphs"]
