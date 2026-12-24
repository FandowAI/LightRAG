"""Version and source isolation for the history that downstream QA can consume."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.conflict_governance.store import GovernanceStore

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
async def test_supplement_repairs_invalid_references_once_and_rechecks_every_id():
    from lightrag.conflict_governance.topic_service import _select_related

    rows = [
        dict(
            id=453612, subject="方案", predicate="决定", quote="方案通过", file_path="a"
        )
    ]
    complete = AsyncMock(side_effect=['{"ids":[1]}', '{"ids":[453612]}'])
    assert await _select_related("方案", [], rows, complete) == [453612]
    assert complete.await_args_list[0].args != complete.await_args_list[1].args
    invalid = AsyncMock(return_value='{"ids":[453612,1]}')
    with pytest.raises(ValueError, match="Invalid issue discovery references"):
        await _select_related("方案", [], rows, invalid)
    assert invalid.await_count == 2


@pytest.mark.asyncio
async def test_writer_loads_verified_meeting_metadata_once_per_source():
    from lightrag.conflict_governance.topic_service import TopicHistoryService

    getter = AsyncMock(
        return_value={
            "content": "{{LRdoc}}# 第193次管理研讨会\n\n## 会议基本信息\n2020年召开。\n\n## 正文\n内容。"
        }
    )
    service = TopicHistoryService(
        SimpleNamespace(full_docs=SimpleNamespace(get_by_id=getter)), None
    )
    members = [
        {"id": 1, "doc_id": "doc-a", "quote": "内容。"},
        {"id": 2, "doc_id": "doc-a", "quote": "不存在的引文"},
    ]
    enriched = await service._add_document_context(members)
    assert "2020年召开" in enriched[0]["source_document_context"]
    assert "source_document_context" not in enriched[1]
    assert "source_document_context" not in members[0]
    getter.assert_awaited_once_with("doc-a")


def source(store, name, value, subject="住宿费", field="金额"):
    text = f"{subject}的{field}是{value}"
    store.enqueue(name, name + ".md", {name: text})
    job = store.take_job()
    assert store.finish(
        job, [dict(subject=subject, predicate=field, value=value, quote=text)]
    )
    return store.claims_for_job(job["id"])[0]


def seeded(tmp_path):
    store = GovernanceStore(tmp_path / "topic.sqlite3")
    left = source(store, "one", "500元")
    right = source(store, "two", "650元")
    (case,) = store.cases("open", 10, 0)
    topic = store.create_topic("住宿费用的讨论", case["id"])
    return store, topic, left, right


def report(*sources):
    line = {
        "text": "两份材料分别记载了不同的金额",
        "evidence_ids": [s["id"] for s in sources],
    }
    return {"sentences": [line], "current": [line], "gaps": [], "critique": []}


def test_matched_ballot_settles_pair_and_withdrawing_it_reopens_both_accounts(tmp_path):
    store = GovernanceStore(tmp_path / "topic.sqlite3")
    target = "第66次管理研讨会住宿费用上限"
    left = source(store, "one", "500元", target, "金额")
    right = source(store, "two", "650元", target, "金额")
    topic = store.create_topic("住宿费用上限", store.cases("open")[0]["id"])
    vote = source(
        store, "ballot", "全票通过650元", "第六十六次管理研讨会住宿费用上限", "表决"
    )
    tid = topic["id"]
    store.set_topic_members(tid, [left["id"], right["id"], vote["id"]])
    queued, token = store.take_topic_generation()
    final = report(left, right, vote)
    final["sentences"].append(
        {"text": "经表决，全票通过650元。", "evidence_ids": [vote["id"]]}
    )
    final["verifications"] = [
        {
            "accounts": [
                {"id": left["id"], "anchor": left["quote"], "agenda": "住宿费用上限"},
                {"id": right["id"], "anchor": right["quote"], "agenda": "住宿费用上限"},
            ],
            "kind": "ballot",
            "authority_id": vote["id"],
            "anchor": vote["quote"],
            "agenda": "住宿费用上限",
            "quote": "全票通过650元",
        }
    ]
    assert store.finish_topic_generation(tid, queued["revision"], token, final)
    assert store.topic(tid)["verification_status"] == "verified"
    (case,) = store.cases("resolved")
    assert "全票通过650元" in case["decision"]["rationale"]
    store.remove_document("ballot")
    assert not store.topic_publications()
    (pending,) = store.cases("open")
    assert pending["decision"]["action"] == "defer" and len(pending["history"]) == 2


def test_human_finding_updates_the_same_paragraph_and_survives_regeneration(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    queued, token = store.take_topic_generation()
    final = report(left, right)
    final["unverified_pairs"] = [[left["id"], right["id"]]]
    assert store.finish_topic_generation(tid, queued["revision"], token, final)
    (case,) = store.cases("open")
    store.resolve(case["id"], "choose_right", "核对原始表决", "业务负责人")
    queued, token = store.take_topic_generation()
    assert store.finish_topic_generation(tid, queued["revision"], token, final)
    (published,) = store.topic_publications()
    sentences = published["report"]["sentences"]
    assert sentences[0] == final["sentences"][0]
    assert "650元" in sentences[-1]["text"]
    assert not published["report"]["unverified_pairs"]


def test_rejected_authority_quote_does_not_close_unverified_case(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    final = report(left, right)
    final["verifications"] = [
        {
            "accounts": [
                {"id": left["id"], "anchor": left["quote"]},
                {"id": right["id"], "anchor": right["quote"]},
            ],
            "kind": "signed_resolution",
            "authority_id": left["id"],
            "anchor": "凭空编造的正式决议",
            "quote": left["quote"],
        }
    ]
    _, token = store.take_topic_generation()
    with pytest.raises(ValueError, match="quote"):
        store.finish_topic_generation(topic["id"], topic["revision"], token, final)
    assert store.cases("open") and not store.topic_publications()


def test_upgrade_reopens_legacy_citation_only_merge_once_and_keeps_audit(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    queued, token = store.take_topic_generation()
    store.finish_topic_generation(
        topic["id"], queued["revision"], token, report(left, right)
    )
    (case,) = store.cases("open")
    with store._db(write=True) as db:
        store._record_case_decision(
            db,
            case["id"],
            "merge",
            "已在沿革正文引用本案双方证据 #1、#2。",
            "AI 自动改写",
            "沿革",
        )
        db.execute("DELETE FROM history_migrations WHERE name='verification_v1'")
    reopened = GovernanceStore(store.path)
    (case,) = reopened.cases("open")
    assert [d["action"] for d in case["history"]] == ["merge", "defer"]
    assert reopened.topic(topic["id"])["generation_status"] == "queued"
    assert reopened.topic(topic["id"])["published_valid"]
    assert (
        GovernanceStore(store.path).get_case(case["id"])["history"] == case["history"]
    )


def test_generated_history_is_searchable_without_settling_cited_case(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    detail, token = store.take_topic_generation()
    assert detail["id"] == topic["id"]
    assert store.take_topic_generation() is None
    result = report(left, right)
    assert store.finish_topic_generation(topic["id"], topic["revision"], token, result)
    assert not store.finish_topic_generation(
        topic["id"], topic["revision"], token, result
    )
    (automatic,) = store.topic_publications()
    assert automatic["origin"] == "ai" and automatic["actor"] == "AI 自动改写"
    assert automatic["revision"] == topic["revision"] + 1
    assert (
        automatic["report"]["current"] == [] and automatic["current_revision"] is None
    )
    (hit,) = store.resolve_rewrite_chunks(["one"])["one"]
    assert hit["content"] == result["sentences"][0]["text"]
    draft = store.topic(topic["id"])
    approved = store.publish_topic(
        topic["id"], draft["revision"], result, "审核人", False
    )
    (visible,) = store.topic_publications()
    assert visible["report"]["current"] == []
    assert visible["report"]["sentences"] == result["sentences"]
    assert {m["id"] for m in visible["members"]} == {left["id"], right["id"]}
    assert approved["history"][0]["actor"] == "审核人" and approved["published_valid"]
    assert [r["origin"] for r in approved["history"]] == ["human", "ai"]
    (pending,) = store.cases("open")
    assert not pending["history"]
    assert approved["verification_status"] == "needs_review"
    with pytest.raises(ValueError):
        store.publish_topic(topic["id"], draft["revision"], result, "旧页面", True)


def test_automatic_history_keeps_only_the_previous_human_policy_for_unchanged_sources(
    tmp_path,
):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    _, token = store.take_topic_generation()
    first = report(left, right)
    assert store.finish_topic_generation(tid, topic["revision"], token, first)
    version = store.publish_topic(tid, topic["revision"] + 1, first, "负责人", True)
    regenerated = report(right)
    regenerated["current"] = [
        {"text": "AI proposes a different policy", "evidence_ids": [right["id"]]}
    ]
    for _ in range(2):
        store.request_topic_generation(tid)
        detail, token = store.take_topic_generation()
        assert store.finish_topic_generation(
            tid, detail["revision"], token, regenerated
        )
        (public,) = store.topic_publications()
        assert public["origin"] == "ai"
        assert public["current_revision"] == version["revision"]
        assert public["current_actor"] == "负责人"
        assert public["report"]["current"] == first["current"]
        latest = store.topic(tid)["history"][0]
        assert not latest["approve_current"]
        assert latest["report"]["current"] == regenerated["current"]

    store.set_topic_members(tid, [right["id"]])
    assert not store.topic_publications()
    detail, token = store.take_topic_generation()
    assert store.finish_topic_generation(tid, detail["revision"], token, regenerated)
    (public,) = store.topic_publications()
    assert public["current_revision"] is None and public["report"]["current"] == []
    store.clear()
    assert store.topic_publications() == []


def test_activate_existing_saved_draft_exactly_once(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    draft = store.save_topic_draft(tid, topic["revision"], report(left, right))
    active = store.activate_existing_rewrite(tid, draft["revision"])
    assert active["published"] == draft["draft"]
    assert active["revision"] == draft["revision"] + 1
    assert active["history"][0]["origin"] == "existing"
    with pytest.raises(ValueError):
        store.activate_existing_rewrite(tid, draft["revision"])
    with pytest.raises(ValueError):
        store.activate_existing_rewrite(tid, active["revision"])
    (public,) = GovernanceStore(store.path).topic_publications()
    assert public["actor"] == "系统启用已有改写" and public["report"]["current"] == []


def test_failed_ai_publication_rolls_back_draft_and_source_mask(tmp_path):
    import sqlite3

    store, topic, left, right = seeded(tmp_path)
    _, token = store.take_topic_generation()
    with store._db(write=True) as db:
        db.execute("""CREATE TRIGGER fail_publish BEFORE INSERT ON history_publications
            BEGIN SELECT RAISE(ABORT,'test failed publication'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="failed publication"):
        store.finish_topic_generation(
            topic["id"], topic["revision"], token, report(left, right)
        )
    assert store.topic(topic["id"])["draft"] is None
    assert store.resolve_rewrite_chunks(["one"]) == {}
    assert not store.topic_publications()


def test_both_historical_body_citations_alone_cannot_resolve_a_case(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    third = source(store, "three", "700元")
    tid = topic["id"]
    store.set_topic_members(tid, [left["id"], right["id"], third["id"]])
    topic, token = store.take_topic_generation()
    result = report(left)
    result["current"] = report(third)["current"]
    result["sentences"].append(
        {"text": "另一种记载不同。", "evidence_ids": [right["id"]]}
    )
    assert store.finish_topic_generation(tid, topic["revision"], token, result)
    assert not store.cases("resolved", 10, 0)
    assert len(store.cases("open", 10, 0)) == 3
    assert store.reconcile_topic_decisions() == 0


def test_failed_case_decision_rolls_back_ai_publication(tmp_path):
    import sqlite3

    store, topic, left, right = seeded(tmp_path)
    _, token = store.take_topic_generation()
    with store._db(write=True) as db:
        db.execute("""CREATE TRIGGER fail_decision BEFORE INSERT ON decisions
            BEGIN SELECT RAISE(ABORT,'decision failed'); END""")
    result = report(left, right)
    result["unverified_pairs"] = [[left["id"], right["id"]]]
    with pytest.raises(sqlite3.IntegrityError, match="decision failed"):
        store.finish_topic_generation(topic["id"], topic["revision"], token, result)
    assert not store.topic_publications()
    assert store.topic(topic["id"])["draft"] is None
    (case,) = store.cases("open")
    assert case["history"] == []


@pytest.mark.parametrize("action", ["keep_both", "defer"])
def test_ai_history_preserves_a_previous_human_decision(tmp_path, action):
    store, topic, left, right = seeded(tmp_path)
    (case,) = store.cases("open", 10, 0)
    saved = store.resolve(case["id"], action, "人工核对", "负责人")
    topic, token = store.take_topic_generation()
    assert store.finish_topic_generation(
        topic["id"], topic["revision"], token, report(left, right)
    )
    assert store.reconcile_topic_decisions() == 0
    assert store.get_case(case["id"])["history"] == saved["history"]


def test_startup_reconciles_only_valid_saved_ai_rewrites_once(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    draft = store.save_topic_draft(topic["id"], topic["revision"], report(left, right))
    # Simulate the earlier release: an active automatic publication exists while
    # the case still has no decision.
    from lightrag.conflict_governance.topic_store import _publish_saved_report

    with store._db(write=True) as db:
        _publish_saved_report(db, topic["id"], "AI 自动改写", False, "ai")
    assert draft["revision"] == store.topic_publications()[0]["revision"]
    assert store.reconcile_topic_decisions() == 0
    (pending,) = store.cases("open")
    assert not pending["history"]


def test_new_evidence_without_a_case_requeues_and_withdrawal_fences_outputs(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    result = report(left, right)
    draft = store.save_topic_draft(tid, topic["revision"], result)
    store.publish_topic(tid, draft["revision"], result, "负责人", True)
    case_count = store.status()["cases"]
    source(store, "republished", "650元", subject="试点通知", field="住宿费用的讨论")
    assert store.status()["cases"] == case_count
    assert len(store.topic_publications()) == 1
    detail, token = store.take_topic_generation()
    assert detail["dirty"] and detail["published_valid"] and len(detail["members"]) == 3
    assert detail["history"][0]["report"] == result
    store.remove_document("one")
    assert not store.topic_publications()
    assert not store.finish_topic_generation(tid, detail["revision"], token, result)
    updated = store.topic(tid)
    assert all(m["id"] != left["id"] for m in updated["members"])
    with pytest.raises(ValueError):
        store.save_topic_draft(tid, updated["revision"], result)
    store.clear()
    assert store.topics() == [] and store.topic_publications() == []


def test_vector_and_text_candidates_explicit_exclusion_and_restart(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    extra = source(store, "notice", "销售部门", "正式通知", "范围")
    assert extra["id"] in [r["id"] for r in store.topic_candidates(tid, ["notice"])]
    assert extra["id"] in [
        r["id"] for r in store.topic_candidates(tid, query="正式通知")
    ]
    assert store.topic_ids_for_chunks(["one", "two"]) == [tid]
    added = store.offer_topic_claims(tid, [extra["id"]])
    manual = store.set_topic_members(tid, [left["id"], right["id"]], added["revision"])
    assert (
        manual["revision"] == store.offer_topic_claims(tid, [extra["id"]])["revision"]
    )
    reopened = GovernanceStore(store.path)
    assert len(reopened.topic(tid)["members"]) == 2
    with pytest.raises(ValueError):
        reopened.set_topic_members(tid, [], added["revision"])
    with pytest.raises(KeyError):
        reopened.topic(9999)


def test_worker_lease_and_stale_manually_saved_draft(tmp_path, monkeypatch):
    store, topic, left, right = seeded(tmp_path)
    monkeypatch.setattr(
        "lightrag.conflict_governance.topic_store.time.time", lambda: 100.0
    )
    first, token = store.take_topic_generation()
    monkeypatch.setattr(
        "lightrag.conflict_governance.topic_store.time.time", lambda: 250.0
    )
    second, replacement = store.take_topic_generation()
    assert second["revision"] == first["revision"]
    assert not store.renew_topic_generation(topic["id"], token)
    assert not store.fail_topic_generation(
        topic["id"], first["revision"], token, "old error"
    )
    assert store.fail_topic_generation(
        topic["id"], second["revision"], replacement, "model unavailable"
    )
    assert store.request_topic_generation(topic["id"])["generation_status"] == "queued"
    _, running = store.take_topic_generation()
    store.save_topic_draft(topic["id"], second["revision"], report(left))
    assert not store.finish_topic_generation(
        topic["id"], second["revision"], running, report(right)
    )


def test_new_relevant_input_past_search_page_size_requeues_and_keeps_active_edition(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("lightrag.conflict_governance.topic_store._LIMIT", 2)
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    draft = store.save_topic_draft(tid, topic["revision"], report(left, right))
    store.publish_topic(tid, draft["revision"], report(left, right), "审核人", True)
    assert store.topic_publications(topic_id=tid + 1) == []
    assert len(store.topic_publications(topic_id=tid)) == 1
    third = source(store, "new", "900元")
    blocked = store.topic(tid)
    assert (
        blocked["generation_status"] == "queued"
        and len(store.topic_publications()) == 1
    )
    assert third["id"] in {row["id"] for row in blocked["members"]}
    reset = store.set_topic_members(
        tid, [right["id"], third["id"]], blocked["revision"]
    )
    assert reset["generation_status"] == "queued"


def test_retrieval_masks_only_rewritten_sources_and_serves_approved_paragraph(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    unrelated = source(store, "travel", "机票", "其他制度", "对象")
    keys = [f"miss-{i}" for i in range(1000)] + [
        "one",
        "two",
        unrelated["chunk_id"],
        "one",
    ]
    tid = topic["id"]
    assert store.resolve_rewrite_chunks(keys) == {}

    first = report(left, right)
    first["current"] = [
        {"text": "Do not infer a current policy", "evidence_ids": [left["id"]]}
    ]
    draft = store.save_topic_draft(tid, topic["revision"], first)
    assert store.resolve_rewrite_chunks(keys) == {"one": [], "two": []}
    assert store.resolve_rewrite_chunks([], question=topic["title"]) == {}
    approved = store.publish_topic(tid, draft["revision"], first, "reviewer", False)
    paragraph = {
        "id": f"topic-{tid}-v{approved['revision']}",
        "content": first["sentences"][0]["text"],
        "file_path": f"讨论整理/{topic['title']}",
        "topic_id": tid,
        "revision": approved["revision"],
    }
    selected = {"one": [paragraph], "two": [paragraph]}
    assert store.resolve_rewrite_chunks(keys) == selected
    assert store.resolve_rewrite_chunks([], question=topic["title"]) == {
        None: [paragraph]
    }

    edit = report(left, right)
    edit["sentences"][0]["text"] = "A revised paragraph"
    pending = store.save_topic_draft(tid, approved["revision"], edit)
    assert store.resolve_rewrite_chunks(keys) == selected
    published = store.publish_topic(tid, pending["revision"], edit, "reviewer", False)
    new = store.resolve_rewrite_chunks(["one"])["one"]
    assert [(r["revision"], r["content"]) for r in new] == [
        (published["revision"], "A revised paragraph")
    ]


def test_mask_survives_invalidation_exclusion_withdrawal_and_restart(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    draft = store.save_topic_draft(tid, topic["revision"], report(left, right))
    store.publish_topic(tid, draft["revision"], draft["draft"], "reviewer", False)
    supplement = source(store, "three", "700元")
    keys = ["one", "two", "three"]
    unchanged = store.resolve_rewrite_chunks(keys)
    assert unchanged["one"] == unchanged["two"] and len(unchanged["one"]) == 1
    assert unchanged["three"] == []
    store.remove_document("one")
    revised = store.set_topic_members(tid, [supplement["id"]])
    draft = store.save_topic_draft(tid, revised["revision"], report(supplement))
    store.publish_topic(tid, draft["revision"], draft["draft"], "reviewer", False)
    reopened = GovernanceStore(store.path)
    result = reopened.resolve_rewrite_chunks(keys)
    assert result["one"] == result["two"] == [] and len(result["three"]) == 1
    reopened.clear()
    assert reopened.resolve_rewrite_chunks(keys) == {}


def test_vector_snapshot_loads_more_than_three_rewrites_for_one_source(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    draft = store.save_topic_draft(tid, topic["revision"], report(left, right))
    store.publish_topic(tid, draft["revision"], draft["draft"], "reviewer", False)
    with store._db(write=True) as db:
        for i in range(3):
            db.execute(
                "INSERT INTO history_topics(title) VALUES(?)", (f"additional-{i}",)
            )
            other = db.execute("SELECT MAX(id) FROM history_topics").fetchone()[0]
            for table in (
                "history_publications",
                "history_publication_members",
                "history_rewrite_chunks",
                "history_rewrite_links",
            ):
                columns = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
                projection = ", ".join("?" if c == "topic_id" else c for c in columns)
                db.execute(
                    f"INSERT INTO {table} SELECT {projection} FROM {table} WHERE topic_id=?",
                    (other, tid),
                )
    links, hits, blocked = store.vector_evidence(["one"], [])
    assert not blocked and len(links["one"]) == 4
    assert set(hits) == set(links["one"])


def test_vector_snapshot_expands_both_ways_and_rejects_stale_hits(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    draft = store.save_topic_draft(tid, topic["revision"], report(left, right))
    rev = store.publish_topic(
        tid, draft["revision"], draft["draft"], "reviewer", False
    )["revision"]
    links, hits, blocked = store.vector_evidence(["one"], [(tid, rev)])
    assert links["one"] == [(tid, rev)]
    assert set(hits[tid, rev]["source_chunk_ids"]) == {"one", "two"}
    assert not blocked
    assert store.vector_evidence([], [(tid, rev + 1)])[1] == {}
    store.remove_document("one")
    _, hits, blocked = store.vector_evidence(["one", "two"], [(tid, rev)])
    assert not hits and set(blocked) == {"one", "two"}


def test_chunk_with_excluded_claim_is_not_reintroduced_by_other_selected_claim(
    tmp_path,
):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    draft = store.save_topic_draft(tid, topic["revision"], report(left, right))
    rev = store.publish_topic(
        tid, draft["revision"], draft["draft"], "reviewer", False
    )["revision"]
    excluded = source(store, "other", "800元")
    with store._db(write=True) as db:
        db.execute(
            "INSERT INTO history_rewrite_links VALUES(?,?,?)",
            ("one", tid, excluded["id"]),
        )
    _, hits, blocked = store.vector_evidence(["one"], [(tid, rev)])
    assert "one" in blocked
    assert hits[tid, rev]["source_chunk_ids"] == ["two"]


def test_one_chunk_can_resolve_to_multiple_published_topics_in_order(tmp_path):
    store, original, left, right = seeded(tmp_path)
    second = store.create_topic("住宿费用的第二个议题")
    second = store.set_topic_members(second["id"], [left["id"]])
    for topic in (second, original):
        first = report(left)
        first["sentences"][0]["text"] = topic["title"]
        draft = store.save_topic_draft(topic["id"], topic["revision"], first)
        store.publish_topic(topic["id"], draft["revision"], first, "reviewer", False)
    result = store.resolve_rewrite_chunks(["one", "one", "two"])
    assert [r["topic_id"] for r in result["one"]] == [original["id"], second["id"]]
    assert [r["topic_id"] for r in result["two"]] == [original["id"]]


def test_reopen_backfills_existing_drafts_and_historical_citations(tmp_path):
    store, topic, left, right = seeded(tmp_path)
    tid = topic["id"]
    draft = store.save_topic_draft(tid, topic["revision"], report(left, right))
    store.publish_topic(tid, draft["revision"], draft["draft"], "reviewer", False)
    store.set_topic_members(tid, [right["id"]])
    other = store.create_topic("Still only a draft")
    extra = source(store, "three", "apple", "unrelated", "fruit")
    other = store.set_topic_members(other["id"], [extra["id"]])
    store.save_topic_draft(other["id"], other["revision"], report(extra))
    store.stage("three", "three.md", {"legacy-neighbor": "Context: " + extra["quote"]})
    with store._db(write=True) as db:
        # Simulate the pre-migration schema. The retained reports still have
        # claim citations even though past selections were overwritten.
        db.execute("DROP TRIGGER history_mask_new_neighbor")
        db.execute("DROP VIEW history_matching_neighbors")
        db.execute("DROP VIEW history_overlap_seeds")
        db.execute("DROP TABLE history_rewrite_links")
        db.execute("DROP TABLE history_rewrite_chunks")
        db.execute("DROP TABLE history_migrations")
    reopened = GovernanceStore(store.path)
    assert reopened.resolve_rewrite_chunks(
        ["one", "two", "three", "legacy-neighbor", "other"]
    ) == {
        "one": [],
        "two": [],
        "three": [],
        "legacy-neighbor": [],
    }


def test_overlapping_source_quotes_follow_rewrite_even_before_extraction(tmp_path):
    store = GovernanceStore(tmp_path / "topic.sqlite3")
    quote = "有员工建议让员工在长期激励和短期激励中自行选择。"
    short = "同意"
    store.enqueue("doc", "meeting.md", {"anchor": quote + short})
    job = store.take_job()
    store.finish(
        job,
        [
            dict(subject="员工", predicate="主张", value="自主选择", quote=quote),
            dict(subject="员工", predicate="态度", value="同意", quote=short),
        ],
    )
    evidence = store.claims_for_job(job["id"])
    topic = store.create_topic("激励选择权")
    tid = topic["id"]
    topic = store.set_topic_members(tid, [row["id"] for row in evidence])
    store.stage(
        "doc", "meeting.md", {"adjacent": "引言。" + quote, "short": short + "出席。"}
    )
    store.stage("other", "different.md", {"duplicate-in-other-doc": quote})
    keys = ["anchor", "adjacent", "late", "short", "duplicate-in-other-doc"]
    assert store.resolve_rewrite_chunks(keys) == {}
    draft = store.save_topic_draft(tid, topic["revision"], report(*evidence))
    assert store.resolve_rewrite_chunks(keys) == {"anchor": [], "adjacent": []}
    store.publish_topic(tid, draft["revision"], draft["draft"], "reviewer", False)
    store.stage("doc", "meeting.md", {"late": quote + "下一议题。"})
    hits = store.resolve_rewrite_chunks(keys)
    assert len(hits["anchor"]) == 1
    assert hits == {key: hits["anchor"] for key in ("anchor", "adjacent", "late")}
    store.set_topic_members(tid, [evidence[1]["id"]])
    assert store.resolve_rewrite_chunks(keys) == {
        "anchor": [],
        "adjacent": [],
        "late": [],
    }
    # A delayed source registration may race invalidation or occur after it.
    store.stage("doc", "meeting.md", {"post-invalidation": quote})
    assert store.resolve_rewrite_chunks(["post-invalidation"]) == {
        "post-invalidation": []
    }
    store.remove_document("doc")
    assert store.resolve_rewrite_chunks(keys) == {
        "anchor": [],
        "adjacent": [],
        "late": [],
    }
