"""Bounded evidence snapshots, publication lineage and restart safety on real SQLite."""

import json
from contextlib import contextmanager

import pytest

from lightrag.conflict_governance.generation_store import MAX_PAGE_CLAIMS
from lightrag.conflict_governance.store import GovernanceStore

pytestmark = pytest.mark.offline


def _ledger(tmp_path, count):
    store = GovernanceStore(tmp_path / "topics.sqlite")
    with store._db(write=True) as db:
        db.execute("INSERT INTO history_topics(title,state) VALUES('方案','queued')")
        db.executemany(
            """INSERT INTO jobs(id,doc_id,chunk_id,file_path,text,state)
            VALUES(?,?,'chunk','source.md','原文','done')""",
            ((i, str(i)) for i in range(1, count + 1)),
        )
        db.executemany(
            """INSERT INTO claims(id,job_id,topic,subject,predicate,value,scope,quote,start_offset)
            VALUES(?,?,'t','方案','状态','讨论','','原文',0)""",
            ((i, i) for i in range(1, count + 1)),
        )
    return store


def _add(store, ids):
    with store._db(write=True) as db:
        store._offer(db, 1, ids)


def _publication(store, ids, cite):
    """An existing human-reviewed publication may cite just one of its sources."""
    _add(store, ids)
    report = _report(cite)
    with store._db(write=True) as db:
        db.execute(
            """INSERT INTO history_publications
            SELECT id,revision,?,'editor',0,1,1 FROM history_topics WHERE id=1""",
            (json.dumps(report),),
        )
        db.execute(
            """INSERT INTO history_publication_members
            SELECT t.id,t.revision,m.claim_id FROM history_topics t JOIN history_members m
            ON m.topic_id=t.id WHERE t.id=1"""
        )
        db.execute(
            """UPDATE history_topics SET dirty=0,state='ready',draft=? WHERE id=1""",
            (json.dumps(report),),
        )
    return report


def _report(*ids):
    return {
        "sentences": [{"text": "讨论了方案。", "evidence_ids": list(ids)}],
        "current": [],
        "gaps": [],
        "critique": [],
    }


def _ids(page):
    return [r["id"] for r in page["members"]]


def test_idle_writer_does_not_reserve_a_transaction(tmp_path):
    store = GovernanceStore(tmp_path / "empty.sqlite")
    with store._db(write=True):
        assert store.take_topic_generation_window() is None


def test_evidence_registration_precedes_background_work_in_writer_queue(tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor

    store = GovernanceStore(tmp_path / "writers.sqlite")

    def background():
        with store._db(write=True) as db:
            return db.execute(
                "SELECT count(*) FROM jobs WHERE state='staged'"
            ).fetchone()[0]

    def queued(count):
        deadline = time.monotonic() + 3
        while len(store._writer.waiters) < count:
            assert time.monotonic() < deadline
            time.sleep(0.001)

    with ThreadPoolExecutor(2) as threads:
        with store._db(write=True):
            earlier = threads.submit(background)
            queued(2)
            later = threads.submit(store.stage, "doc", "a.md", {"chunk": "source"})
            queued(3)
        later.result(timeout=3)
        assert earlier.result(timeout=3) == 1


def test_ten_thousand_registered_sources_only_read_one_new_chunk(tmp_path, monkeypatch):
    store = _ledger(tmp_path, 10_001)
    # ID 1 existed before the publication but was enrolled later. A high-water
    # claim ID or using sentence citations as coverage would lose this delta.
    old = _publication(store, range(2, 10_002), 2)
    _add(store, [1])
    statements = []
    conn = store._db

    @contextmanager
    def traced(**kwargs):
        with conn(**kwargs) as db:
            db.set_trace_callback(statements.append)
            yield db

    monkeypatch.setattr(store, "_db", traced)
    page, token = store.take_topic_generation_window()
    rev = page["revision"]
    assert _ids(page) == [1] and page["base_report"] == old and not page["has_more"]
    assert [
        r["id"] for r in store.generation_old_sources(1, rev, token, [2, 4, 1], 3)
    ] == [2, 4]
    assert store.finish_topic_generation(1, rev, token, _report(2, 1))
    reads = [s for s in statements if "AS context" in s]
    assert reads and all(
        "WHERE c.id IN (SELECT value FROM json_each(" in s for s in reads
    )
    assert not any(
        "ORDER BY p.revision DESC" in s and "SELECT p.*" in s for s in statements
    )
    with store._db() as db:
        row = db.execute(
            """SELECT p.revision,p.approve_current,a.current_revision
            FROM history_publications p JOIN history_auto_saves a USING(topic_id,revision)
            WHERE p.valid=1"""
        ).fetchone()
        assert row["approve_current"] == 0 and row["current_revision"] is None
        assert (
            db.execute(
                "SELECT count(*) FROM history_publication_members WHERE revision=?",
                (row["revision"],),
            ).fetchone()[0]
            == 10_001
        )


def test_cold_pages_resume_after_expiry_and_append_during_both_leases(tmp_path):
    store = _ledger(tmp_path, 7)
    _add(store, [1, 2, 3, 4, 5])
    page, token = store.take_topic_generation_window(max_blocks=2)
    rev = page["revision"]
    assert _ids(page) == [1, 2] and page["base_report"] is None and page["has_more"]
    _add(store, [6])
    with pytest.raises(ValueError, match="unread"):
        store.finish_topic_generation(1, rev, token, _report(1))
    with pytest.raises(ValueError, match="unregistered"):
        store.checkpoint_topic_generation(
            1, rev, token, page["next_cursor"], _report(5)
        )
    second = store.checkpoint_topic_generation(
        1, rev, token, page["next_cursor"], _report(1, 2)
    )
    assert _ids(second) == [3, 4] and second["base_report"] == _report(1, 2)
    with store._db(write=True) as db:
        db.execute("UPDATE history_topics SET deadline=0 WHERE id=1")
    retry, new_token = store.take_topic_generation_window(max_blocks=99)
    assert retry == second and new_token != token
    assert not store.finish_topic_generation(1, rev, token, _report(1))
    _add(store, [7])
    last = store.checkpoint_topic_generation(
        1, rev, new_token, retry["next_cursor"], _report(1, 3)
    )
    assert _ids(last) == [5] and not last["has_more"]
    with pytest.raises(ValueError, match="unregistered"):
        store.finish_topic_generation(1, rev, new_token, _report(6))
    assert store.finish_topic_generation(1, rev, new_token, _report(1, 3, 5))
    with store._db() as db:
        assert db.execute("SELECT state FROM history_topics").fetchone()[0] == "queued"
        assert [
            r[0] for r in db.execute("SELECT claim_id FROM history_publication_members")
        ] == list(range(1, 6))
    follow, token = store.take_topic_generation_window(max_blocks=2)
    assert _ids(follow) == [6, 7] and follow["base_report"] == _report(1, 3, 5)
    assert store.finish_topic_generation(
        1, follow["revision"], token, _report(1, 3, 5, 7)
    )


def test_deletion_invalidates_checkpoint_and_withdraws_base(tmp_path):
    store = _ledger(tmp_path, 5)
    _publication(store, [1, 2], 1)
    _add(store, [3, 4, 5])
    page, token = store.take_topic_generation_window(max_blocks=1)
    rev = page["revision"]
    second = store.checkpoint_topic_generation(
        1, rev, token, page["next_cursor"], _report(1, 3)
    )
    assert _ids(second) == [4]
    store.remove_document("1")
    assert (
        store.checkpoint_topic_generation(
            1, rev, token, second["next_cursor"], _report(1, 4)
        )
        is None
    )
    replacement, _ = store.take_topic_generation_window(max_blocks=1)
    assert replacement["base_report"] is None and _ids(replacement) == [2]
    assert not store.topic_publications()


def test_human_correction_and_legacy_inferred_membership_require_rebuild(tmp_path):
    store = _ledger(tmp_path, 5)
    old = _publication(store, [1, 2], 1)
    _add(store, [3])
    page, token = store.take_topic_generation_window(max_blocks=1)
    assert page["base_report"] == old
    with store._db(write=True) as db:
        db.execute(
            "INSERT INTO cases(id,topic,lhs,rhs,reason) VALUES(1,'方案',1,2,'不同记载')"
        )
    store.resolve(1, "merge", "已核对", "经办人", merged_text="核实后维持方案。")
    assert not store.finish_topic_generation(1, page["revision"], token, _report(1, 3))
    fresh, tok = store.take_topic_generation_window(max_blocks=1)
    assert fresh["base_report"] is None and _ids(fresh) == [1]
    assert store.fail_topic_generation(
        1, fresh["revision"], tok, RuntimeError("model unavailable")
    )
    assert store.topic(1)["published_valid"] and store.topic(1)["published"] == old
    store.request_topic_generation(1)
    fresh, tok = store.take_topic_generation_window(max_blocks=1)
    fresh = store.checkpoint_topic_generation(
        1, fresh["revision"], tok, fresh["next_cursor"], _report(1)
    )
    fresh = store.checkpoint_topic_generation(
        1, fresh["revision"], tok, fresh["next_cursor"], _report(1, 2)
    )
    assert (
        fresh["base_report"]["operator_findings"][0]["conclusion"] == "核实后维持方案。"
    )
    assert store.finish_topic_generation(1, fresh["revision"], tok, _report(1, 3))

    legacy = _ledger(tmp_path / "legacy", 3)
    _publication(legacy, [1, 2], 1)
    _add(legacy, [3])
    with legacy._db(write=True) as db:
        db.execute("DELETE FROM history_migrations WHERE name='publication_members'")
        db.execute("DELETE FROM history_publication_members")
    upgraded = GovernanceStore(legacy.path)
    first, _ = upgraded.take_topic_generation_window(max_blocks=1)
    assert _ids(first) == [1] and first["base_report"] is None


def test_many_claims_in_one_block_and_force_incremental_token_limit(tmp_path):
    store = _ledger(tmp_path, MAX_PAGE_CLAIMS + 1)
    with store._db(write=True) as db:
        db.execute("UPDATE claims SET job_id=1")
    _add(store, range(1, MAX_PAGE_CLAIMS + 2))
    page, token = store.take_topic_generation_window()
    assert _ids(page) == list(range(1, MAX_PAGE_CLAIMS + 1)) and page["has_more"]
    last = store.checkpoint_topic_generation(
        1, page["revision"], token, page["next_cursor"], _report(1)
    )
    assert _ids(last) == [MAX_PAGE_CLAIMS + 1]
    assert store.finish_topic_generation(
        1, page["revision"], token, _report(1, MAX_PAGE_CLAIMS + 1)
    )

    small = _ledger(tmp_path / "small", 2)
    _add(small, [1, 2])
    page, token = small.take_topic_generation_window()
    assert not page["incremental"]
    forced = small.incremental_topic_generation(1, page["revision"], token)
    assert forced["incremental"] and not forced["has_more"] and _ids(forced) == [1, 2]
    assert small.finish_topic_generation(1, page["revision"], token, _report(1, 2))
    small.request_topic_generation(1)
    page, token = small.take_topic_generation_window()
    unchanged = small.incremental_topic_generation(1, page["revision"], token)
    assert not unchanged["members"] and unchanged["base_report"] == _report(1, 2)
    assert small.finish_topic_generation(
        1, page["revision"], token, unchanged["base_report"]
    )
    assert len(small.topic(1)["history"]) == 1


def test_retained_verification_is_reused_but_modified_quote_is_checked(tmp_path):
    store = _ledger(tmp_path, 4)
    quotes = [
        "第66次管理研讨会住宿费用上限为500元",
        "第66次管理研讨会住宿费用上限为650元",
        "第66次管理研讨会住宿费用上限全票通过650元",
    ]
    with store._db(write=True) as db:
        db.executemany(
            "UPDATE claims SET quote=? WHERE id=?",
            [(q, i) for i, q in enumerate(quotes, 1)],
        )
        db.executemany(
            "UPDATE jobs SET text=? WHERE id=?",
            [(q, i) for i, q in enumerate(quotes, 1)],
        )
    _add(store, [1, 2, 3])
    page, token = store.take_topic_generation_window()
    initial = _report(1, 2, 3)
    initial["verifications"] = [
        {
            "accounts": [
                {"id": i, "anchor": quotes[i - 1], "agenda": "住宿费用上限"}
                for i in (1, 2)
            ],
            "authority_id": 3,
            "kind": "ballot",
            "anchor": quotes[2],
            "agenda": "住宿费用上限",
            "quote": "全票通过650元",
        }
    ]
    assert store.finish_topic_generation(1, page["revision"], token, initial)
    _add(store, [4])
    page, token = store.take_topic_generation_window(max_blocks=1)
    assert _ids(page) == [4]
    edited = page["base_report"]
    edited["sentences"].append({"text": "后续继续讨论。", "evidence_ids": [4]})
    edited["verifications"][0]["quote"] = "实际全票通过800元"
    with pytest.raises(ValueError, match="quote"):
        store.finish_topic_generation(1, page["revision"], token, edited)
    edited["verifications"][0]["quote"] = "全票通过650元"
    assert store.finish_topic_generation(1, page["revision"], token, edited)
    assert store.topic(1)["published"]["verifications"] == initial["verifications"]
