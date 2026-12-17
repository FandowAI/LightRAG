"""Run against a disposable PostgreSQL database with schema creation rights."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from lightrag.conflict_governance.issue_index import IssueIndex
from lightrag.conflict_governance.store import GovernanceStore

pytestmark = pytest.mark.integration


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    if not os.getenv("GOV_TEST_DSN_FILE"):
        pytest.skip("set GOV_TEST_DSN_FILE to a private test credential path")
    import psycopg

    from lightrag.conflict_governance.pg_migration import migrate

    path = tmp_path / "ledger.sqlite3"
    IssueIndex(GovernanceStore(path))
    credentials = Path(os.environ["GOV_TEST_DSN_FILE"])
    monkeypatch.setenv("LIGHTRAG_MANAGED_BATCH_ID", "batch")
    info = migrate(path, "batch", str(credentials))
    try:
        store = GovernanceStore(path)
        try:
            yield store
        finally:
            store.postgres.close()
    finally:
        with psycopg.connect(credentials.read_text().strip()) as conn:
            conn.execute(
                psycopg.sql.SQL("DROP SCHEMA {} CASCADE").format(
                    psycopg.sql.Identifier(info["schema"])
                )
            )


def test_governance_does_not_queue_behind_ingestion(ledger, monkeypatch):
    from lightrag.conflict_governance.service import ConflictGovernance

    service = ConflictGovernance(SimpleNamespace(), ledger)
    scope = ContextVar("scope")
    original = ledger.enqueue

    def enqueue(*args, **kwargs):
        assert scope.get() == "workspace"
        original(*args, **kwargs)

    monkeypatch.setattr(ledger, "enqueue", enqueue)

    async def exercise():
        scope.set("workspace")
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(1))
        release = Event()
        busy = loop.run_in_executor(None, release.wait, 5)
        try:
            await service.record("doc", "file", {"c": "original"})
            assert ledger.queued_chunk_ids("doc") == {"c"}
            assert not await service.topic_history._poll_draft()
            assert not busy.done(), "ledger work waited for the ingestion executor"
        finally:
            release.set()
            await busy

    asyncio.run(exercise())


@pytest.mark.asyncio
async def test_singleton_promotion_needs_no_writer_but_late_sources_do(ledger):
    from tests.kg.test_issue_discovery import add, issue_of, service

    svc, _ = service(ledger, lambda _: "")
    index = svc.issues
    _, a = add(ledger, "a", "员工自选期限。", "员工", "期限", "自选")
    _, b = add(ledger, "b", "员工统一期限。", "员工", "期限", "统一")
    _, c = add(ledger, "c", "员工延长期限。", "员工", "期限", "延长")
    index.index_claims(index.pending_claims())
    issue = issue_of(ledger, a["id"])
    with ledger._db(write=True):
        task = asyncio.create_task(svc.promote_issues([issue]))
        done, _ = await asyncio.wait([task], timeout=1)
    await task
    assert done, "a single passage must not queue for the exclusive fence"
    assert not ledger.topics()
    for claim in (b, c):
        index.apply_discovery([{"claim_ids": [claim["id"]], "issue_id": issue}])
        await svc.promote_issues([issue, issue])
    (topic,) = ledger.topics()
    assert topic["member_count"] == 3
    with pytest.raises(ValueError, match="lease"):
        await svc.promote_issues([issue], {"job_id": 1, "token": "expired"})


@pytest.mark.asyncio
async def test_staging_can_progress_during_background_writer_backlog(ledger):
    from lightrag.conflict_governance.service import ConflictGovernance

    service = ConflictGovernance(SimpleNamespace(), ledger)
    release = Event()
    # Occupy background threads without taking a database lock. A graph
    # publisher should wait only for real conflicts, not the entire backlog.
    backlog = [asyncio.create_task(service.io.write(release.wait, 5)) for _ in range(8)]
    try:
        await asyncio.sleep(0)
        await service.stage("doc", "file", {"c": "original"})
        assert ledger.status()["jobs"]["staged"] == 1
        assert not any(task.done() for task in backlog)
    finally:
        release.set()
        await asyncio.gather(*backlog)


def test_scoped_recall_round_trips_do_not_grow_per_issue(ledger, monkeypatch):
    from psycopg import Connection

    from tests.kg.test_scoped_issue_discovery import add_claim, identity, scoped_row

    index = IssueIndex(ledger)
    for i in range(13):
        _, row, _ = add_claim(
            ledger,
            str(i),
            f"曙光电站负责人为甲{i}。",
            "曙光电站",
            "负责人",
            f"甲{i}",
            payload=identity("曙光电站", f"甲{i}"),
        )
    index.index_claims(index.pending_claims())
    query = scoped_row(index, row["id"])
    calls = []
    execute = Connection.execute

    def count(conn, sql, *args, **kwargs):
        calls.append(sql)
        return execute(conn, sql, *args, **kwargs)

    monkeypatch.setattr(Connection, "execute", count)
    short = index.recall([query], {}, 1, scoped=True)
    baseline = len(calls)
    calls.clear()
    full = index.recall([query], {}, 24, scoped=True)
    assert short["other"] == full["other"][:1]
    assert [i["examples"][0]["claim_id"] for i in full["other"]] == list(
        range(12, 0, -1)
    )
    assert all(i["docs"] == i["members"] == 1 for i in full["other"])
    assert len(calls) == baseline


def test_candidate_context_is_loaded_in_rank_order_without_per_hit_reads(
    ledger, monkeypatch
):
    from lightrag.conflict_governance.pg_store import Session
    from tests.kg.test_issue_discovery import add

    for i in range(12):
        add(ledger, str(i), f"员工第{i}次自选期限。", "员工", "期限", "自选")
    index = IssueIndex(ledger)
    index.index_claims(index.pending_claims())
    tid = ledger.create_topic("自选期限")["id"]
    calls = []
    execute = Session.execute

    def count(self, sql, *args):
        calls.append(sql)
        return execute(self, sql, *args)

    monkeypatch.setattr(Session, "execute", count)
    rows = ledger.topic_candidates(tid, ["2-0", "0-0"], "自选期限")
    assert [r["id"] for r in rows] == [3, 1, 12, 11, 10, 9, 8, 7, 6, 5, 4, 2]
    assert rows[0]["context"] == "员工第2次自选期限。"
    assert len(calls) < 15


def test_decision_publication_and_source_mask_survive_migration(tmp_path, monkeypatch):
    if not os.getenv("GOV_TEST_DSN_FILE"):
        pytest.skip("set GOV_TEST_DSN_FILE to a private test credential path")
    import psycopg
    from lightrag.conflict_governance.pg_migration import migrate
    from lightrag.conflict_governance.cpt_export import export_cpt
    from tests.kg.test_conflict_governance_store import two_sources
    from tests.kg.test_cpt_export import publish

    old, case = two_sources(tmp_path)
    idx = IssueIndex(old)
    idx.index_claims(idx.pending_claims())
    idx.queue_unobserved_jobs()
    while job := idx.take_discovery_job():
        idx.settle_discovery_job(job, "done")
    old.resolve(case["id"], "defer", "核对日期", "复核员")
    tid = publish(old, "住宿费", [1, 2], "两份材料记载的标准不同。")
    expected = export_cpt(old)
    assert expected["paragraphs"]
    credentials = Path(os.environ["GOV_TEST_DSN_FILE"])
    monkeypatch.setenv("LIGHTRAG_MANAGED_BATCH_ID", "batch")
    info = migrate(old.path, "batch", str(credentials))
    try:
        store = GovernanceStore(old.path)
        assert store.get_case(case["id"]) == old.get_case(case["id"])
        assert store.topic(tid) == old.topic(tid)
        assert export_cpt(store)["paragraphs"] == expected["paragraphs"]
        store.remove_document("a")
        assert not store.topic(tid)["published_valid"]
        store.clear()
        assert not store.topic_publications()
        store.postgres.close()
    finally:
        with psycopg.connect(credentials.read_text().strip()) as conn:
            conn.execute(
                psycopg.sql.SQL("DROP SCHEMA {} CASCADE").format(
                    psycopg.sql.Identifier(info["schema"])
                )
            )


def test_migrate_live_ledger_and_lease_once(tmp_path, monkeypatch):
    if not os.getenv("GOV_TEST_DSN_FILE"):
        pytest.skip("set GOV_TEST_DSN_FILE to a private test credential path")
    from lightrag.conflict_governance.pg_migration import migrate
    import psycopg

    path = tmp_path / "ledger.sqlite3"
    original = GovernanceStore(path)
    IssueIndex(original)
    original.enqueue("d", "d.md", {"0": "价格是100元"})
    job = original.take_job()
    original.finish(
        job,
        [dict(subject="报价", predicate="价格", value="100元", quote="价格是100元")],
    )
    original.enqueue("b", "b.md", {str(i): "价格是200元" for i in range(1, 17)})
    credentials = Path(os.environ["GOV_TEST_DSN_FILE"])
    monkeypatch.setenv("LIGHTRAG_MANAGED_BATCH_ID", "batch")
    info = migrate(path, "batch", str(credentials))
    try:
        store = GovernanceStore(path)
        assert store.postgres
        index = IssueIndex(store)
        assert store.claims_for_job(job["id"])[0]["quote"] == "价格是100元"
        with ThreadPoolExecutor(8) as pool:
            jobs = list(pool.map(lambda _: store.take_job(), range(16)))
        assert len({j["id"] for j in jobs}) == 16
        assert store.take_job() is None
        assert not store.finish(dict(jobs[0], token="expired"), [])
        assert store.finish(
            jobs[0],
            [
                dict(
                    subject="报价", predicate="价格", value="200元", quote="价格是200元"
                )
            ],
        )
        rows = index.pending_claims()
        assert [r["id"] for r in rows] == [1, 2]
        index.index_claims(rows)
        index.queue_unobserved_jobs()
        with ThreadPoolExecutor(4) as pool:
            taken = list(pool.map(lambda _: index.take_discovery_job(), range(4)))
        assert {r["job_id"] for r in taken if r} == {job["id"], jobs[0]["id"]}
        for r in filter(None, taken):
            index.settle_discovery_job(r, "done")
        with store._db() as db:
            assert db.execute("SELECT job_id FROM cpt_released_sources").fetchall() == [
                (1,)
            ]
        with store._db(write=True) as db:
            db.executemany(
                "INSERT INTO history_topics(title,state) VALUES(?,'queued')",
                [(f"item-{i}",) for i in range(6)],
            )
            db.executemany(
                "INSERT INTO history_members VALUES(?,1,1,1)",
                [(i,) for i in range(1, 7)],
            )
        with ThreadPoolExecutor(6) as pool:
            leases = list(
                pool.map(lambda _: store.take_topic_generation_window(3), range(6))
            )
        assert len([x for x in leases if x]) == 3
        assert len({x[0]["id"] for x in leases if x}) == 3
        with store._db() as db:
            assert (
                db.execute(
                    "SELECT count(*) FROM cpt_first_raw_members WHERE was_visible=1"
                ).fetchone()[0]
                == 6
            )
        with pytest.raises(RuntimeError, match="migrated"):
            original.take_job()
        assert original.queued_chunk_ids("b") == {str(i) for i in range(1, 17)}
        store.postgres.close()
        with pytest.raises(FileExistsError):
            migrate(path, "batch", str(credentials))
        monkeypatch.setenv("LIGHTRAG_MANAGED_BATCH_ID", "other")
        with pytest.raises(ValueError):
            GovernanceStore(path)
    finally:
        with psycopg.connect(credentials.read_text().strip()) as conn:
            conn.execute(
                psycopg.sql.SQL("DROP SCHEMA {} CASCADE").format(
                    psycopg.sql.Identifier(info["schema"])
                )
            )
