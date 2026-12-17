"""Run against a disposable PostgreSQL database with schema creation rights."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from lightrag.conflict_governance.issue_index import IssueIndex
from lightrag.conflict_governance.store import GovernanceStore

pytestmark = pytest.mark.integration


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
