"""The managed backend keeps every legacy field, including private recovery data."""

import os
import json
import uuid

import pytest

from lightrag.kg.factory import get_storage_class
from lightrag.base import DocStatus, SourceConflict, SourceUnique


@pytest.mark.offline
def test_managed_row_backends_are_concrete():
    for name in ("ManagedPGKVStorage", "ManagedPGDocStatusStorage"):
        assert not get_storage_class(name).__abstractmethods__


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("LR_TEST_PG"), reason="Dedicated test database required"
)
async def test_managed_pg_recovery_and_indexed_scan(tmp_path, monkeypatch):
    from lightrag.kg.managed_pg import migrate, NAMESPACES

    ws = "test_" + uuid.uuid4().hex
    directory = tmp_path / ws
    directory.mkdir()
    config = {"working_dir": str(tmp_path)}
    opts = dict(workspace=ws, global_config=config, embedding_func=None)
    row = {
        "file_path": "a.md",
        "status": "pending",
        "created_at": "2026",
        "metadata": {"kg_write_state": "pre_graph", "private": ["中文"]},
    }
    for ns in NAMESPACES:
        rows = {"a": row} if ns == "doc_status" else {"old": {"extra": [1]}}
        (directory / f"kv_store_{ns}.json").write_text(json.dumps(rows))
    monkeypatch.setenv("LIGHTRAG_MANAGED_BATCH_ID", ws)
    await migrate(directory, ws, os.environ["LR_TEST_PG"])
    status = get_storage_class("ManagedPGDocStatusStorage")(
        namespace="doc_status", **opts
    )
    chunks = get_storage_class("ManagedPGKVStorage")(namespace="text_chunks", **opts)
    await status.initialize()
    await chunks.initialize()
    try:
        assert await status.get_by_id_strict("a") == row
        assert isinstance(await status.resolve_doc_source_strict("a.md"), SourceUnique)
        await status.upsert({"b": row})
        assert isinstance(
            await status.resolve_doc_source_strict("a.md"), SourceConflict
        )
        page = await status.list_source_conflicts_page(limit=2)
        assert page.conflicts[0].candidate_count == 2
        item = await status.repair_source_conflict(
            "a.md",
            primary_doc_id="b",
            expected_candidate_count=0,
            expected_candidate_fingerprint="",
            dry_run=True,
        )
        await status.repair_source_conflict(
            "a.md",
            primary_doc_id="b",
            expected_candidate_count=2,
            expected_candidate_fingerprint=item.fingerprint,
            dry_run=False,
        )
        assert (await status.resolve_doc_source_strict("a.md")).doc_id == "b"
        await status.update_doc_status_fields("b", {"status": "processing"})
        assert await status.count_docs_by_statuses([DocStatus.PROCESSING]) == 1
        await chunks.upsert({"old": {"content": "a\x00b"}, "new": {"content": "x"}})
        assert (await chunks.get_by_id("old"))["create_time"] == 0
        await chunks.delete(["new"])
        await chunks.finalize()
        await chunks.initialize()
        rows = await chunks.get_by_ids(["new", "old", "old"])
        assert rows[0] is None and rows[1]["content"] == "a\x00b"
        assert rows[1]["llm_cache_list"] == [] and rows[1] == rows[2]
        assert "processing" not in (directory / "kv_store_doc_status.json").read_text()
        await status.upsert(
            {
                str(i): dict(
                    row,
                    content_summary="sample",
                    content_length=6,
                    updated_at=f"2026-01-{i:02}",
                    track_id=f"track-{i}",
                )
                for i in range(1, 13)
            }
        )

        async def forbidden():
            pytest.fail("A page or track query loaded the whole namespace")

        monkeypatch.setattr(status, "snapshot_rows", forbidden)
        docs, count = await status.get_docs_paginated(
            status_filter=DocStatus.PENDING, page_size=10, page=2
        )
        assert count == 12 and [doc_id for doc_id, _ in docs] == ["2", "1"]
        assert list(await status.get_docs_by_track_id("track-3")) == ["3"]
    finally:
        await chunks.finalize()
        await status.finalize()


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("LR_TEST_PG"), reason="Dedicated test database required"
)
async def test_migration_refuses_live_writer_and_rolls_back_bad_namespace(tmp_path):
    from lightrag.batch_control.storage import Conflict
    from lightrag.batch_control.writer_claim import WorkspaceClaim, managed_owner
    from lightrag.kg.managed_pg import NAMESPACES, migrate_owned

    batch = "batch-" + uuid.uuid4().hex
    directory = tmp_path / "w"
    directory.mkdir()
    registry = tmp_path / "control.sqlite3"
    owner = managed_owner(batch, registry)
    for name in NAMESPACES:
        (directory / f"kv_store_{name}.json").write_text("{}")
    last = directory / f"kv_store_{NAMESPACES[-1]}.json"
    last.write_text('{"x":42}')
    args = directory, batch, os.environ["LR_TEST_PG"]
    with WorkspaceClaim(tmp_path, "w", owner=owner):
        with pytest.raises(Conflict):
            await migrate_owned(*args)
    with pytest.raises(ValueError):
        await migrate_owned(*args)
    assert not (directory / "managed-pg.json").exists()
    last.write_text('{"x":{}}')
    assert (await migrate_owned(*args))[NAMESPACES[-1]] == 1
    with pytest.raises(FileExistsError):
        await migrate_owned(*args)
