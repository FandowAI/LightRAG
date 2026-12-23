"""Managed extraction/merge handoff and recovery under actual pipeline scheduling."""

import asyncio
from types import SimpleNamespace

import pytest

from .conftest import request_failed_retry
from .test_pipeline_ingress_feed import _build_rag, _MarkerExtract
from lightrag.utils import compute_mdhash_id

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


async def test_rolling_queue_resumes_after_one_departure_at_capacity():
    from lightrag.merge_queue import MergeQueue

    queue = MergeQueue(5, rolling=True)
    ctx = SimpleNamespace(pipeline_cancel_event=asyncio.Event())
    for i in range(5):
        await asyncio.wait_for(queue.wait_for_room(ctx), 0.5)
        await queue.submit(str(i), {str(i)}, None)
    waiting = asyncio.create_task(queue.wait_for_room(ctx))
    await asyncio.sleep(0)
    assert not waiting.done()
    queue.finish(await queue.get())
    await asyncio.wait_for(waiting, 0.5)
    assert queue.qsize() == 4


async def test_wider_merge_pool_keeps_durable_results_on_restart(tmp_path):
    from lightrag.merge_queue import ExtractionJournal

    path = tmp_path / "journal.sqlite3"
    original = ExtractionJournal(path, "rev", workers=16, capacity=500)
    await original.save("d", "sig", {}, [({}, {})], {}, {})
    wider = ExtractionJournal(path, "rev", workers=24, capacity=2000)
    assert await wider.load("d", "sig") == ({}, [({}, {})], {}, {})
    with pytest.raises(ValueError):
        ExtractionJournal(path, "rev", workers=25)
    with pytest.raises(ValueError):
        ExtractionJournal(path, "rev", capacity=2001)


@pytest.mark.parametrize("manual_drain", [False, True])
async def test_rolling_sweep_extracts_across_pages_before_first_commit(
    tmp_path, manual_drain
):
    from lightrag.kg.shared_storage import get_pipeline_ingress
    from lightrag.merge_queue import ExtractionJournal

    calls, commits = [], []
    ready, release = asyncio.Event(), asyncio.Event()

    async def extract(chunks, *args, **kwargs):
        calls.extend(chunks)
        if len(calls) == 4:
            ready.set()
        return [({}, {})]

    async def merge(**kwargs):
        await release.wait()
        commits.append(kwargs["doc_id"])

    rag = await _build_rag(tmp_path, extract, max_parallel_insert=1)
    rag.pipeline_scheduling_page_size = 1
    rag.extraction_journal = ExtractionJournal(tmp_path / "q.db", "rev", workers=1)
    rag.extraction_journal.rolling = True
    rag.entity_merge = SimpleNamespace(merge=merge)
    paths = [f"{n}.txt" for n in range(4)]
    await rag.apipeline_enqueue_documents(
        input=[f"unique text {n}" for n in range(4)], file_paths=paths
    )
    ingress = await get_pipeline_ingress(rag.workspace)
    if manual_drain:
        request_id = await request_failed_retry(rag)
    task = asyncio.create_task(rag.apipeline_process_enqueue_documents())
    try:
        await asyncio.wait_for(ready.wait(), 4)
        assert not commits and not task.done()
        if manual_drain:
            # The drain must span pages without consuming the retry early.
            assert ingress.peek_next_manual_retry().request_id == request_id
    finally:
        release.set()
        await asyncio.wait_for(task, 8)
        await rag.finalize_storages()
    assert len(calls) == len(commits) == len(set(commits)) == 4
    assert ingress.peek_next_manual_retry() is None


async def test_rolling_retry_accepts_uploads_until_exclusive_reset(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("sys.argv", ["lightrag-server"])
    from fastapi import HTTPException

    from lightrag.api.routers.document_routes import (
        _release_enqueue_slot,
        _reserve_enqueue_slot,
    )
    from lightrag.kg.pipeline_ingress import PipelineIngressMessage
    from lightrag.kg.shared_storage import get_pipeline_ingress
    from lightrag.merge_queue import ExtractionJournal

    first, release = asyncio.Event(), asyncio.Event()
    resetting, finish = asyncio.Event(), asyncio.Event()
    commits = []
    selected, held, active, upload = [
        compute_mdhash_id(f"{name}.txt", prefix="doc-")
        for name in ("selected", "held", "active", "upload")
    ]

    async def merge(doc_id, **kwargs):
        if doc_id == active:
            first.set()
            await release.wait()
        if doc_id == upload:
            # Confirmation found an upload behind the first sweep. Its
            # publication must not hold the upload fence either.
            assert await _reserve_enqueue_slot(rag, "concurrent")
            await _release_enqueue_slot(rag, "concurrent")
        commits.append(doc_id)
        if doc_id == selected:
            raise RuntimeError("fails again")

    rag = await _build_rag(tmp_path, _MarkerExtract(), max_parallel_insert=1)
    rag.pipeline_scheduling_page_size = 1
    rag.extraction_journal = ExtractionJournal(tmp_path / "q.db", "rev", workers=1)
    rag.extraction_journal.rolling = True
    rag.entity_merge = SimpleNamespace(merge=merge)
    reset = rag._reset_failed_page

    async def blocked_reset(*args, **kwargs):
        resetting.set()
        await finish.wait()
        return await reset(*args, **kwargs)

    rag._reset_failed_page = blocked_reset
    ingress = await get_pipeline_ingress(rag.workspace)
    task = None
    try:
        await rag.apipeline_enqueue_documents(
            input=["selected", "held", "active"],
            file_paths=["selected.txt", "held.txt", "active.txt"],
        )
        for key in (selected, held):
            await rag.doc_status.update_doc_status_fields(key, {"status": "failed"})
        ingress.request_manual_retry(
            "retry",
            PipelineIngressMessage(
                kind="rescan",
                retry_failed=True,
                request_id="retry",
                retry_doc_ids=(selected,),
            ),
        )
        task = asyncio.create_task(rag.apipeline_process_enqueue_documents())
        await asyncio.wait_for(first.wait(), 5)
        assert await _reserve_enqueue_slot(rag, "upload")
        try:
            await rag.apipeline_enqueue_documents(
                input="upload", file_paths="upload.txt", admission_token="upload"
            )
            assert (await rag.doc_status.get_by_id(upload))["status"] == "pending"
            release.set()
            await asyncio.wait_for(rag.apipeline_process_enqueue_documents(), 2)
            assert not resetting.is_set()
        finally:
            await _release_enqueue_slot(rag, "upload")
        await asyncio.wait_for(resetting.wait(), 5)
        assert ingress.peek_next_manual_retry().request_id == "retry"
        with pytest.raises(HTTPException) as blocked:
            await _reserve_enqueue_slot(rag, "during-reset")
        assert blocked.value.status_code == 409
        finish.set()
        await asyncio.wait_for(task, 5)
        assert ingress.peek_next_manual_retry() is None
        assert sorted(commits) == sorted([active, upload, selected])
        assert (await rag.doc_status.get_by_id(held))["status"] == "failed"
        assert (await rag.doc_status.get_by_id(selected))["status"] == "failed"
        assert (await rag.doc_status.get_by_id(upload))["status"] == "processed"
        assert await _reserve_enqueue_slot(rag, "after")
        await _release_enqueue_slot(rag, "after")
        await rag.chunks_vdb.index_done_callback()
    finally:
        release.set()
        finish.set()
        if task:
            await asyncio.wait_for(task, 8)
        await rag.finalize_storages()


async def test_merge_slots_mix_costs_without_piling_up_long_plans():
    from lightrag.merge_queue import MergeQueue

    queue = MergeQueue(6)
    for i in range(3):
        await queue.submit(str(i), {f"{i}/{j}" for j in range(350)}, asyncio.sleep)
    await queue.submit("short", {"separate"}, asyncio.sleep)
    items = [await queue.get() for _ in range(3)]
    assert [item.doc_id for item in items] == ["0", "1", "short"]
    for item in items:
        queue.finish(item)
    last = await queue.get()
    assert last.doc_id == "2"
    queue.finish(last)
    await queue.join()


async def test_one_extractor_feeds_next_document_during_blocked_merge(tmp_path):
    from lightrag.merge_queue import ExtractionJournal

    active, extracted, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def extract(chunks, *args, **kwargs):
        if active.is_set():
            extracted.set()
        return [({}, {})]

    async def merge(**kw):
        active.set()
        await release.wait()

    rag = await _build_rag(tmp_path, extract, max_parallel_insert=1)
    rag.extraction_journal = ExtractionJournal(
        tmp_path / "queue.db", "revision", workers=1
    )
    rag.entity_merge = SimpleNamespace(merge=merge)
    await rag.apipeline_enqueue_documents(input="first", file_paths="a.txt")
    task = asyncio.create_task(rag.apipeline_process_enqueue_documents())
    try:
        await asyncio.wait_for(active.wait(), 5)
        await rag.apipeline_enqueue_documents(input="second", file_paths="b.txt")
        await asyncio.wait_for(extracted.wait(), 5)
        assert not task.done()
        assert (
            await rag.doc_status.get_by_id(compute_mdhash_id("a.txt", prefix="doc-"))
        )["status"] != "processed"
    finally:
        release.set()
        await asyncio.wait_for(task, 10)
        await rag.finalize_storages()


async def test_retry_reopens_journal_without_reextracting_or_losing_edges(tmp_path):
    from lightrag.merge_queue import ExtractionJournal

    calls = []
    rows = [
        ({"A": [{"entity_type": "person"}]}, {("A", "B"): [{"description": "exact"}]})
    ]

    async def extract(chunks, *args, **kwargs):
        calls.append("extract")
        return rows

    seen = []

    async def merge(**kwargs):
        seen.append(kwargs["chunk_results"])
        if len(seen) == 1:
            raise OSError("merge unavailable")

    rag = await _build_rag(tmp_path, extract, max_parallel_insert=1)
    rag.entity_merge = SimpleNamespace(merge=merge)
    path = tmp_path / "queue.db"
    rag.extraction_journal = ExtractionJournal(path, "rev")
    key = compute_mdhash_id("a.txt", prefix="doc-")
    try:
        await rag.apipeline_enqueue_documents(input="first", file_paths="a.txt")
        await rag.apipeline_process_enqueue_documents()
        assert (await rag.doc_status.get_by_id(key))["status"] == "failed"

        async def unexpected_purge(*args, **kw):
            raise AssertionError(
                "intact pre-graph checkpoint should not purge its sources"
            )

        rag._purge_doc_chunks_and_kg = unexpected_purge
        rag.extraction_journal = ExtractionJournal(path, "rev")
        await request_failed_retry(rag)
        await rag.apipeline_process_enqueue_documents()
        assert (await rag.doc_status.get_by_id(key))["status"] == "processed"
        assert calls == ["extract"] and seen == [rows, rows]
        assert await rag.extraction_journal.load(key) is None
    finally:
        await rag.finalize_storages()


async def test_backlog_popularity_does_not_displace_large_slot():
    from lightrag.merge_queue import MergeQueue

    q = MergeQueue(12)
    await q.submit("running", {"A", "B"}, None)
    running = await q.get()
    await q.submit("large", {"a", "C"}, None, chunks=40)
    for i in range(4):
        await q.submit(str(i), {"A"}, None)
    await q.submit("small", {"b"}, None)
    first = await q.get()
    assert first.doc_id == "large"
    q.finish(first)
    q.finish(running)


async def test_low_overlap_first_with_bounded_bypass():
    from lightrag.merge_queue import MergeQueue

    q = MergeQueue(3)

    async def publish():
        pass

    await q.submit("active", {"hot"}, publish)
    first = await q.get()
    await q.submit("wait", {"hot"}, publish)
    for n in range(10):
        await q.submit(str(n), {str(n)}, publish)
        item = await q.get()
        q.finish(item)
        if n == 0:
            assert item.doc_id == "0"
        if item.doc_id == "wait":
            break
    else:
        pytest.fail("Hot name starved")
    q.finish(first)


async def test_checkpoint_rejects_new_input_model_or_prompt(tmp_path):
    from lightrag.merge_queue import ExtractionJournal

    journal = ExtractionJournal(tmp_path / "queue.db", "revision")
    rag = await _build_rag(tmp_path, _MarkerExtract(), max_parallel_insert=1)
    try:
        doc = {"content": "first", "process_options": "V"}
        sig = journal.signature(rag, doc, "a", "created")
        assert sig != journal.signature(
            rag, {**doc, "content": "changed"}, "a", "created"
        )
        assert sig != journal.signature(
            rag, {**doc, "process_options": "F"}, "a", "created"
        )
        rag.llm_model_name = "new-model"
        assert sig != journal.signature(rag, doc, "a", "created")
        rag.llm_model_name = "gpt-4o-mini"
        rag._entity_extraction_prompt_profile = {"message": "changed"}
        assert sig != journal.signature(rag, doc, "a", "created")
        assert sig != ExtractionJournal(tmp_path / "queue.db", "v2").signature(
            rag, doc, "a", "created"
        )
    finally:
        await rag.finalize_storages()


async def test_extraction_failure_terminates_without_waiting_for_merge(tmp_path):
    from lightrag.merge_queue import ExtractionJournal

    async def broken(*args, **kw):
        raise ValueError("chunking rejected")

    rag = await _build_rag(tmp_path, _MarkerExtract(), max_parallel_insert=1)
    rag.extraction_journal = ExtractionJournal(tmp_path / "queue.db", "revision")
    rag.chunking_func = broken
    key = compute_mdhash_id("a.txt", prefix="doc-")
    try:
        await rag.apipeline_enqueue_documents(input="first", file_paths="a.txt")
        await asyncio.wait_for(rag.apipeline_process_enqueue_documents(), 5)
        assert (await rag.doc_status.get_by_id(key))["status"] == "failed"
        assert await rag.extraction_journal.load(key) is None
    finally:
        await rag.finalize_storages()
