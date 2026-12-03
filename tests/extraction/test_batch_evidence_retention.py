"""Batch packaging retains each center's recalled evidence and provenance."""

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

from lightrag.batch_retrieval import BatchManager
from lightrag.entity_packages import PackageSettings, assemble

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


async def result(center, chunks):
    return await assemble(
        center,
        {center: {}},
        [],
        {
            cid: {"content": text, "file_path": "source", "full_doc_id": cid}
            for cid, text in chunks.items()
        },
        {center: list(chunks)},
        {},
        [],
        PackageSettings(),
        len,
    )


async def test_cross_package_same_id_and_exact_text_remain_in_each_package():
    first = await result("a", {"shared": "shared knowledge", "one": "unique alpha"})
    original = deepcopy(first)
    second = await result(
        "b",
        {"shared": "shared knowledge", "copy": "unique alpha", "two": "unique beta"},
    )
    package = second["packages"][0]
    assert {c["chunk_id"] for c in package["chunks"]} == {"shared", "copy", "two"}
    assert "shared knowledge" in package["distillation_input"]["text"]
    assert "unique alpha" in package["text"]
    assert "unique beta" in package["text"]
    assert first == original


async def test_all_duplicate_center_still_has_its_own_source_record():
    await result("a", {"one": "shared knowledge"})
    second = await result("b", {"one": "shared knowledge"})
    assert len(second["packages"]) == 1
    assert "shared knowledge" in second["packages"][0]["distillation_input"]["text"]
    assert second["packages"][0]["chunks"][0]["provenance"][0]["chunk_id"] == "one"


async def test_near_duplicate_and_changed_numbers_are_retained():
    left = "Recruiting methodology " * 40 + "finish review."
    right = "Recruiting methodology " * 40 + "complete review."
    texts = {"one": left, "two": right, "three": left + " budget 200 dollars"}
    packaged = await result("a", texts)
    assert {
        c["chunk_id"]: c["content"] for c in packaged["packages"][0]["chunks"]
    } == texts


async def test_batch_exports_every_center_including_fully_repeated_evidence(tmp_path):
    async def retrieve(rag, center, settings):
        return await result(
            center,
            {
                "shared": "shared knowledge",
                **({"own": "unique beta"} if center == "b" else {}),
            },
        )

    rag = SimpleNamespace(tokenizer=SimpleNamespace(encode=list))
    manager = BatchManager(rag, root=tmp_path, focus=False, retrieve=retrieve)
    job = await manager.start(["a", "b", "c"], PackageSettings())
    await asyncio.gather(*list(manager.tasks))
    final = manager.get(job["id"])
    assert (
        final["package_count"],
        final["duplicate_chunks"],
        final["skipped"],
        final["failed"],
    ) == (3, 0, 0, 0)
    assert final["items"][2]["status"] == "completed"
    records = list(manager.records(job["id"]))
    assert sum("shared knowledge" in r["text"] for r in records) == 3
    assert "unique beta" in records[1]["text"]


async def test_failed_center_cannot_suppress_later_evidence(tmp_path):
    async def retrieve(rag, center, settings):
        if center == "a":
            raise RuntimeError()
        return await result(center, {"shared": "shared knowledge"})

    manager = BatchManager(
        SimpleNamespace(tokenizer=SimpleNamespace(encode=list)),
        root=tmp_path,
        focus=False,
        retrieve=retrieve,
    )
    job = await manager.start(["a", "b"], PackageSettings())
    await asyncio.gather(*list(manager.tasks))
    final = manager.get(job["id"])
    assert final["package_count"] == 1 and final["duplicate_chunks"] == 0
    assert "shared knowledge" in list(manager.records(job["id"]))[0]["text"]
