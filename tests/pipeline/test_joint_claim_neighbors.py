"""A successful joint extraction can use the chunk vector without calling the encoder."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.conflict_governance.service import ConflictGovernance


pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

TEXT = "会议提议由员工选择期限。"
CLAIM = {
    "subject": "期限",
    "predicate": "谁选择",
    "value": "员工选择",
    "scope": "",
    "quote": TEXT,
}
VECTOR = [0.25, 0.75]


@pytest.mark.parametrize(
    ("mode", "stored", "use_stored", "read_vector"),
    [
        (False, {"c": VECTOR}, True, True),
        (False, {}, False, True),
        (False, OSError("unavailable"), False, True),
        (True, {"c": VECTOR}, False, False),
        (None, {"c": VECTOR}, False, False),
    ],
)
async def test_reuses_only_available_symmetric_vector(
    mode, stored, use_stored, read_vector
):
    read = AsyncMock()
    if isinstance(stored, Exception):
        read.side_effect = stored
    else:
        read.return_value = stored
    chunks = SimpleNamespace(
        embedding_func=SimpleNamespace(supports_asymmetric=mode),
        get_vectors_by_ids=read,
        query=AsyncMock(return_value=[{"id": "other"}]),
    )
    store = SimpleNamespace(joint_claims_for_job=lambda _: json.dumps([CLAIM]))
    service = ConflictGovernance(SimpleNamespace(chunks_vdb=chunks), store)
    job = {"id": 1, "chunk_id": "c", "text": TEXT}
    assert await service._detect(job) == [CLAIM]
    assert job["nearby_chunks"] == ["other"]
    if read_vector:
        read.assert_awaited_once_with(["c"])
    else:
        read.assert_not_awaited()
    kwargs = {"query_embedding": VECTOR} if use_stored else {}
    chunks.query.assert_awaited_once_with(TEXT, top_k=12, **kwargs)


class QdrantVectorDBStorage(SimpleNamespace):
    """A reused collection returns distances without declaring its metric."""


@pytest.mark.parametrize(
    ("storage", "metric", "expected"),
    [
        (SimpleNamespace, "COSINE", 0.32),
        (SimpleNamespace, "L2", None),
        (QdrantVectorDBStorage, None, None),
    ],
)
async def test_neighbour_scores_use_only_calibrated_cosines(storage, metric, expected):
    chunks = storage(
        index_config=SimpleNamespace(metric_type=metric),
        query=AsyncMock(
            return_value=[
                {"id": "c", "distance": 1.0},
                {"id": "nearby", "distance": 0.32},
                {"id": "unknown"},
                {"id": "invalid", "distance": float("nan")},
            ]
        ),
    )
    svc = ConflictGovernance(
        SimpleNamespace(chunks_vdb=chunks),
        SimpleNamespace(joint_claims_for_job=lambda _: json.dumps([CLAIM])),
    )
    job = {"id": 1, "chunk_id": "c", "text": TEXT}
    assert await svc._detect(job) == [CLAIM]
    assert job["nearby_cosines"] == {
        "nearby": expected,
        "unknown": None,
        "invalid": None,
    }


async def test_empty_joint_extraction_needs_no_vector_hints():
    chunks = SimpleNamespace(query=AsyncMock(), get_vectors_by_ids=AsyncMock())
    service = ConflictGovernance(
        SimpleNamespace(chunks_vdb=chunks),
        SimpleNamespace(joint_claims_for_job=lambda _: "[]"),
    )
    assert await service._detect({"id": 1, "chunk_id": "c", "text": "例会附件。"}) == []
    chunks.query.assert_not_awaited()
    chunks.get_vectors_by_ids.assert_not_awaited()
