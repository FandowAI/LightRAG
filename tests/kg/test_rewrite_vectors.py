import json

import pytest

from lightrag.conflict_governance import publication_search as search

pytestmark = pytest.mark.offline


def test_native_publication_binding_excludes_other_embedding_spaces():
    from lightrag.conflict_governance.vector_retrieval import native_binding

    spec = dict(
        config_revision_id="r",
        startup=dict(
            purpose="rag",
            environment=dict(
                EMBEDDING_MODEL="Qwen3-VL-Embedding-8B",
                EMBEDDING_DIM="4096",
                EMBEDDING_BINDING_HOST="http://127.0.0.1:9622/v1",
            ),
        ),
    )
    assert native_binding(spec) == ("r", "qwen3-vl-8b-local-4096")
    spec["startup"]["environment"]["EMBEDDING_DIM"] = "1024"
    assert native_binding(spec) is None


@pytest.mark.parametrize(
    "model,dim,port",
    [("qwen3-embedding-0.6b", 1024, 18081), ("qwen3-vl-embedding-8b-fp8", 4096, 18082)],
)
def test_managed_native_spaces_are_distinct(model, dim, port):
    from lightrag.conflict_governance.vector_retrieval import native_binding

    spec = dict(
        config_revision_id="rev",
        startup=dict(
            purpose="rag",
            environment=dict(
                EMBEDDING_MODEL=model,
                EMBEDDING_DIM=str(dim),
                EMBEDDING_BINDING_HOST=f"http://10.17.84.16:{port}/v1/embedding",
            ),
        ),
    )
    assert native_binding(spec) == ("rev", f"{model}-{dim}")


@pytest.mark.asyncio
async def test_publication_ranking_rejects_partial_scores():
    from lightrag.utils import process_chunks_unified
    from lightrag.base import QueryParam

    async def partial_scores(**kwargs):
        return [{"index": 0, "relevance_score": 0.8}]

    with pytest.raises(RuntimeError, match="Incomplete publication"):
        await process_chunks_unified(
            "question",
            [dict(content="a", chunk_id="a"), dict(content="b", chunk_id="b")],
            QueryParam(enable_rerank=True, chunk_top_k=1),
            dict(publication_index=object(), rerank_model_func=partial_scores),
            source_type="mix",
        )


def test_sqlite_index_reader_requires_same_ledger_and_never_creates_tables(
    tmp_path, monkeypatch
):
    import sqlite3
    from types import SimpleNamespace
    from lightrag.base import QueryParam
    from lightrag.conflict_governance.vector_retrieval import data_options
    from scripts.sync_rewrite_vectors import sqlite_snapshot

    monkeypatch.setenv("LIGHTRAG_MANAGED_BATCH_ID", "b")
    path = tmp_path / "ledger.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("create table history_publications(id int)")
    with sqlite_snapshot(path) as db:
        with pytest.raises(sqlite3.OperationalError):
            db.execute("delete from history_publications")
    store = SimpleNamespace(path=path, postgres=None)
    rag = SimpleNamespace(
        _knowledge_rewrite_store=store,
        chunks_vdb=SimpleNamespace(final_namespace="chunks"),
        text_chunks=None,
        _publication_binding=("rev", "s"),
    )
    pin = dict(
        batch="b",
        revision="rev",
        space="s",
        schema="sqlite_ledger",
        collection="rewritten_chunks_v1_sqlite_ledger_1",
        chunk_id=1,
        collection_id=2,
        chunks="chunks",
    )
    switch = path.with_suffix(".additive.json")
    switch.write_text(json.dumps(pin))
    switch.chmod(0o600)
    assert data_options(rag, QueryParam())["publication_store"] is store
    store.path = tmp_path / "other.sqlite3"
    switch.rename(store.path.with_suffix(".additive.json"))
    with pytest.raises(ValueError):
        data_options(rag, QueryParam())


def test_activation_fails_closed_on_changed_vector_space(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from lightrag.base import QueryParam
    from lightrag.conflict_governance.vector_retrieval import data_options

    monkeypatch.setenv("LIGHTRAG_MANAGED_BATCH_ID", "b")
    store = SimpleNamespace(
        postgres=SimpleNamespace(schema="gov_a"), path=tmp_path / "db.sqlite3"
    )
    rag = SimpleNamespace(
        _knowledge_rewrite_store=store,
        chunks_vdb=SimpleNamespace(final_namespace="chunks"),
        text_chunks=None,
        _publication_binding=("rev", "other"),
    )
    pin = dict(
        schema="gov_a",
        batch="b",
        chunks="chunks",
        collection="rewritten_chunks_v1_gov_a_1",
        chunk_id=1,
        collection_id=2,
        revision="rev",
        space="s",
    )
    (tmp_path / "db.additive.json").write_text(json.dumps(pin))
    (tmp_path / "db.additive.json").chmod(0o600)
    with pytest.raises(ValueError):
        data_options(rag, QueryParam())
    rag._publication_binding = ("rev", "s")
    assert data_options(rag, QueryParam())["publication_store"] is store


def test_segments_cover_body_with_overlap_and_fit_embedding_prompt():
    from types import SimpleNamespace

    class Encoder:
        def encode(self, text, **kwargs):
            return SimpleNamespace(offsets=[(i, i + 1) for i in range(len(text))])

    body = "初始规定。" * 159 + "调整为每人每天三百元。" * 100
    row = dict(
        topic_id=17,
        revision=2,
        title="差旅",
        report=json.dumps(
            {"sentences": [{"text": body}], "current": [{"text": "SECRET"}]}
        ),
    )
    parts = list(search.vector_parts(row, Encoder()))
    assert len(parts) >= 3
    assert parts[0]["start"] == 0 and parts[-1]["end"] == len(body)
    for i, p in enumerate(parts):
        assert p["text"] == "差旅\n" + body[p["start"] : p["end"]]
        assert len(p["text"]) <= 900
        if i:
            assert parts[i - 1]["end"] - p["start"] == 80


def test_reconcile_replays_partial_publication_and_removes_revoked_or_old_versions():
    missing, obsolete = search.vector_delta(
        {(1, 4), (2, 1), (3, 3)}, ["1:3:0:1", "1:4:0:2", "2:1:0:1", "4:1:0:1"]
    )
    assert set(missing) == {(1, 4), (3, 3)}
    assert set(obsolete) == {"1:3:0:1", "4:1:0:1"}


@pytest.mark.asyncio
async def test_invalid_vectors_never_become_searchable():
    import numpy as np
    from unittest.mock import AsyncMock, Mock
    from lightrag.conflict_governance import publication_search

    client = Mock()
    parts = [dict(id="1:1:0:1", text="text", start=0, end=4)]
    with pytest.raises(ValueError):
        await publication_search.write_vectors(
            client, "test", parts, AsyncMock(return_value=np.zeros((1, 4096)))
        )
    client.upsert.assert_not_called()
    client.upsert.return_value = {"upsert_count": 1}
    await publication_search.write_vectors(
        client, "test", parts, AsyncMock(return_value=np.ones((1, 4096)))
    )
    assert "text" not in client.upsert.call_args.kwargs["data"][0]
