"""Ordinary LightRAG retrieval must publish only governed evidence to readers."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag import operate
from lightrag.base import QueryParam
from lightrag.utils import Tokenizer, make_relation_chunk_key

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]
PUBLISHED = {
    "id": "topic-1-v8",
    "content": "讨论记录显示，方案先被提出，随后增加了适用条件。",
    "file_path": "议题沿革/激励方式（v8）",
}
ROWS = {
    "old": {"content": "旧说法甲", "file_path": "历史甲.md"},
    "other_old": {"content": "旧说法乙", "file_path": "历史乙.md"},
    "held": {"content": "撤回的旧说法", "file_path": "撤回.md"},
    "clean": {"content": "另一个正常考点", "file_path": "正常.md"},
}


class Records:
    def __init__(self, rows, config=None):
        self.rows = rows
        self.global_config = config or {}
        self.embedding_func = None

    async def get_by_ids(self, keys):
        return [self.rows.get(key) for key in keys]


def settings(model):
    async def resolve(ids, *, question, limit):
        policy = {"old": [PUBLISHED], "other_old": [PUBLISHED], "held": []}
        return {sid: policy[sid] for sid in ids if sid in policy}

    codec = SimpleNamespace(
        encode=lambda text: list(text.encode()), decode=lambda ids: bytes(ids).decode()
    )
    return {
        "role_llm_funcs": {"query": model},
        "tokenizer": Tokenizer("test", codec),
        "knowledge_rewrite_resolver": AsyncMock(side_effect=resolve),
        "kg_chunk_pick_method": "WEIGHT",
    }


def assert_projected(result, prompt):
    data = result.raw_data["data"]
    chunks = {item["chunk_id"]: item["content"] for item in data["chunks"]}
    assert chunks == {
        "topic-1-v8": PUBLISHED["content"],
        "clean": ROWS["clean"]["content"],
    }
    assert len(data["chunks"]) == 2
    assert {ref["file_path"] for ref in data["references"]} == {
        PUBLISHED["file_path"],
        "正常.md",
    }
    assert PUBLISHED["content"] in prompt and ROWS["clean"]["content"] in prompt
    serialized = json.dumps(data, ensure_ascii=False) + prompt
    for forbidden in ("旧说法", "历史甲.md", "历史乙.md", "撤回.md"):
        assert forbidden not in serialized


@pytest.mark.parametrize("stream", [True, False])
async def test_naive_projects_before_model_and_bypasses_stale_cache(stream):
    async def run_model(query, **kwargs):
        async def tokens():
            yield "已回答"

        return tokens() if kwargs["stream"] else "已回答"

    model = AsyncMock(side_effect=run_model)
    cfg = settings(model)
    index = SimpleNamespace(
        cosine_better_than_threshold=0.1,
        query=AsyncMock(
            return_value=[{"id": key, **value} for key, value in ROWS.items()]
        ),
    )
    cache = SimpleNamespace(
        global_config={"enable_llm_cache": True},
        get_by_id=AsyncMock(return_value={"return": "旧说法甲"}),
        upsert=AsyncMock(),
    )
    result = await operate.naive_query(
        "激励方式?",
        index,
        QueryParam(mode="naive", stream=stream, enable_rerank=False),
        cfg,
        hashing_kv=cache,
    )
    if stream:
        assert [part async for part in result.response_iterator] == ["已回答"]
    else:
        assert result.content == "已回答"
    assert_projected(result, model.await_args.kwargs["system_prompt"])
    cache.get_by_id.assert_not_awaited()
    cache.upsert.assert_not_awaited()


@pytest.mark.parametrize("mode", ["local", "global", "hybrid", "mix"])
async def test_graph_summaries_with_hidden_contributors_are_projected(
    monkeypatch, mode
):
    model = AsyncMock(return_value="已回答")
    cfg = settings(model)
    # The visible source_id is limited to one unrelated chunk, while the
    # durable tracker lists withdrawn and superseded contributors as well.
    cfg["knowledge_rewrite_entity_chunks"] = Records(
        {
            "affected": {"chunk_ids": ["clean", "old"]},
        }
    )
    cfg["knowledge_rewrite_relation_chunks"] = Records(
        {
            make_relation_chunk_key("A", "B"): {
                "chunk_ids": ["clean", "other_old", "held"]
            },
        }
    )
    affected = {
        "entity_name": "affected",
        "description": "旧说法甲的摘要",
        "source_id": "clean",
        "file_path": "历史甲.md",
        "truncate": "FIFO 1/2",
    }
    clean = {
        "entity_name": "clean-entity",
        "source_id": "clean",
        "description": "正常摘要",
    }
    relation = {
        "src_id": "A",
        "tgt_id": "B",
        "description": "旧说法乙的摘要",
        "keywords": "旧说法",
        "source_id": "clean",
        "truncate": "KEEP Old",
    }
    monkeypatch.setattr(
        operate,
        "_perform_kg_search",
        AsyncMock(
            return_value={
                "final_entities": [affected, clean],
                "final_relations": [relation],
                "vector_chunks": [],
                "chunk_tracking": {},
                "query_embedding": None,
            }
        ),
    )
    cache = SimpleNamespace(
        global_config={"enable_llm_cache": True},
        get_by_id=AsyncMock(),
        upsert=AsyncMock(),
    )
    result = await operate.kg_query(
        "激励方式?",
        None,
        None,
        None,
        Records(ROWS, cfg),
        QueryParam(
            mode=mode, enable_rerank=False, ll_keywords=["公司"], hl_keywords=["激励"]
        ),
        cfg,
        hashing_kv=cache,
    )
    assert_projected(result, model.await_args.kwargs["system_prompt"])
    assert [e["entity_name"] for e in result.raw_data["data"]["entities"]] == [
        "clean-entity"
    ]
    assert result.raw_data["data"]["relationships"] == []
    cache.get_by_id.assert_not_awaited()
    cache.upsert.assert_not_awaited()
    assert set(cfg["knowledge_rewrite_resolver"].await_args.args[0]) == {
        "clean",
        "old",
        "other_old",
        "held",
    }


async def test_all_hits_withheld_returns_no_context_and_resolver_failure_propagates():
    cfg = settings(AsyncMock())
    index = SimpleNamespace(
        cosine_better_than_threshold=0.1,
        query=AsyncMock(return_value=[{"id": "held", **ROWS["held"]}]),
    )
    param = QueryParam(mode="naive", only_need_context=True)
    assert await operate.naive_query("激励方式?", index, param, cfg) is None
    cfg["knowledge_rewrite_resolver"] = AsyncMock(side_effect=OSError("unavailable"))
    with pytest.raises(OSError, match="unavailable"):
        await operate.naive_query("激励方式?", index, param, cfg)
    cfg["role_llm_funcs"]["query"].assert_not_awaited()


@pytest.mark.parametrize("mode", ["naive", "local", "global", "hybrid", "mix"])
async def test_new_publication_vocabulary_without_raw_hits(monkeypatch, mode):
    model = AsyncMock()
    cfg = settings(model)
    cfg["knowledge_rewrite_resolver"] = AsyncMock(return_value={None: [PUBLISHED]})
    question = "根据最近发布的材料，员工自主选择激励方式时有什么新的适用条件？请说明这条要求在历次讨论中发生了怎样的变化？"
    assert len(question) >= 50
    # Include long questions with no extracted keywords, as well as vector zero-hit.
    monkeypatch.setattr(
        operate, "get_keywords_from_query", AsyncMock(return_value=([], []))
    )
    index = SimpleNamespace(
        cosine_better_than_threshold=0.1, query=AsyncMock(return_value=[])
    )
    param = QueryParam(
        mode=mode, enable_rerank=False, chunk_top_k=2, only_need_context=True
    )
    if mode == "naive":
        result = await operate.naive_query(question, index, param, cfg)
    else:
        result = await operate.kg_query(
            question, None, None, None, Records({}, cfg), param, cfg, chunks_vdb=index
        )
    assert result.raw_data["data"]["chunks"] == [
        {
            "reference_id": "1",
            "chunk_id": PUBLISHED["id"],
            "file_path": PUBLISHED["file_path"],
            "content": PUBLISHED["content"],
        }
    ]
    assert PUBLISHED["content"] in result.content
    cfg["knowledge_rewrite_resolver"].assert_awaited_once_with(
        [], question=question, limit=2
    )
    model.assert_not_awaited()


async def test_direct_and_source_hit_are_one_cited_paragraph():
    cfg = settings(AsyncMock())
    cfg["knowledge_rewrite_resolver"] = AsyncMock(
        return_value={None: [PUBLISHED], "old": [PUBLISHED]}
    )
    index = SimpleNamespace(
        cosine_better_than_threshold=0.1,
        query=AsyncMock(
            return_value=[{"id": sid, **ROWS[sid]} for sid in ("clean", "old")]
        ),
    )
    result = await operate.naive_query(
        "新说法",
        index,
        QueryParam(mode="naive", enable_rerank=False, only_need_context=True),
        cfg,
    )
    assert_projected(result, result.content)
    assert result.raw_data["data"]["chunks"][0]["chunk_id"] == PUBLISHED["id"]
