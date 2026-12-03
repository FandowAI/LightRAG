"""Ingestion wiring: a discussion and its ballot become one issue, with no case."""

import asyncio
import json
from unittest.mock import AsyncMock

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, Tokenizer, TokenizerInterface

pytestmark = pytest.mark.offline

DISCUSSION = "会上建议允许员工自行选择激励期限。"
BALLOT = "会议随后表决决定采用自选激励期限方案。"


class CharTokenizer(TokenizerInterface):
    def encode(self, content):
        return list(map(ord, content))

    def decode(self, tokens):
        return "".join(map(chr, tokens))


async def embeddings(texts):
    return np.ones((len(texts), 8), dtype=np.float32)


def claims_response():
    return json.dumps(
        [
            {
                "subject": "员工",
                "predicate": "选择激励期限",
                "value": "允许",
                "quote": DISCUSSION,
                "role": "proposal",
            },
            {
                "subject": "会议",
                "predicate": "表决",
                "value": "采用自选激励期限方案",
                "quote": BALLOT,
                "role": "decision",
            },
        ],
        ensure_ascii=False,
    )


def model_response(prompt):
    if "assignments" in prompt:
        payload = json.loads(prompt[prompt.index('{"new_claims"') :])
        target = payload["candidates"][0]["id"]
        first = payload["new_claims"][0]["id"]
        return json.dumps(
            {
                "assignments": [
                    {
                        "claim_ids": [claim["id"]],
                        "issue_id": target,
                        "role": "assertion",
                        "reason": "",
                        "decisive": [],
                    }
                    for claim in payload["new_claims"]
                    if claim["id"] != first
                ]
            },
            ensure_ascii=False,
        )
    if "同一具体议题" in prompt:
        return json.dumps({"ids": []})
    if DISCUSSION in prompt and BALLOT in prompt:
        return claims_response()
    return "{}"


def make_rag(tmp_path):
    async def model(prompt, **kwargs):
        return model_response(prompt)

    rag = LightRAG(
        working_dir=str(tmp_path / "storage"),
        workspace=f"issue-{tmp_path.name}",
        enable_knowledge_conflicts=True,
        llm_model_func=model,
        entity_extraction_use_json=False,
        addon_params={"kg_extraction_profile": "general"},
        tokenizer=Tokenizer("chars", CharTokenizer()),
        embedding_func=EmbeddingFunc(
            embedding_dim=8, max_token_size=4096, func=embeddings
        ),
    )
    rag._process_extract_entities = AsyncMock(return_value=[])
    return rag


async def until(load, timeout=20):
    async def poll():
        while True:
            value = await asyncio.to_thread(load)
            if value:
                return value
            await asyncio.sleep(0.03)

    return await asyncio.wait_for(poll(), timeout)


async def test_discussion_and_ballot_promote_one_issue_without_a_case(tmp_path):
    rag = make_rag(tmp_path)
    await rag.initialize_storages()
    try:
        await rag.ainsert(DISCUSSION + BALLOT, ids="doc-ac", file_paths="minutes.md")
        store = rag.conflict_governance.store
        topics = await until(
            lambda: [row for row in store.topics() if row["member_count"] == 2]
        )
        assert len(topics) == 1
        assert store.cases("open") == []
        claims = store.topic(topics[0]["id"])["members"]
        assert {claim["quote"] for claim in claims} == {DISCUSSION, BALLOT}
    finally:
        await rag.finalize_storages()
