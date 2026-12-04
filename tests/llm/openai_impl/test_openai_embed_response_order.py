from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.llm.openai import openai_embed

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


@pytest.fixture(params=["openai", "azure", "custom"])
def embed(monkeypatch, request):
    client = AsyncMock()
    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client", lambda **_: client
    )
    monkeypatch.delenv("EMBEDDING_OPENAI_ENDPOINT", raising=False)
    if request.param == "custom":
        monkeypatch.setenv("EMBEDDING_OPENAI_ENDPOINT", "/embeddings")
        create = client.post
    else:
        create = client.embeddings.create

    async def run(rows):
        create.return_value = SimpleNamespace(model="test", data=rows)
        return await openai_embed.func(
            ["first", "second"], model="test", use_azure=request.param == "azure"
        )

    return run


async def test_response_vectors_follow_input_order(embed):
    rows = [
        SimpleNamespace(index=1, embedding=[0.0, 1.0]),
        SimpleNamespace(index=0, embedding=[1.0, 0.0]),
    ]
    assert (await embed(rows)).tolist() == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize("indices", [[0, 0], [0, 2], [0, -1], [0], [0, None]])
async def test_incomplete_or_invalid_response_indices_raise(embed, indices):
    rows = [
        SimpleNamespace(embedding=[1.0], **({"index": i} if i is not None else {}))
        for i in indices
    ]
    with pytest.raises(ValueError, match="Embedding response"):
        await embed(rows)
