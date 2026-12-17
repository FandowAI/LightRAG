import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lightrag.conflict_governance import debate, llm, topic_writer
from lightrag.conflict_governance.llm import GovernanceCompletion
from lightrag.conflict_governance.service import ConflictGovernance

pytestmark = pytest.mark.offline


def configure(monkeypatch, rewrite, debates):
    monkeypatch.setenv("KNOWLEDGE_REWRITE_LLM_ENABLED", str(rewrite))
    monkeypatch.setenv("KNOWLEDGE_DEBATE_LLM_ENABLED", str(debates))
    for name, value in {
        "API_KEY": "test-only",
        "BASE_URL": "https://private-provider.invalid/v1",
        "MODEL": "writer",
        "MAX_ASYNC": "1",
        "TIMEOUT": "37",
        "MAX_RETRIES": "0",
    }.items():
        monkeypatch.setenv("KNOWLEDGE_GOVERNANCE_LLM_" + name, value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rewrite,debates", [(False, False), (True, False), (False, True), (True, True)]
)
async def test_writing_and_debate_select_models_independently(
    monkeypatch, rewrite, debates
):
    configure(monkeypatch, rewrite, debates)
    monkeypatch.setattr(llm, "_provider_request", lambda retries: AsyncMock())
    extract = AsyncMock(return_value="extract")
    rag = SimpleNamespace(
        _role_llm_states={"extract": SimpleNamespace(wrapped=extract)}
    )
    store = Mock(lease_seconds=120, postgres=None)
    service = ConflictGovernance(rag, store)
    topic = service.topic_history
    topic.auto_supplement = False
    dedicated = AsyncMock(return_value="dedicated")
    monkeypatch.setattr(topic.governance_model, "complete", dedicated)
    answers = {}

    async def run_writer(title, members, complete, **kwargs):
        answers["writer"] = await complete("write")
        return {}

    async def run_debate(case, complete):
        answers["debate"] = await complete("debate")
        return {}

    monkeypatch.setattr(topic_writer, "generate_topic_report", run_writer)
    monkeypatch.setattr(debate, "run_debate", run_debate)
    await topic._generate(
        {"id": 1, "revision": 1, "members": [{"id": 1}], "title": "title"}, "lease"
    )
    await service._process_debate({"id": 1}, "lease")
    assert answers == {
        "writer": "dedicated" if rewrite else "extract",
        "debate": "dedicated" if debates else "extract",
    }
    writer = dedicated if rewrite else extract
    assert writer.await_args_list[0].kwargs["max_tokens"] == topic.rewrite_output_tokens
    assert await topic.complete("discover") == "extract"


def test_requires_dedicated_credentials_only_when_enabled(monkeypatch):
    configure(monkeypatch, False, False)
    monkeypatch.delenv("KNOWLEDGE_GOVERNANCE_LLM_API_KEY")
    GovernanceCompletion()
    monkeypatch.setenv("KNOWLEDGE_REWRITE_LLM_ENABLED", "true")
    with pytest.raises(ValueError, match="KNOWLEDGE_GOVERNANCE_LLM_API_KEY"):
        GovernanceCompletion()


@pytest.mark.asyncio
async def test_both_roles_share_slots_and_provider_options(monkeypatch):
    configure(monkeypatch, True, True)
    calls, active, peak = [], 0, 0

    async def request(model, prompt, **opts):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        calls.append((model, opts))
        await asyncio.sleep(0.005)
        active -= 1
        return prompt

    factory = Mock(return_value=request)
    monkeypatch.setattr(llm, "_provider_request", factory)
    first, second = GovernanceCompletion(), GovernanceCompletion()
    assert all(call.args == (0,) for call in factory.call_args_list)
    results = await asyncio.gather(first.complete("draft"), second.complete("debate"))
    assert results == ["draft", "debate"]
    assert peak == 1
    assert (
        calls
        == [
            (
                "writer",
                {
                    "base_url": "https://private-provider.invalid/v1",
                    "api_key": "test-only",
                    "timeout": 37,
                    "stream": False,
                },
            )
        ]
        * 2
    )


def test_provider_uses_adapter_retry_policy():
    pytest.importorskip("openai")
    assert llm._provider_request(0).retry.stop.max_attempt_number == 1
    assert llm._provider_request(2).retry.stop.max_attempt_number == 3


@pytest.mark.asyncio
async def test_bailian_claims_discovery_and_drafts_share_a_separate_provider(
    tmp_path, monkeypatch
):
    from lightrag.conflict_governance.store import GovernanceStore

    configure(monkeypatch, True, True)
    monkeypatch.setenv("KNOWLEDGE_BAILIAN_GOVERNANCE", "true")
    monkeypatch.setenv("KNOWLEDGE_DIRECT_JSON", "true")
    monkeypatch.setenv("KNOWLEDGE_GOVERNANCE_LLM_MODEL", "qwen3.8-max")
    monkeypatch.setenv(
        "KNOWLEDGE_GOVERNANCE_LLM_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    store = GovernanceStore(tmp_path / "claims.db")
    store.enqueue("d", "d.md", {"c": "本季度预算暂未确定。"})
    extract = AsyncMock(return_value="[]")
    rag = SimpleNamespace(
        chunks_vdb=SimpleNamespace(
            get_vectors_by_ids=AsyncMock(return_value={}),
            query=AsyncMock(return_value=[]),
        ),
        _role_llm_states={"extract": SimpleNamespace(wrapped=extract)},
    )
    service = ConflictGovernance(rag, store)
    topic = service.topic_history
    request = AsyncMock(return_value="[]")
    topic.governance_model._request = request
    await service._detect(store.take_job())
    await topic.complete("discover")
    await topic.governance_model.complete("draft", max_tokens=8192)
    extract.assert_not_awaited()
    assert request.await_count == 3
    for args in request.await_args_list:
        assert args.args[0] == "qwen3.8-max"
        assert args.kwargs["extra_body"] == {"enable_thinking": False}
    assert request.await_args.kwargs["max_tokens"] == 8192


@pytest.mark.asyncio
async def test_sixty_slots_shared_by_writers_and_debates(monkeypatch):
    configure(monkeypatch, True, True)
    monkeypatch.setenv("KNOWLEDGE_GOVERNANCE_LLM_MAX_ASYNC", "60")
    monkeypatch.setenv("KNOWLEDGE_TOPIC_WORKERS", "60")
    started, release = asyncio.Event(), asyncio.Event()
    active = peak = 0

    async def respond(*args, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 60:
            started.set()
        await release.wait()
        active -= 1
        return "ok"

    monkeypatch.setattr(llm, "_provider_request", lambda retries: respond)
    service = ConflictGovernance(SimpleNamespace(embedding_batch_num=16), Mock())
    assert service.topic_history.generation_concurrency == 60
    models = [service.topic_history.governance_model, GovernanceCompletion()]
    tasks = [asyncio.create_task(models[i % 2].complete("test")) for i in range(72)]
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        assert active == 60
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert peak == 60
