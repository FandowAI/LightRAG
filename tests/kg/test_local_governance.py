import asyncio

import pytest

from lightrag.conflict_governance import llm

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
async def test_local_validation_upgrades_once_without_changing_other_tasks(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_LOCAL_GOVERNANCE", "true")
    model = llm.GovernanceCompletion()
    assert model.local and model.rewrite and model.debate
    seen = []

    async def call(prompt, **options):
        seen.append((prompt, options))
        return "answer"

    monkeypatch.setattr(model, "_request", call)

    async def invalid():
        await model.complete("ordinary")
        raise ValueError("missing citation")

    with pytest.raises(ValueError, match="missing citation"):
        await model.validated(invalid)
    await model.complete("next")
    assert [o["max_tokens"] for _, o in seen] == [4096, 8192, 4096]
    assert [o["timeout"] for _, o in seen] == [180, 300, 180]
    assert [o["thinking"] for _, o in seen] == [False, True, False]


@pytest.mark.parametrize(
    "title,rows,expected",
    [
        ("合同期限", [{"value": "30天"}, {"value": "60天"}], True),
        ("适用制度版本", [], True),
        ("门店数量", [{"subject": "品牌甲"}, {"subject": "品牌乙"}], True),
        ("资料归档", [{"subject": "资料"}], False),
    ],
)
def test_conflict_routing(title, rows, expected):
    assert llm.complex_topic(title, rows) is expected


@pytest.mark.asyncio
async def test_slots_release_on_cancellation():
    slots = llm.LocalSlots()
    entered = asyncio.Event()

    async def hold():
        async with slots.reserve(True):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(hold())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert sum(slots.active) == 0
