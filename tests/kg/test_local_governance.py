import asyncio
import json
from unittest.mock import AsyncMock

import pytest
import httpx

from lightrag.conflict_governance import llm

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
async def test_offline_probe_is_shared_and_waits_five_minutes(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_LOCAL_GOVERNANCE", "true")
    model = llm.GovernanceCompletion()
    delays = []
    probe = AsyncMock(
        side_effect=[httpx.ConnectError("down"), httpx.ConnectError("down"), None]
    )
    monkeypatch.setattr(llm, "probe_local", probe)

    async def sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    await asyncio.gather(*(model.wait_ready() for _ in range(20)))
    assert delays == pytest.approx([300, 300], abs=0.1)
    assert probe.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 500, "slow"])
async def test_busy_server_does_not_pause_other_jobs(monkeypatch, status):
    monkeypatch.setenv("KNOWLEDGE_LOCAL_GOVERNANCE", "true")
    model = llm.GovernanceCompletion()
    probe = AsyncMock()
    monkeypatch.setattr(llm, "probe_local", probe)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    async def get(self, url, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={"data": [{"id": llm.LOCAL_MODEL}]},
        )

    attempts = []

    async def post(self, url, **kwargs):
        attempts.append(1)
        if len(attempts) == 1 and status == "slow":
            raise httpx.ReadTimeout("long generation")
        return httpx.Response(
            status if len(attempts) == 1 else 200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "done"}}]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    assert await model.complete("job") == "done"
    assert probe.await_count == 1
    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_local_gate_recovers_after_checkpoint_swap_only_after_real_inference(
    monkeypatch,
):
    monkeypatch.setenv("KNOWLEDGE_LOCAL_GOVERNANCE", "true")
    model = llm.GovernanceCompletion()
    alias = "qwen38-flash-next-29733"
    probes = []
    business = []

    async def get(self, url):
        assert url == "http://127.0.0.1:29733/v1/models"
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={"data": [{"id": alias, "root": "/new/checkpoint"}]},
        )

    async def post(self, url, *, json, headers):
        assert (
            url == "http://127.0.0.1:29733/v1/chat/completions"
            and json["model"] == alias
        )
        if json["messages"][0]["content"] == "job":
            business.append(len(probes))
            if len(business) == 1:
                raise httpx.ConnectError("offline")
            content = "done"
        else:
            probes.append(1)
            content = "bad" if len(probes) == 2 else "OK"
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(llm, "PROBE_INTERVAL", 0.01)
    await asyncio.gather(*(model.wait_ready() for _ in range(24)))
    assert len(probes) == 1
    assert await asyncio.wait_for(model.complete("job"), 3) == "done"
    assert business == [1, 3] and not sum(model._slots.active)


@pytest.mark.asyncio
async def test_wrong_alias_blocks_leasing_and_wait_is_cancellable(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_LOCAL_GOVERNANCE", "true")
    model = llm.GovernanceCompletion()
    checked = asyncio.Event()

    async def get(self, url):
        checked.set()
        return httpx.Response(
            200, request=httpx.Request("GET", url), json={"data": [{"id": "other"}]}
        )

    async def unexpected(*args, **kwargs):
        pytest.fail("wrong alias must not receive a request")

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(httpx.AsyncClient, "post", unexpected)
    task = asyncio.create_task(model.wait_ready())
    await asyncio.wait_for(checked.wait(), 1)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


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


@pytest.mark.asyncio
async def test_local_never_returns_truncated_content_or_reasoning(monkeypatch):
    monkeypatch.setattr(llm, "probe_local", AsyncMock())

    monkeypatch.setenv("KNOWLEDGE_LOCAL_GOVERNANCE", "true")
    calls = []

    async def post(self, url, *, json, headers):
        calls.append(json)
        assert url == "http://127.0.0.1:29733/v1/chat/completions"
        assert json["chat_template_kwargs"]["enable_thinking"]
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [
                    {
                        "message": {
                            "reasoning": "private",
                            "content": "broken" if len(calls) == 1 else "[]",
                        },
                        "finish_reason": "length" if len(calls) == 1 else "stop",
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    answer = await llm.GovernanceCompletion().complete("extract", thinking=True)
    assert answer == "[]" and len(calls) == 2


@pytest.mark.asyncio
async def test_borrowed_slots_return_to_underrepresented_stage_without_preemption():
    slots = llm.LocalSlots()
    release = asyncio.Event()
    order = []

    async def run(stage, thinking=False):
        async with slots.reserve(thinking, stage):
            order.append(stage)
            await release.wait()

    tasks = [asyncio.create_task(run("rewrite")) for _ in range(97)]
    await asyncio.sleep(0)
    assert len(order) == 96
    tasks.append(asyncio.create_task(run("claims")))
    tasks.append(asyncio.create_task(run("discovery")))
    await asyncio.sleep(0)
    for task in tasks[:2]:
        task.cancel()
    await asyncio.gather(*tasks[:2], return_exceptions=True)
    await asyncio.sleep(0)
    assert set(order[96:]) == {"claims", "discovery"}
    assert sum(slots.active) == 96
    tasks[96].cancel()
    release.set()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert sum(slots.active) == 0 and not slots.waiting


@pytest.mark.asyncio
async def test_stage_metrics_keep_retry_usage_separate_and_redact(monkeypatch):
    monkeypatch.setattr(llm, "probe_local", AsyncMock())

    monkeypatch.setenv("KNOWLEDGE_LOCAL_GOVERNANCE", "true")
    records = []

    def capture(msg, *args):
        if msg.startswith("GovernancePerf "):
            records.append(json.loads((msg % args).split(" ", 1)[1]))

    monkeypatch.setattr(llm.logger, "info", capture)

    async def post(self, url, *, json, headers):
        if not records:
            raise httpx.ConnectError("sensitive")
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "usage": {"prompt_tokens": 21, "completion_tokens": 7},
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "secret"}}
                ],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    model = llm.GovernanceCompletion()
    with pytest.raises(ValueError):
        with llm.stage("supplement"):
            assert await model.complete("private") == "secret"
            raise ValueError("sensitive")
    assert [r["error"] for r in records] == ["ConnectError", None, None, "ValueError"]
    assert all(r["stage"] == "supplement" and r["ts"] > 0 for r in records)
    assert records[1]["prompt_tokens"] == 21 and records[1]["completion_tokens"] == 7
    assert records[1]["wait_ms"] >= 0 and records[1]["elapsed_ms"] >= 0
    assert not any(x in str(records) for x in ("private", "secret", "sensitive"))


def test_local_postgres_writer_pipeline_can_overlap_waits(monkeypatch):
    from unittest.mock import Mock
    from lightrag.conflict_governance.topic_service import TopicHistoryService

    monkeypatch.setenv("KNOWLEDGE_LOCAL_GOVERNANCE", "true")
    monkeypatch.setenv("KNOWLEDGE_TOPIC_WORKERS", "80")
    store = Mock(postgres=True)
    service = TopicHistoryService(Mock(embedding_batch_num=16), store)
    assert service.generation_concurrency == 160
    assert service.governance_model.concurrency == 128


@pytest.mark.asyncio
async def test_saturated_pool_rebalances_and_caps_each_mode():
    slots = llm.LocalSlots()
    slots.limit = 128
    release = asyncio.Event()

    async def hold(lane, mode):
        async with slots.reserve(mode, lane):
            await release.wait()

    borrowers = [asyncio.create_task(hold("rewrite", i % 2)) for i in range(128)]
    await asyncio.sleep(0)
    contenders = [
        asyncio.create_task(hold(lane, i % 2))
        for lane, count in (("claims", 24), ("discovery", 48), ("rewrite", 160))
        for i in range(count)
    ]
    await asyncio.sleep(0)
    for task in borrowers:
        task.cancel()
    await asyncio.gather(*borrowers, return_exceptions=True)
    assert slots.by_stage == {"claims": 16, "discovery": 24, "rewrite": 88}
    assert slots.active[1] <= 64 and slots.active[0] <= 96
    release.set()
    await asyncio.gather(*contenders)
    assert not sum(slots.active)


def test_summary_distinguishes_http_retries_and_failed_jobs():
    from scripts import governance_perf

    rows = [
        dict(
            stage="claims",
            kind="call",
            error="ConnectError",
            elapsed_ms=5,
            wait_ms=10,
            attempt=1,
        ),
        dict(
            stage="claims",
            kind="call",
            error=None,
            elapsed_ms=90,
            wait_ms=20,
            attempt=2,
            admission_ms=7,
            prompt_tokens=21,
            completion_tokens=7,
        ),
        dict(stage="claims", kind="stage", error="ValueError", elapsed_ms=1150),
    ]
    result = governance_perf.summarize(rows)["claims"]
    assert result["calls"] == 2 and result["retries"] == 1
    assert result["call_errors"] == {"ConnectError": 1}
    assert result["stage_errors"] == {"ValueError": 1}
    assert result["wait_ms_p95"] == 20 and result["completion_tokens"] == 7


@pytest.mark.asyncio
async def test_stage_separates_executor_wait_and_failed_ledger_work():
    from types import SimpleNamespace
    from lightrag.conflict_governance.lifecycle import LedgerIO

    io = LedgerIO(SimpleNamespace(postgres=None))
    with llm.stage("claims") as outer:
        assert await io.run(len, [1]) == 1
        with llm.stage("discovery") as inner:
            with pytest.raises(ValueError):
                await io.run(int, "invalid")
    assert outer["ledger_calls"] == inner["ledger_calls"] == 1
    assert outer["ledger_wait_ms"] >= 0 and inner["ledger_work_ms"] >= 0
    assert inner["ledger_errors"] == {"ValueError": 1}
