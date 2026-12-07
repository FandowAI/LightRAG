"""Automatic adjudication, queue durability, operator precedence and withdrawals."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from lightrag.conflict_governance import debate
from lightrag.conflict_governance import store as ledger
from lightrag.conflict_governance.service import ConflictGovernance

pytestmark = pytest.mark.offline


def add(store, name, value, auto):
    quote = f"The limit for staff is {value}."
    store.enqueue(name, name, {name: quote})
    assert store.finish(
        store.take_job(),
        [
            {
                "subject": "Staff",
                "predicate": "limit",
                "value": value,
                "quote": quote,
            }
        ],
        auto,
    )


def pair(tmp_path, auto=True):
    store = ledger.GovernanceStore(tmp_path / "evidence.db")
    add(store, "old", "500", auto)
    add(store, "new", "650", auto)
    return store, store.cases()[0]["id"]


def test_case_topic_creation_is_idempotent_and_keeps_case_open(tmp_path):
    store, case_id = pair(tmp_path)
    first = store.topic_from_case(case_id)
    second = store.topic_from_case(case_id)
    assert first["id"] == second["id"]
    assert first["generation_status"] == "queued"
    assert len(first["members"]) == 2
    assert store.get_case(case_id)["status"] == "open"


def test_completed_deferred_debate_can_be_reopened_without_erasing_human_decision(
    tmp_path,
):
    store, case_id = pair(tmp_path, auto=False)
    store.request_debate(case_id)
    _, token = store.take_debate()
    store.settle_debate(case_id, token, "completed", {"rationale": "original"})
    store.resolve(case_id, "defer", "Need evidence", "operator")
    result = store.request_debate(case_id, refresh=True)
    assert result["phase"] == "queued"
    assert store.get_case(case_id)["history"][-1]["actor"] == "operator"


def test_open_adjudication_progress_is_a_complete_partition(tmp_path, monkeypatch):
    store = ledger.GovernanceStore(tmp_path / "evidence.db")
    phases = {
        "unassigned",
        "queued",
        "running",
        "retryable_failed",
        "failed",
        "awaiting_application",
        "deferred",
    }

    def check(**counts):
        status = store.status()
        assert status["adjudication"] == {
            phase: counts.get(phase, 0) for phase in phases
        }
        assert sum(counts.values()) == status["cases"].get("open", 0)

    check()
    add(store, "policy", "500", False)
    add(store, "memo", "600", False)
    case_id = store.cases()[0]["id"]
    check(unassigned=1)
    store.queue_missing_debates()
    check(queued=1)
    now = [1000.0]
    monkeypatch.setattr(ledger.time, "time", lambda: now[0])
    _, token = store.take_debate()
    check(running=1)
    now[0] += store.lease_seconds + 1
    check(queued=1)
    _, token = store.take_debate()
    assert store.settle_debate(case_id, token, "failed", error="TimeoutError")
    check(retryable_failed=1)
    now[0] += 16
    store.take_debate(retry_failed=True)
    now[0] += store.lease_seconds + 1
    check(failed=1)
    assert store.take_debate(retry_failed=True) is None
    check(failed=1)
    store.request_debate(case_id)
    _, token = store.take_debate()
    assert store.settle_debate(
        case_id, token, "completed", {"rationale": "Evidence differs"}
    )
    check(awaiting_application=1)
    store.resolve(case_id, "defer", "Awaiting policy dates", "operator")
    check(deferred=1)
    store.resolve(case_id, "keep_both", "Both apply to different periods", "operator")
    check()


def test_auto_queue_manual_priority_and_single_workspace_worker(tmp_path):
    store, first = pair(tmp_path)
    add(store, "third", "800", True)
    last = store.cases()[-1]["id"]
    assert store.get_debate(first)["phase"] == "queued"
    store.request_debate(last)
    with ThreadPoolExecutor(max_workers=4) as pool:
        leases = list(pool.map(lambda _: store.take_debate(), range(4)))
    [(case, token)] = [lease for lease in leases if lease is not None]
    assert case["id"] == last
    assert store.request_debate(last)["phase"] == "running"
    assert store.renew_debate(last, token)
    assert store.settle_debate(
        last, token, "completed", {"rationale": "Read both sources"}
    )
    reopened = ledger.GovernanceStore(store.path)
    assert reopened.request_debate(last) == reopened.get_debate(last)
    assert reopened.get_debate(last)["result"]["rationale"] == "Read both sources"
    assert reopened.take_debate()[0]["id"] == first
    assert reopened.get_case(last)["decision"] is None


def test_expiry_manual_retry_and_evidence_withdrawal(tmp_path, monkeypatch):
    store, case_id = pair(tmp_path, auto=False)
    assert store.get_debate(case_id)["status"] == "none"
    assert store.take_debate() is None
    store.request_debate(case_id)
    now = [1000.0]
    monkeypatch.setattr(ledger.time, "time", lambda: now[0])
    _, old = store.take_debate()
    now[0] += store.lease_seconds + 1
    _, replacement = store.take_debate()
    assert not store.settle_debate(case_id, old, "completed", {})
    assert store.settle_debate(case_id, replacement, "failed", error="TimeoutError")
    assert store.get_debate(case_id)["status"] == "failed"
    assert store.request_debate(case_id)["error"] is None
    _, replacement = store.take_debate()
    store.remove_document("old")
    assert not store.renew_debate(case_id, replacement)
    assert not store.settle_debate(case_id, replacement, "completed", {})
    with pytest.raises(KeyError):
        store.get_debate(case_id)
    with pytest.raises(KeyError):
        store.request_debate(case_id)


def test_capacity_is_shared_across_store_connections(tmp_path):
    store, _ = pair(tmp_path)
    add(store, "third", "800", True)
    stores = [ledger.GovernanceStore(store.path) for _ in range(6)]
    with ThreadPoolExecutor(max_workers=len(stores)) as pool:
        leases = list(pool.map(lambda db: db.take_debate(max_concurrent=2), stores))
    running = [lease for lease in leases if lease is not None]
    assert len(running) == len({case["id"] for case, _ in running}) == 2
    assert store.status()["adjudication"]["running"] == 2
    first, token = running[0]
    assert store.settle_debate(first["id"], token, "completed", {})
    third, _ = store.take_debate(max_concurrent=2)
    assert third["id"] not in {case["id"] for case, _ in running}
    assert store.take_debate(max_concurrent=2) is None


@pytest.mark.asyncio
async def test_pool_runs_distinct_cases_and_returns_leases_on_shutdown(
    tmp_path, monkeypatch
):
    store, _ = pair(tmp_path)
    add(store, "third", "800", True)
    monkeypatch.setenv("KNOWLEDGE_CONFLICT_DEBATE_CONCURRENCY", "2")
    service = ConflictGovernance(SimpleNamespace(), store)
    active = set()
    occupied = asyncio.Event()

    async def discuss(case, complete):
        assert case["id"] not in active
        active.add(case["id"])
        try:
            if len(active) == 2:
                occupied.set()
            await asyncio.Event().wait()
        finally:
            active.remove(case["id"])

    monkeypatch.setattr(debate, "run_debate", discuss)
    runner = asyncio.create_task(service._debate_loop())
    try:
        await asyncio.wait_for(occupied.wait(), 5)
        counted = store.status()["adjudication"]
        assert (counted["running"], counted["queued"]) == (2, 1)
        interrupted = set(active)
    finally:
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)

    assert not active
    reopened = ledger.GovernanceStore(store.path)
    assert reopened.status()["adjudication"]["queued"] == 3
    resumed = [reopened.take_debate(max_concurrent=2) for _ in range(2)]
    assert {case["id"] for case, _ in resumed} == interrupted


@pytest.mark.asyncio
async def test_shutdown_during_claim_releases_the_lease(tmp_path, monkeypatch):
    store, case_id = pair(tmp_path)
    monkeypatch.setenv("KNOWLEDGE_CONFLICT_DEBATE_CONCURRENCY", "2")
    service = ConflictGovernance(SimpleNamespace(), store)
    claimed, return_claim = Event(), Event()
    take = store.take_debate

    def slow_claim(**kwargs):
        lease = take(**kwargs)
        if lease is not None:
            claimed.set()
            assert return_claim.wait(5)
        return lease

    monkeypatch.setattr(store, "take_debate", slow_claim)
    runner = asyncio.create_task(service._debate_loop())
    try:
        assert await asyncio.to_thread(claimed.wait, 5)
    finally:
        runner.cancel()
        await asyncio.sleep(0)
        return_claim.set()
        await asyncio.gather(runner, return_exceptions=True)
    assert store.get_debate(case_id)["phase"] == "queued"
    assert take(max_concurrent=2)[0]["id"] == case_id


def test_human_decision_fences_in_flight_recommendation(tmp_path):
    store, case_id = pair(tmp_path)
    _, token = store.take_debate()
    store.resolve(case_id, "choose_left", "verified", "owner")
    assert not store.settle_debate(case_id, token, "completed", {})
    assert store.get_debate(case_id)["status"] == "none"
    with pytest.raises(ValueError):
        store.request_debate(case_id)


@pytest.mark.asyncio
async def test_debate_worker_settles_cases_and_sanitizes_provider_errors(
    tmp_path, monkeypatch
):
    store, case_id = pair(tmp_path, auto=False)

    async def model(prompt, **kwargs):
        assert "_priority" in kwargs
        return "response"

    rag = SimpleNamespace(_role_llm_states={"extract": SimpleNamespace(wrapped=model)})
    service = ConflictGovernance(rag, store)

    async def unavailable(case, complete):
        raise RuntimeError("private provider details")

    monkeypatch.setattr(debate, "run_debate", unavailable)
    assert (await service.request_debate(case_id))["phase"] == "queued"
    await service._process_debate(*store.take_debate())
    assert (await service.get_debate(case_id))["error"] == "RuntimeError"

    async def discuss(case, complete):
        assert case["id"] == case_id
        assert await complete("interpret source") == "response"
        return {
            "rationale": "The source amounts differ and neither supplies effective dates.",
            "recommendation": "defer",
            "missing_evidence": "Effective dates are missing.",
            "rewrite": "One document records a limit of 500 and another records 650; their effective dates are unknown.",
            "rewrite_title": "What travel limits did staff discuss?",
            "rounds": [
                {
                    "role": "主持人",
                    "argument": "The dates are missing.",
                    "evidence_ids": [case["left"]["id"], case["right"]["id"]],
                }
            ],
        }

    monkeypatch.setattr(debate, "run_debate", discuss)
    await service.request_debate(case_id)
    worker = asyncio.create_task(service._debate_loop())
    try:

        async def wait_for_result():
            while (
                not store.topic_publications() or not store.get_case(case_id)["history"]
            ):
                await asyncio.sleep(0.02)

        await asyncio.wait_for(wait_for_result(), 5)
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
    assert (await service.get_debate(case_id))["result"]["recommendation"] == "defer"
    assert store.get_case(case_id)["status"] == "open"
    assert store.get_case(case_id)["history"][-1]["action"] == "defer"
    assert store.topic_publications()[0]["report"]["sentences"]


def test_backlog_seeding_and_automatic_retries_survive_restart(tmp_path, monkeypatch):
    store, case_id = pair(tmp_path, auto=False)
    assert store.queue_missing_debates() == 1
    assert store.queue_missing_debates() == 0
    now = [1000.0]
    monkeypatch.setattr(ledger.time, "time", lambda: now[0])
    for _ in range(store.max_attempts):
        case, token = store.take_debate(retry_failed=True)
        assert case["id"] == case_id
        assert store.settle_debate(case_id, token, "failed", error="ValueError")
        assert store.take_debate(retry_failed=True) is None
        now[0] += 16
        store = ledger.GovernanceStore(store.path)
    assert store.take_debate(retry_failed=True) is None
    assert store.get_debate(case_id)["error"] == "ValueError"
    store.request_debate(case_id)
    assert store.take_debate(retry_failed=True)[0]["id"] == case_id


@pytest.mark.asyncio
async def test_worker_replays_completed_case_without_another_model_call(tmp_path):
    store, case_id = pair(tmp_path)
    case, token = store.take_debate()
    assert store.settle_debate(
        case_id,
        token,
        "completed",
        {
            "recommendation": "keep_both",
            "rationale": "Both are recorded proposals.",
            "missing_evidence": "",
            "rounds": [
                {
                    "role": "主持人",
                    "argument": "Both records are relevant.",
                    "evidence_ids": [case["left"]["id"], case["right"]["id"]],
                }
            ],
        },
    )
    reopened = ledger.GovernanceStore(store.path)
    service = ConflictGovernance(SimpleNamespace(), reopened)
    service.auto_debate = True
    runner = asyncio.create_task(service._debate_loop())
    try:

        async def wait_for_settlement():
            while reopened.get_case(case_id)["status"] == "open":
                await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_for_settlement(), timeout=3)
    finally:
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)
    assert len(reopened.get_case(case_id)["history"]) == 1
