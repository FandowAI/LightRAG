"""Bounded reclamation never releases live or unknown provider work.

The maintenance coordinator (startup and periodic) compresses terminal detail
into per-batch/per-task statistics, rejects only expired queue waiters, and
releases slots only for a confirmed-dead owner. Transport cleanup and the ledger
post are retried independently so a closed stream is never re-closed and a
failed post never reports the stream closed.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from types import SimpleNamespace

import httpx
import pytest

from lightrag.batch_control import deletion
from lightrag.batch_control.provider_quota import core, hooks
from lightrag.batch_control.provider_quota.core import (
    MAINTENANCE_LEASE_SECONDS,
    ROLLING_WINDOW_SECONDS,
    QuotaStore,
)

pytestmark = pytest.mark.offline

ENDPOINT = "https://model.invalid/v1"
START = 10_000.0


def configured(tmp_path, *, defaults=None):
    now = [START]
    store = QuotaStore(
        tmp_path / "quota.sqlite3",
        clock=lambda: now[0],
        gone=lambda owner: bool(owner.get("dead")),
    )
    store.configure(
        {"defaults": defaults or {"max_concurrent": 5, "queue_timeout_seconds": 10}}
    )
    return store, now


def insert(
    store,
    identity,
    *,
    state,
    created,
    finished=None,
    granted=None,
    tokens=10,
    pool="pool",
    batch="batch",
    task="task",
    owner=None,
    reason=None,
):
    with store.database(write=True) as db:
        db.execute(
            "INSERT INTO provider_requests(id,pool,endpoint,batch,task,owner,"
            "state,tokens,created,granted,finished,reason) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                identity,
                pool,
                ENDPOINT,
                batch,
                task,
                json.dumps(owner or {}),
                state,
                tokens,
                created,
                granted,
                finished,
                reason,
            ),
        )


def states(store):
    with store.database() as db:
        return {
            row["id"]: dict(row)
            for row in db.execute("SELECT * FROM provider_requests")
        }


def test_terminal_detail_is_archived_in_bounded_batches_with_statistics(tmp_path):
    store, _ = configured(tmp_path)
    for index in range(5):
        insert(
            store,
            f"request-{index}",
            state="finished",
            created=START - 500,
            finished=START - 400,
            tokens=index + 1,
        )

    first = store.maintain(now=START, retention_seconds=60, batch_size=2, batches=1)
    assert first["archived"] == 2
    assert first["skipped"] is False
    # Detail is gone; aggregate statistics survive with the batch/task identity.
    history = store.history("batch", "task")
    assert [
        (item["state"], item["requests"], item["tokens"]) for item in history["items"]
    ] == [("finished", 2, 3)]
    assert set(states(store)) == {f"request-{index}" for index in range(2, 5)}

    drained = store.maintain(
        now=START + MAINTENANCE_LEASE_SECONDS + 1,
        retention_seconds=60,
        batch_size=2,
        batches=5,
    )
    assert drained["archived"] == 3
    assert states(store) == {}
    assert store.history()["items"][0]["requests"] == 5
    assert store.history()["items"][0]["tokens"] == 15
    assert store.summary("batch", "task")["items"][0]["finished"] == 5


def test_retention_never_frees_rolling_rate_or_token_charges(tmp_path):
    store, _ = configured(tmp_path)
    insert(
        store,
        "recent",
        state="finished",
        created=START - 500,
        finished=START - 30,
        tokens=40,
    )
    insert(
        store,
        "old",
        state="finished",
        created=START - 500,
        finished=START - 61,
        tokens=40,
    )

    result = store.maintain(
        now=START,
        retention_seconds=ROLLING_WINDOW_SECONDS,
        batch_size=10,
        batches=2,
    )
    assert result["archived"] == 1
    assert set(states(store)) == {"recent"}
    assert store.summary("batch")["items"][0]["finished"] == 2

    with pytest.raises(ValueError, match="rolling window"):
        store.maintain(
            now=START,
            retention_seconds=ROLLING_WINDOW_SECONDS - 1,
        )


def test_long_granted_request_is_never_released_or_replayed_by_elapsed_time(tmp_path):
    store, _ = configured(tmp_path)
    insert(
        store,
        "long-stream",
        state="granted",
        created=1.0,
        granted=2.0,
        tokens=50,
        owner={"dead": False},
    )

    result = store.maintain(now=START, retention_seconds=60, batch_size=100)
    assert result["released"] == 0
    assert result["archived"] == 0
    assert result["expired"] == 0
    row = states(store)["long-stream"]
    assert row["state"] == "granted"
    assert row["tokens"] == 50
    assert store.summary("batch")["items"][0]["active"] == 1


def test_confirmed_owner_exit_releases_slot_and_retains_unknown_charge(tmp_path):
    store, _ = configured(tmp_path)
    insert(store, "waiting", state="queued", created=START - 500, owner={"dead": True})
    insert(
        store,
        "billed",
        state="granted",
        created=START - 500,
        granted=START - 400,
        tokens=77,
        owner={"dead": True},
    )

    result = store.maintain(now=START, retention_seconds=60, batch_size=100)
    assert result["released"] == 2
    rows = states(store)
    assert rows["waiting"]["state"] == "cancelled"
    assert rows["billed"]["state"] == "orphaned"
    # The unknown upstream result keeps its token debt and is never replayed.
    assert rows["billed"]["tokens"] == 77
    assert rows["billed"]["finished"] == START
    assert "replayed" in rows["billed"]["reason"]


def test_expired_queue_deadline_is_rejected_while_live_waiters_remain(tmp_path):
    store, _ = configured(tmp_path)
    insert(store, "expired", state="queued", created=START - 11, owner={})
    insert(store, "alive", state="queued", created=START - 5, owner={})

    result = store.maintain(now=START, retention_seconds=60, batch_size=100)
    assert result["expired"] == 1
    rows = states(store)
    assert rows["expired"]["state"] == "rejected"
    assert "deadline" in rows["expired"]["reason"]
    assert rows["alive"]["state"] == "queued"


def test_historical_rejected_without_finished_is_reclaimed(tmp_path):
    store, _ = configured(tmp_path)
    insert(
        store,
        "legacy",
        state="rejected",
        created=START - 500,
        finished=None,
        tokens=9,
        reason="Request token reservation exceeds provider capacity",
    )

    result = store.maintain(now=START, retention_seconds=60, batch_size=10)
    assert result["archived"] == 1
    assert states(store) == {}
    history = store.history()["items"]
    assert [(item["state"], item["requests"], item["tokens"]) for item in history] == [
        ("rejected", 1, 9)
    ]


def test_bounded_recovery_cursor_reaches_dead_owner_behind_live_head(tmp_path):
    store, _ = configured(tmp_path)
    insert(store, "alive", state="queued", created=START - 1, owner={"dead": False})
    insert(store, "dead", state="queued", created=START - 1, owner={"dead": True})

    # A bounded pass examines only the live head, but its cursor advances.
    assert (
        store.maintain(now=START, retention_seconds=60, batch_size=1)["released"] == 0
    )
    assert states(store)["dead"]["state"] == "queued"

    second = store.maintain(
        now=START + MAINTENANCE_LEASE_SECONDS + 1,
        retention_seconds=60,
        batch_size=1,
    )
    assert second["released"] == 1
    assert states(store)["dead"]["state"] == "cancelled"


def test_single_coordinator_lease_skips_overlapping_sweeps(tmp_path):
    store, _ = configured(tmp_path)
    insert(store, "old", state="finished", created=100.0, finished=100.0)

    first = store.maintain(now=START, retention_seconds=60)
    assert first["skipped"] is False and first["archived"] == 1
    assert store.maintain(now=START + 1)["skipped"] is True
    assert (
        store.maintain(now=START + MAINTENANCE_LEASE_SECONDS + 1, retention_seconds=60)[
            "skipped"
        ]
        is False
    )


def test_finish_is_idempotent_and_unknown_outcome_keeps_reservation(tmp_path):
    store, _ = configured(tmp_path)
    insert(store, "granted", state="granted", created=1.0, granted=2.0, tokens=25)

    assert (
        store.finish(
            "granted", reason="Transport outcome unknown; reservation retained"
        )
        is True
    )
    row = states(store)["granted"]
    assert row["state"] == "finished"
    assert row["tokens"] == 25
    assert row["reason"] == "Transport outcome unknown; reservation retained"

    # A retried post after the first committed outcome must not rewrite the charge.
    assert store.finish("granted", tokens=999) is False
    assert states(store)["granted"]["tokens"] == 25


async def test_deployment_maintenance_loop_survives_failure_and_stops():
    from lightrag.batch_control.provider_quota.wiring import maintain_providers

    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    calls = []

    class Store:
        def maintain(self):
            calls.append("pass")
            # A failing sweep must not stop the coordinator; the next interval
            # retries while terminal detail stays durable.
            if len(calls) == 1:
                raise RuntimeError("offline simulated sweep failure")
            loop.call_soon_threadsafe(stop.set)

    await asyncio.wait_for(maintain_providers(Store(), stop, interval=0.01), timeout=2)
    assert calls == ["pass", "pass"]


def test_batch_deletion_keeps_active_and_recently_charged_requests(tmp_path):
    runtime = tmp_path / "runtime"
    (runtime / "batch-control").mkdir(parents=True)
    store = QuotaStore(runtime / "batch-control" / "provider-quota.sqlite3")
    store.configure({"defaults": {"max_concurrent": 5}})
    now = START
    insert(store, "active", state="granted", created=now - 900, granted=now - 900)
    insert(store, "waiting", state="queued", created=now - 1)
    insert(
        store,
        "recent",
        state="finished",
        created=now - 900,
        finished=now - 30,
    )
    insert(
        store,
        "old",
        state="finished",
        created=now - 900,
        finished=now - 900,
    )
    insert(
        store,
        "legacy-rejected",
        state="rejected",
        created=now - 900,
        finished=None,
    )
    with store.database(write=True) as db:
        db.execute(
            "INSERT INTO provider_history VALUES (?,?,?,?,?,?,?,?,?)",
            ("pool", ENDPOINT, "batch", "task", "finished", 2, 20, 1.0, 2.0),
        )

    control_registry = runtime / "control.sqlite3"
    with sqlite3.connect(control_registry) as db:
        db.execute("CREATE TABLE batches (id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO batches VALUES ('batch')")

    deletion._delete_registry(
        SimpleNamespace(registry=control_registry, runtime_root=runtime),
        "batch",
        now=now,
    )

    assert set(states(store)) == {"active", "waiting", "recent"}
    with store.database() as db:
        assert db.execute("SELECT COUNT(*) FROM provider_history").fetchone()[0] == 0


class InnerStream(httpx.AsyncByteStream):
    def __init__(self, failures=0):
        self.close_calls = 0
        self.failures = failures

    async def __aiter__(self):
        yield b'data: {"choices":[]}\n\n'

    async def aclose(self):
        self.close_calls += 1
        if self.failures:
            self.failures -= 1
            raise RuntimeError("transport close failed")


async def test_public_response_close_repairs_without_a_second_caller(
    tmp_path, monkeypatch
):
    import asyncio

    store, _ = configured(tmp_path)
    inner = InnerStream(failures=1)
    client, response, stream = await response_with(store, monkeypatch, inner)
    try:
        with pytest.raises(RuntimeError, match="transport close failed"):
            await response.aclose()
        # httpx now considers the response closed. Code using the public API
        # will never call stream.aclose again, even on an explicit retry.
        assert response.is_closed
        await response.aclose()

        async def wait_closed():
            while not stream.closed:
                await asyncio.sleep(0.02)

        await asyncio.wait_for(wait_closed(), 3)
        assert inner.close_calls == 2
        with store.database() as db:
            assert (
                db.execute("SELECT state FROM provider_requests").fetchone()[0]
                == "finished"
            )
    finally:
        await client.aclose()


async def response_with(store, monkeypatch, inner):
    monkeypatch.setattr(core, "process_owner", lambda: {"pid": 1})
    monkeypatch.setattr(
        httpx.AsyncClient,
        "_send_single_request",
        httpx.AsyncClient._send_single_request,
    )
    hooks.install_httpx(
        {
            "registry": str(store.path),
            "batch_id": "batch",
            "endpoints": [ENDPOINT],
        }
    )

    async def transport(request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=inner
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    response = await client.send(
        client.build_request(
            "POST",
            ENDPOINT + "/chat/completions",
            headers={"Authorization": "Bearer key"},
            json={"model": "a", "messages": []},
        ),
        stream=True,
    )
    return client, response, response.stream


async def test_stream_close_failure_does_not_report_closed(tmp_path, monkeypatch):
    store, _ = configured(tmp_path)
    client, _, stream = await response_with(store, monkeypatch, InnerStream(failures=1))
    try:
        with pytest.raises(RuntimeError, match="transport close failed"):
            await stream.aclose()
        assert stream.closed is False
        assert stream.transport_closed is False
        with store.database() as db:
            assert (
                db.execute("SELECT state FROM provider_requests").fetchone()[0]
                == "granted"
            )

        await stream.aclose()
        assert stream.closed is True
        assert stream.transport_closed is True
        assert stream.ledger_finished is True
        with store.database() as db:
            assert (
                db.execute("SELECT state FROM provider_requests").fetchone()[0]
                == "finished"
            )
    finally:
        await client.aclose()


async def test_failed_ledger_post_retries_without_reclosing_transport(
    tmp_path, monkeypatch
):
    store, _ = configured(tmp_path)
    original = QuotaStore.finish
    attempts = []

    def flaky(self, identity, **kwargs):
        attempts.append(identity)
        if len(attempts) == 1:
            raise RuntimeError("ledger post failed")
        return original(self, identity, **kwargs)

    monkeypatch.setattr(QuotaStore, "finish", flaky)
    inner = InnerStream()
    client, _, stream = await response_with(store, monkeypatch, inner)
    try:
        with pytest.raises(RuntimeError, match="ledger post failed"):
            await stream.aclose()
        # The transport is confirmed closed, but the stream is not "closed".
        assert stream.transport_closed is True
        assert stream.ledger_finished is False
        assert stream.closed is False

        await stream.aclose()
        assert stream.closed is True
        assert inner.close_calls == 1
        assert len(attempts) == 2
        with store.database() as db:
            assert (
                db.execute("SELECT state FROM provider_requests").fetchone()[0]
                == "finished"
            )
    finally:
        await client.aclose()
