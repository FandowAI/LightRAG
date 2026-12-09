"""A maintenance page covers the entire ledger and preserves the billing window."""

import json

import pytest

from lightrag.batch_control.provider_quota import core

pytestmark = pytest.mark.offline


def test_global_pages_reach_dead_tail_and_revisit_live_head_during_continuous_arrivals(
    tmp_path, monkeypatch
):
    now = [1000.0]
    examined = []
    dead = {5}

    def gone(owner):
        examined.append(owner["id"])
        return owner["id"] in dead

    store = core.QuotaStore(tmp_path / "quota.sqlite3", clock=lambda: now[0], gone=gone)
    store.configure({})
    monkeypatch.setattr(core, "process_owner", dict)

    def add(index):
        # Five in the same pool, with the dead owner beyond the first page.
        url = (
            "https://same.invalid/v1"
            if index <= 5
            else f"https://host{index}.invalid/v1"
        )
        identity = store.enqueue(url, "key", "batch", None, 3)
        with store.database(write=True) as db:
            db.execute(
                "UPDATE provider_requests SET state='granted',granted=?,owner=? WHERE id=?",
                (now[0], json.dumps({"id": index}), identity),
            )
        return identity

    initial = [add(index) for index in range(1, 9)]
    for lap in range(5):
        examined.clear()
        if lap:
            dead.add(1)
            add(8 + lap)
        store.maintain(batch_size=2)
        assert len(examined) <= 2
        if lap < 4:
            assert examined == [2 * lap + 1, 2 * lap + 2]
        else:
            assert examined == [1, 2]
        now[0] += core.MAINTENANCE_LEASE_SECONDS + 1
    with store.database() as db:
        orphans = {
            row[0]
            for row in db.execute(
                "SELECT id FROM provider_requests WHERE state='orphaned'"
            )
        }
    assert orphans == {initial[0], initial[4]}


def test_expiration_is_globally_bounded_across_endpoint_policies(tmp_path, monkeypatch):
    now = [1000.0]
    store = core.QuotaStore(
        tmp_path / "quota.sqlite3", clock=lambda: now[0], gone=lambda owner: False
    )
    store.configure(
        {
            "defaults": {"queue_timeout_seconds": 5},
            "endpoints": {"https://host3.invalid/v1": {"queue_timeout_seconds": 600}},
        }
    )
    monkeypatch.setattr(core, "process_owner", dict)
    ids = [
        store.enqueue(f"https://host{i}.invalid/v1", "key", "batch", None, 4)
        for i in range(5)
    ]
    now[0] += 7
    assert store.maintain(batch_size=2)["expired"] == 2
    now[0] += core.MAINTENANCE_LEASE_SECONDS + 1
    assert store.maintain(batch_size=2)["expired"] == 1
    now[0] += core.MAINTENANCE_LEASE_SECONDS + 1
    assert store.maintain(batch_size=2)["expired"] == 1
    with store.database() as db:
        assert [
            row[0]
            for row in db.execute(
                "SELECT id FROM provider_requests WHERE state='queued'"
            )
        ] == [ids[3]]


@pytest.mark.parametrize(
    "defaults", [{"requests_per_minute": 1}, {"tokens_per_minute": 8}]
)
def test_exact_rolling_boundary_keeps_recent_charges(tmp_path, monkeypatch, defaults):
    now = [1000.0]
    store = core.QuotaStore(
        tmp_path / "quota.sqlite3", clock=lambda: now[0], gone=lambda owner: False
    )
    store.configure({"defaults": defaults})
    monkeypatch.setattr(core, "process_owner", dict)

    def add():
        return store.enqueue("https://host.invalid/v1", "key", "batch", None, 8)

    completed = add()
    assert store.poll(completed)["state"] == "granted"
    store.finish(completed)
    now[0] += core.ROLLING_WINDOW_SECONDS
    assert (
        store.maintain(retention_seconds=core.ROLLING_WINDOW_SECONDS)["archived"] == 0
    )
    queued = add()
    assert store.poll(queued)["state"] == "queued"
    now[0] += 0.01
    assert store.poll(queued)["state"] == "granted"
