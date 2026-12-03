"""Polling the batch registry must not reserve its SQLite writer slot."""

import json
import sqlite3

import pytest

from lightrag.batch_control.bindings import BindingStore
from lightrag.batch_control.http_store import HttpStore
from lightrag.batch_control.paths import ControlPaths
from lightrag.batch_control.runtime_store import RuntimeStore
from lightrag.batch_control.storage import Registry
from lightrag.batch_control.task_store import TaskStore


BATCH = "batch-11111111111111111111111111111111"
IDENTITY = "http-11111111111111111111111111111111"


def registry_with_http(tmp_path, *, runtime_state="ready"):
    paths = ControlPaths(tmp_path / "config", tmp_path / "runtime")
    registry = Registry(paths.registry)
    with registry.transaction() as db:
        db.execute(
            "INSERT INTO batches VALUES (?,?,?,?,?,?,?,?,?)",
            (
                BATCH,
                "workspace",
                "a" * 16,
                "batch",
                "rev-11111111111111111111111111111111",
                None,
                None,
                "populated",
                "ready",
            ),
        )
    with RuntimeStore(registry).transaction() as db:
        db.execute(
            "INSERT INTO runtimes VALUES (?,?,?,?)",
            (
                BATCH,
                1,
                runtime_state,
                json.dumps(
                    {
                        "state": runtime_state,
                        "generation": 1,
                        "lease_id": "lease-1",
                    }
                ),
            ),
        )
    http = HttpStore(registry, paths)
    with http.transaction() as db:
        db.execute(
            "INSERT INTO business_http VALUES (?,?,?,?)",
            (
                IDENTITY,
                BATCH,
                "running",
                json.dumps(
                    {
                        "id": IDENTITY,
                        "batch": BATCH,
                        "state": "running",
                        "generation": 1,
                        "lease_id": "lease-1",
                    }
                ),
            ),
        )
    return registry, http


def test_status_reads_succeed_while_another_connection_reserves_writer(tmp_path):
    registry, http = registry_with_http(tmp_path)
    writer = sqlite3.connect(registry.path)
    try:
        writer.execute("BEGIN IMMEDIATE")
        assert registry.get(BATCH)["workspace"] == "workspace"
        assert RuntimeStore(registry).get(BATCH)["state"] == "ready"
        assert http.get(BATCH, IDENTITY)["state"] == "running"
        assert len(http.active(BATCH)) == 1
        assert BindingStore(registry).profiles() == {}
        assert TaskStore(registry).list(BATCH) == []
    finally:
        writer.rollback()
        writer.close()


def test_status_read_does_not_reconcile_until_explicit_cleanup(tmp_path):
    registry, http = registry_with_http(tmp_path, runtime_state="stopped")

    assert http.get(BATCH, IDENTITY)["state"] == "running"
    assert len(http.active(BATCH)) == 1
    http.reconcile_stale(BATCH)
    assert http.get(BATCH, IDENTITY)["state"] == "failed"
    assert http.active(BATCH) == []


def test_read_transaction_cannot_write(tmp_path):
    registry, _ = registry_with_http(tmp_path)

    with registry.read_transaction() as db:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("DELETE FROM batches")
