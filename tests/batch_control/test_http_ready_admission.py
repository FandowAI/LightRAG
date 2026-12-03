"""The ready runtime can admit requests without serializing startup work."""

import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lightrag.batch_control.contracts import RuntimeLease
from lightrag.batch_control.http_store import HttpStore
from lightrag.batch_control.paths import ControlPaths
from lightrag.batch_control.runtime import RuntimeSupervisor
from lightrag.batch_control.runtime_store import RuntimeStore
from lightrag.batch_control.storage import Conflict, Registry


BATCH = "batch-11111111111111111111111111111111"
REVISION = "rev-11111111111111111111111111111111"


def ready_supervisor(monkeypatch):
    owner = {"active": REVISION, "pending": None}
    control = Mock()
    control.read.return_value = (owner, None, object(), None, object())
    control._ready_lease_cache = {}
    control._ready_lease_locks = {}
    control._ready_lease_guard = threading.Lock()
    record = {
        "state": "ready",
        "config_revision_id": REVISION,
        "purpose": "rag",
        "data_batch_id": BATCH,
        "lease_id": "lease-11111111111111111111111111111111",
        "generation": 1,
        "pid": 1234,
        "process_identity": "1234.0",
        "startup_digest": "a" * 64,
        "workspace": "workspace",
    }
    runtime = object.__new__(RuntimeSupervisor)
    runtime.actor = "api-key"
    runtime.control = control
    runtime.policy = object()
    runtime.store = Mock()
    runtime.store.get.return_value = record
    runtime.backend = Mock()
    runtime.backend.ownership.return_value = "owned"
    runtime._ready_stamp = Mock(return_value=b"same-stamp")
    runtime._proof = Mock(return_value={"collections": {"graph": "workspace"}})
    runtime._spec = Mock(return_value={"startup": {"rag_digest": "same"}})
    runtime.locked = Mock(side_effect=AssertionError("ready path took startup lock"))
    monkeypatch.setattr(
        "lightrag.batch_control.runtime.compile_startup",
        lambda *args: ({"rag_digest": "same"}, {}),
    )
    return runtime, owner, record


def get_ready(runtime, owner):
    return runtime.ready_lease(
        BATCH, REVISION, owner=owner, document=object(), manifest=object()
    )


def test_ready_runtime_uses_verified_lease_without_startup_lock(monkeypatch):
    runtime, owner, record = ready_supervisor(monkeypatch)

    lease = get_ready(runtime, owner)

    assert isinstance(lease, RuntimeLease)
    assert lease.generation == record["generation"]
    runtime._proof.assert_called_once_with(record)
    runtime.locked.assert_not_called()
    runtime.control.read.assert_not_called()


def test_ready_runtime_reuses_validation_until_inputs_change(monkeypatch):
    runtime, owner, _ = ready_supervisor(monkeypatch)
    first = get_ready(runtime, owner)
    second = get_ready(runtime, owner)
    assert second is first
    runtime._proof.assert_called_once()
    runtime._ready_stamp.return_value = b"changed-stamp"
    get_ready(runtime, owner)
    assert runtime._proof.call_count == 2


def test_ready_stamp_invalidates_on_source_and_profile_change(tmp_path):
    project = tmp_path / "project"
    source = project / "lightrag" / "runtime.py"
    source.parent.mkdir(parents=True)
    source.write_text("before")
    (project / "uv.lock").write_text("locked")
    profile = tmp_path / "profile.yaml"
    profile.write_text("before")
    spec = tmp_path / "spec.json"
    spec.write_text("before")
    runtime = object.__new__(RuntimeSupervisor)
    runtime.policy = SimpleNamespace(
        project_directory=project, storage_credentials_file=None
    )
    runtime.control = SimpleNamespace(
        workspace_profile_file=profile,
        catalog=SimpleNamespace(credentials={}),
    )
    owner = {"active": REVISION, "pending": None}
    record = {
        "state": "ready",
        "generation": 1,
        "lease_id": "lease",
        "startup_digest": "digest",
        "pid": 123,
        "process_identity": "123.0",
        "spec_path": str(spec),
    }
    first = runtime._ready_stamp(owner, record)
    source.write_text("after")
    second = runtime._ready_stamp(owner, record)
    assert second != first
    profile.write_text("after")
    assert runtime._ready_stamp(owner, record) != second


def test_ready_runtime_rejects_stale_configuration(monkeypatch):
    runtime, owner, _ = ready_supervisor(monkeypatch)
    owner["active"] = "rev-22222222222222222222222222222222"

    with pytest.raises(Conflict, match="active revision"):
        get_ready(runtime, owner)


def test_unready_runtime_falls_back_to_startup(monkeypatch):
    runtime, owner, record = ready_supervisor(monkeypatch)
    record["state"] = "stopped"

    assert get_ready(runtime, owner) is None
    runtime._proof.assert_not_called()


def test_http_admission_rejects_revision_change_after_lease(tmp_path):
    paths = ControlPaths(tmp_path / "config", tmp_path / "runtime")
    registry = Registry(paths.registry)
    newer = "rev-22222222222222222222222222222222"
    with registry.transaction() as db:
        db.execute(
            "INSERT INTO batches VALUES (?,?,?,?,?,?,?,?,?)",
            (
                BATCH,
                "workspace",
                "a" * 16,
                "batch",
                newer,
                None,
                None,
                "populated",
                "ready",
            ),
        )
    lease = RuntimeLease(
        lease_id="lease-11111111111111111111111111111111",
        data_batch_id=BATCH,
        generation=1,
        pid=1234,
        process_identity="1234.0",
        startup_digest="a" * 64,
        workspace="workspace",
        collections={"graph": "workspace"},
    )
    with RuntimeStore(registry).transaction() as db:
        db.execute(
            "INSERT INTO runtimes VALUES (?,?,?,?)",
            (
                BATCH,
                1,
                "ready",
                json.dumps(
                    {"state": "ready", "lease_id": lease.lease_id, "generation": 1}
                ),
            ),
        )

    with pytest.raises(Conflict, match="changed before HTTP admission"):
        HttpStore(registry, paths).submit(
            "api-key",
            BATCH,
            lease,
            "POST",
            "/query/data",
            "",
            [],
            b"{}",
            revision=REVISION,
        )
