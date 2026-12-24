import sqlite3
import pytest
from lightrag.batch_control.index_rebuild.worker import CaptureRunner
from lightrag.batch_control.storage import Registry


@pytest.mark.offline
def test_idle_capture_check_does_not_take_registry_writer_slot(tmp_path):
    runner = object.__new__(CaptureRunner)
    runner.registry = Registry(tmp_path / "control.sqlite3")
    runner.spec = {"data_batch_id": "b"}
    with runner.registry.transaction() as db:
        db.execute(
            "INSERT INTO batches(id,workspace,namespace,name,active,index_state) VALUES('b','w','abcdef0123456789','demo','r','empty')"
        )
    with sqlite3.connect(runner.registry.path) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert runner.requested() is None
