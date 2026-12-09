"""Exercise physical embedding capacity with the real ledger and HTTP adapters."""

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from lightrag.batch_control.provider_quota import core, hooks, wiring

pytestmark = pytest.mark.offline

FIRST = "http://gpu.invalid/v1/embedding"
ALIAS = "http://alias.invalid/v1/embeddings"
OTHER = "http://other.invalid/v1/embeddings"


def limits(*urls, **defaults):
    return {
        "defaults": defaults,
        "embedding_resources": {"gpu": {"max_concurrent": 1, "endpoints": list(urls)}},
    }


def test_shipped_profiles_have_physical_limits_and_aliases_are_unambiguous():
    config = Path(__file__).resolve().parents[2] / "config" / "runtime"
    deployment = yaml.safe_load(
        (config / "batch-control-9621.yaml").read_text(encoding="utf-8")
    )
    profile = yaml.safe_load(
        (config / "workspace-profile-9621.yaml").read_text(encoding="utf-8")
    )
    settings = core.configuration(deployment["provider_limits"])
    for name in profile["new_batch_embedding_profiles"]:
        entry = profile["profiles"][name]
        resource = core.QuotaStore._resource(
            settings["embedding_resources"], entry["api_url"]
        )
        assert (
            settings["embedding_resources"][resource]["max_concurrent"]
            == entry["max_async"]
        )
    assert (
        settings["embedding_resources"]["windows-embedding-fp8"]["max_concurrent"] == 1
    )
    settings["embedding_resources"]["collision"] = {
        "endpoints": ["http://10.17.84.16:18082/v1/embeddings"],
        "max_concurrent": 2,
    }
    with pytest.raises(ValueError, match="only one"):
        core.configuration(settings)


@pytest.fixture
def store(tmp_path, monkeypatch):
    # Production owner verification uses Linux procfs. Keep the scheduling and
    # accounting implementation real when exercising it on a Windows checkout.
    monkeypatch.setattr(core, "process_owner", lambda: {"pid": os.getpid()})
    factory = partial(core.QuotaStore, gone=lambda owner: False)
    monkeypatch.setattr(hooks, "QuotaStore", factory)
    result = factory(tmp_path / "quota.sqlite3")
    result.configure(limits(FIRST, ALIAS))
    return result


def test_batches_rotate_and_each_batch_preserves_fifo(store):
    def queue(batch, key, url):
        return store.enqueue(url, key, batch, "task", 10)

    a, a2, a3 = (queue("a", "key1", FIRST) for _ in range(3))
    b, b2 = (queue("b", "key2", ALIAS) for _ in range(2))
    ref = queue("other", "key2", OTHER)
    assert store.poll(a2)["state"] == "queued"
    assert store.poll(b)["state"] == "queued"
    assert store.poll(a)["state"] == store.poll(ref)["state"] == "granted"
    store.finish(a)
    assert store.poll(a2)["state"] == "queued"
    assert store.poll(b)["state"] == "granted"
    assert store.poll(a2)["state"] == "queued"
    store.finish(b)
    assert store.poll(b2)["state"] == "queued"
    assert store.poll(a2)["state"] == "granted"
    store.finish(a2)
    store.finish(b2, reason="cancelled before dispatch")
    assert store.poll(a3)["state"] == "granted"
    with store.database() as db:
        assert not db.execute("SELECT 1 FROM provider_batch_turns").fetchone()
        assert (
            db.execute(
                "SELECT COUNT(*) FROM provider_requests WHERE granted IS NOT NULL"
            ).fetchone()[0]
            == 5
        )


@pytest.mark.parametrize(
    "defaults", [{"requests_per_minute": 1}, {"tokens_per_minute": 10}]
)
def test_quota_exhaustion_does_not_block_other_credentials(store, defaults):
    store.configure(limits(FIRST, **defaults))
    used = store.enqueue(FIRST, "used-key", "batch-a", None, 10)
    assert store.poll(used)["state"] == "granted"
    store.finish(used)
    wait = store.enqueue(FIRST, "used-key", "batch-a", None, 10)
    other = store.enqueue(FIRST, "fresh-key", "batch-b", None, 10)
    assert store.poll(wait)["state"] == "queued"
    assert store.poll(other)["state"] == "granted"


def test_rpm_with_mixed_chat_and_embedding_has_no_scheduling_deadlock(store):
    base = "http://gpu.invalid/v1"
    store.configure(limits(base, max_concurrent=5))

    def add(route, batch):
        return store.enqueue(base + route, "same", batch, None, 10)

    first = add("/embeddings", "batch-a")
    another = add("/embeddings", "batch-a")
    chat = add("/chat/completions", "chat")
    last = add("/embeddings", "batch-b")
    for current in (first, another, chat, last):
        assert store.poll(current)["state"] == "granted"
        store.finish(current)


def test_group_change_covers_inflight_requests(store):
    store.configure({})
    live = store.enqueue(FIRST, "old-key", "old", None, 2)
    assert store.poll(live)["state"] == "granted"
    store.configure(limits(FIRST, ALIAS))
    new = store.enqueue(ALIAS, "new-key", "new", None, 2)
    assert store.poll(new)["state"] == "queued"
    store.finish(live)
    assert store.poll(new)["state"] == "granted"


def test_another_pool_recovers_a_dead_holder_without_a_new_request_in_its_pool(store):
    now = [1000]
    store.clock = lambda: now[0]
    dead = store.enqueue(FIRST, "dead-key", "old", None, 2)
    assert store.poll(dead)["state"] == "granted"
    with store.database(write=True) as db:
        db.execute("UPDATE provider_requests SET owner='{}' WHERE id=?", (dead,))
    now[0] += 2
    store.gone = lambda owner: "pid" not in owner
    new = store.enqueue(ALIAS, "other-key", "new", None, 2)
    assert store.poll(new)["state"] == "granted"
    assert store.poll(dead)["state"] == "orphaned"


def test_live_batch_can_advance_past_an_unpolled_expired_head_on_another_key(store):
    now = [1000.0]
    store.clock = lambda: now[0]
    store.configure(limits(FIRST, ALIAS, queue_timeout_seconds=5))
    stale = store.enqueue(FIRST, "old-key", "one-batch", None, 2)
    now[0] += 6
    fresh = store.enqueue(ALIAS, "new-key", "one-batch", None, 2)
    assert store.poll(fresh)["state"] == "queued"
    assert store.poll(stale)["state"] == "rejected"
    assert store.poll(fresh)["state"] == "granted"


def test_preupgrade_requests_and_charges_survive(tmp_path, monkeypatch):
    path = tmp_path / "legacy.sqlite3"
    now = 2345
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE quota_settings(id INTEGER PRIMARY KEY,record TEXT)")
        db.execute(
            "INSERT INTO quota_settings VALUES (1,?)",
            (json.dumps({"defaults": {}, "endpoints": {}}),),
        )
        db.execute("""CREATE TABLE provider_requests(sequence INTEGER PRIMARY KEY AUTOINCREMENT,
          id TEXT UNIQUE NOT NULL,pool TEXT NOT NULL,endpoint TEXT NOT NULL,batch TEXT NOT NULL,
          task TEXT,owner TEXT NOT NULL,state TEXT NOT NULL,tokens INTEGER NOT NULL,
          created REAL NOT NULL,granted REAL,finished REAL,reason TEXT)""")
        db.execute(
            """INSERT INTO provider_requests(id,pool,endpoint,batch,owner,state,tokens,created,granted)
            VALUES ('legacy','oldpool',?,'oldbatch','{}','granted',13,?,?)""",
            (FIRST, now, now),
        )
    store = core.QuotaStore(path, clock=lambda: now, gone=lambda owner: False)
    store.configure(limits(FIRST, ALIAS))
    monkeypatch.setattr(core, "process_owner", dict)
    new = store.enqueue(ALIAS, "new-key", "new", None, 2)
    assert store.poll(new)["state"] == "queued"
    assert store.poll("legacy")["tokens"] == 13
    store.finish("legacy")
    assert store.poll(new)["state"] == "granted"


@pytest.mark.parametrize("url", [FIRST + "?version=2", ALIAS + "/"])
def test_embedding_admission_never_injects_output_tokens(store, url):
    store.configure(limits(FIRST, ALIAS, tokens_per_minute=1024))
    spec = {
        "registry": str(store.path),
        "batch_id": "import",
        "endpoints": [FIRST, ALIAS],
    }
    admission = hooks.Admission(spec)
    raw = b'{"model":"fp8","input":["hello"]}'
    identity, payload = admission.prepare(url, {}, raw)
    assert payload == raw
    row = store.poll(identity)
    assert row["resource"] == "gpu" and row["tokens"] == len(raw) + 512
    assert row["state"] == "granted"


async def test_workspace_uses_same_ledger_and_only_intercepts_its_embedding_routes(
    store,
):
    paths = SimpleNamespace(
        runtime_root=store.path.parent, under=lambda *args: store.path
    )
    control = SimpleNamespace(
        paths=paths, provider_limits=core.configuration(limits(FIRST, ALIAS))
    )
    deployment = SimpleNamespace(control=control)
    reached = []

    async def respond(request):
        reached.append(str(request.url))
        return httpx.Response(200, json={})

    previous = httpx.AsyncClient._send_single_request
    with wiring.workspace_embedding_admission(deployment, "default"):
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            for url in [FIRST, "http://gpu.invalid/v1/chat/completions", OTHER]:
                assert (
                    await client.post(url, json={"model": "m", "input": ["x"]})
                ).status_code == 200
    assert len(reached) == 3
    assert httpx.AsyncClient._send_single_request == previous
    with store.database() as db:
        rows = db.execute(
            "SELECT resource,state,batch FROM provider_requests"
        ).fetchall()
        assert [tuple(row) for row in rows] == [
            ("gpu", "finished", "workspace:default")
        ]


def test_physical_capacity_across_independent_http_processes(tmp_path):
    entered, release = threading.Event(), threading.Event()
    active = peak = 0
    lock = threading.Lock()

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            entered.set()
            try:
                release.wait(timeout=20)
                self.send_response(200)
                self.end_headers()
            finally:
                with lock:
                    active -= 1

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Receiver)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    urls = [
        f"http://127.0.0.1:{port}/v1/embedding",
        f"http://localhost:{port}/v1/embeddings",
    ]
    store = core.QuotaStore(tmp_path / "quota.sqlite3")
    store.configure(limits(*urls))
    children = []
    child = """
import asyncio, os, sys
from functools import partial
sys.path.insert(0, sys.argv[1])
import core, hooks, httpx
if os.name == 'nt':
    core.process_owner = lambda: {'pid': os.getpid()}
    hooks.QuotaStore = partial(core.QuotaStore, gone=lambda owner: False)
path, batch, url = sys.argv[2:]
hooks.install_httpx({'registry': path, 'batch_id': batch, 'endpoints': [url]})
async def send():
    async with httpx.AsyncClient(trust_env=False) as client:
        response = await client.post(url, json={'model': batch, 'input': ['x']}, headers={'api-key': batch}, timeout=20)
        response.raise_for_status()
asyncio.run(send())
"""
    try:
        for index, url in enumerate(urls):
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        child,
                        str(Path(core.__file__).parent),
                        str(store.path),
                        f"batch-{index}",
                        url,
                    ]
                )
            )
            assert entered.wait(15)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            with store.database() as db:
                states = dict(
                    db.execute(
                        "SELECT state,COUNT(*) FROM provider_requests GROUP BY state"
                    )
                )
            if states == {"granted": 1, "queued": 1}:
                break
            time.sleep(0.02)
        assert states == {"granted": 1, "queued": 1}
        release.set()
        assert [child.wait(timeout=15) for child in children] == [0, 0]
        assert peak == 1
        with store.database() as db:
            assert (
                db.execute(
                    "SELECT COUNT(*) FROM provider_requests WHERE state='finished'"
                ).fetchone()[0]
                == 2
            )
    finally:
        release.set()
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
        server.shutdown()
        server.server_close()
        thread.join()
