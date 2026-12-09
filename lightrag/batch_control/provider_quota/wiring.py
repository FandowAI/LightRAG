"""Compile server-owned provider routes and the portable workflow launcher."""

import asyncio
import os
from contextlib import contextmanager
from pathlib import Path

from .core import MAINTENANCE_INTERVAL_SECONDS, QuotaStore, endpoint


def registry_path(paths):
    return paths.under(paths.runtime_root, "batch-control", "provider-quota.sqlite3")


async def maintain_providers(store, stop, interval=MAINTENANCE_INTERVAL_SECONDS):
    """The startup sweep has finished; service the ledger until shutdown."""
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
            return
        except asyncio.TimeoutError:
            pass
        try:
            await asyncio.to_thread(store.maintain)
        except Exception:  # noqa: BLE001 - one bad sweep must not stop the coordinator
            from lightrag.utils import logger

            logger.exception("Provider admission maintenance failed; will retry next interval")


def ensure(control):
    import fcntl

    store = QuotaStore(registry_path(control.paths))
    store.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(
        store.path.with_suffix(".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if not store.path.exists():
            store.configure(control.provider_limits)
        else:
            with store.database() as db:
                legacy = not any(
                    row["name"] == "resource"
                    for row in db.execute("PRAGMA table_info(provider_requests)")
                )
            if legacy:
                store.configure()
        store.ready()
    finally:
        os.close(descriptor)
    return store


def runtime_spec(control, batch, urls):
    ensure(control)
    return {
        "registry": str(registry_path(control.paths)),
        "batch_id": batch,
        "endpoints": sorted({endpoint(url) for url in urls}),
    }


@contextmanager
def workspace_embedding_admission(deployment, workspace):
    """Share the device with managed workers during ordinary workspace requests."""
    resources = deployment.control.provider_limits.get("embedding_resources", {})
    if not resources:
        yield
        return
    import httpx

    from .hooks import install_httpx

    path = registry_path(deployment.control.paths)
    QuotaStore(path).configure(deployment.control.provider_limits)
    spec = {
        "registry": str(path),
        "batch_id": "workspace:" + (workspace or "default"),
        "endpoints": sorted(
            {url for config in resources.values() for url in config["endpoints"]}
        ),
        "embedding_only": True,
    }
    previous = httpx.AsyncClient._send_single_request
    install_httpx(spec)
    try:
        yield
    finally:
        httpx.AsyncClient._send_single_request = previous


def workflow_launcher(paths, batch, task, recipe, directory):
    from ..runtime_process import atomic_json

    if not recipe.get("models"):
        return None
    spec = {
        "registry": str(registry_path(paths)),
        "batch_id": batch,
        "task_id": task,
        "endpoints": sorted(
            {endpoint(value["api_url"]) for value in recipe["models"].values()}
        ),
    }
    target = directory / "provider-admission.json"
    atomic_json(target, spec)
    return [str(Path(__file__).with_name("bootstrap.py")), "--spec", str(target), "--"]


def business_workflow_launcher(recipe, directory, job_id):
    """Freeze quota routing for the original batch-owned distillation endpoint."""
    from ..runtime_process import atomic_json

    registry = Path(os.environ["LIGHTRAG_BATCH_REGISTRY"])
    atomic_json(
        directory / "provider-admission.json",
        {
            "registry": str(registry.with_name("provider-quota.sqlite3")),
            "batch_id": os.environ["LIGHTRAG_MANAGED_BATCH_ID"],
            "task_id": job_id,
            "endpoints": sorted(
                {endpoint(value["api_url"]) for value in recipe["models"].values()}
            ),
        },
    )
