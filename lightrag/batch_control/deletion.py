"""Destructive cleanup for one stopped managed batch."""

from __future__ import annotations

import os
import shutil
import sqlite3
import time

from .paths import milvus_workspace_name


def _delete_graph(workspace: str) -> int:
    from neo4j import GraphDatabase

    with GraphDatabase.driver(
        os.environ["NEO4J_URI"],
        auth=(os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"]),
    ) as driver:
        driver.verify_connectivity()
        with driver.session(
            database=os.environ.get("NEO4J_DATABASE", "neo4j")
        ) as session:
            record = session.run(
                f"MATCH (n:`{workspace}`) DETACH DELETE n RETURN count(n) AS deleted"
            ).single()
            return int(record["deleted"])


def _delete_vectors(workspace: str) -> int:
    from pymilvus import connections, utility

    connections.connect(
        alias="batch-delete",
        uri=os.environ.get("MILVUS_URI", "http://127.0.0.1:19530"),
        db_name=os.environ.get("MILVUS_DB_NAME", "default"),
    )
    try:
        collections = [
            name
            for name in utility.list_collections(using="batch-delete")
            if any(
                name.startswith(workspace + suffix)
                for suffix in (
                    "_entities_",
                    "_relationships_",
                    "_chunks_",
                    "_name_entities_",
                )
            )
        ]
        for name in collections:
            utility.drop_collection(name, using="batch-delete")
        return len(collections)
    finally:
        connections.disconnect("batch-delete")


def _delete_registry(paths, batch_id: str, *, now: float | None = None) -> None:
    registry = paths.registry
    with sqlite3.connect(registry) as db:
        db.execute("BEGIN IMMEDIATE")
        tables = [
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        ]
        for table in tables:
            columns = {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}
            if "batch" in columns:
                db.execute(f'DELETE FROM "{table}" WHERE batch=?', (batch_id,))
        if "batches" in tables:
            db.execute("DELETE FROM batches WHERE id=?", (batch_id,))
        db.commit()

    quota = paths.runtime_root / "batch-control" / "provider-quota.sqlite3"
    if quota.is_file():
        from .provider_quota.core import ROLLING_WINDOW_SECONDS

        cutoff = (time.time() if now is None else now) - ROLLING_WINDOW_SECONDS
        with sqlite3.connect(quota) as db:
            db.execute("BEGIN IMMEDIATE")
            tables = {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if "provider_requests" in tables:
                # Keep requests that may still be billed: active calls and any
                # terminal detail inside the rolling RPM/TPM window. They settle
                # through their own finish, then the periodic reclamation archives
                # and removes them under the normal retention policy.
                db.execute(
                    "DELETE FROM provider_requests WHERE batch=? AND state IN "
                    "('finished','cancelled','rejected','orphaned') "
                    "AND COALESCE(finished,created)<? AND (granted IS NULL OR granted<?)",
                    (batch_id, cutoff, cutoff),
                )
            if "provider_history" in tables:
                db.execute("DELETE FROM provider_history WHERE batch=?", (batch_id,))
            db.commit()


def _delete_files(paths, owner: dict) -> None:
    batch_id = owner["id"]
    namespace = owner["namespace"]
    exact = [
        paths.config_root / "batches" / batch_id,
        paths.runtime_root / "batch-control" / "locks" / f"{batch_id}.lock",
    ]
    for root in (
        paths.config_root / "business" / "prompts",
        paths.config_root / "business" / "recipes",
        paths.config_root / "business" / "workspaces",
        paths.config_root / "business" / "jobs",
        paths.runtime_root / "business-http",
        paths.runtime_root / "batch-runtime",
        paths.runtime_root / "data-workflow",
        paths.runtime_root / "rag",
    ):
        exact.append(root / namespace)
    for path in exact:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.is_file() or path.is_symlink():
            path.unlink()


def delete_batch_resources(control, owner: dict, *, now: float | None = None) -> dict:
    """Delete external stores, registry rows, and files for one stopped batch."""

    graph_nodes = _delete_graph(owner["workspace"])
    vector_collections = _delete_vectors(milvus_workspace_name(owner["workspace"]))
    _delete_registry(control.paths, owner["id"], now=now)
    _delete_files(control.paths, owner)
    return {
        "batch": owner["id"],
        "workspace": owner["workspace"],
        "graph_nodes_deleted": graph_nodes,
        "vector_collections_deleted": vector_collections,
    }
