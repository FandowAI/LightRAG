"""Reconcile a pinned managed Qwen workspace's derived Milvus publication index."""

import argparse
import asyncio
import fcntl
import json
import os
import sqlite3
from contextlib import closing, contextmanager, nullcontext
from functools import partial
from pathlib import Path
import sys
import time


def read(path):
    return json.loads(path.read_text())


@contextmanager
def sqlite_snapshot(path):
    with closing(
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        yield db


def inventory(client, name):
    iterator = client.query_iterator(
        collection_name=name,
        batch_size=4096,
        output_fields=["id"],
        consistency_level="Strong",
    )
    try:
        while rows := iterator.next():
            yield from (r["id"] for r in rows)
    finally:
        iterator.close()


async def run(options):
    spec = read(options.spec)
    root = options.spec.parent.parent
    startup = spec["startup"]
    env = startup["environment"]
    batch = spec["data_batch_id"]
    os.environ.update({k: v for k, v in env.items() if k.startswith("EMBEDDING_")})
    os.environ["LIGHTRAG_MANAGED_BATCH_ID"] = batch
    from dotenv import dotenv_values
    from pymilvus import MilvusClient
    from tokenizers import Tokenizer
    from lightrag.batch_control.runtime_worker import (
        cache_settings,
        embedding_reference,
    )
    from lightrag.batch_control.provider_quota.hooks import install_httpx
    from lightrag.batch_control.embedding_pool import create_embedding_pool
    from lightrag.conflict_governance.lifecycle import ledger_path
    from lightrag.conflict_governance.store import GovernanceStore
    from lightrag.conflict_governance.publication_search import (
        vector_delta,
        vector_parts,
        write_vectors,
    )
    from lightrag.api.config import initialize_config
    from lightrag.api.lightrag_server import create_embedding_function_from_args

    from lightrag.conflict_governance.vector_retrieval import native_binding

    settings = cache_settings(spec)
    route = startup.get("embedding_replica")
    native = native_binding(spec) if not settings and not route else None
    if native:
        settings = dict(revision=native[0], space=native[1], timeout=120)
        reference = None
    else:
        reference = embedding_reference(spec, settings)
    admission = startup["provider_admission"]
    args = initialize_config(force=True)
    if not (
        (
            native
            or (
                reference
                and route == settings["embedding_replica"]
                and route["truncate_prompt_tokens"] == 1024
            )
        )
        and admission["batch_id"] == batch
        and args.embedding_model == env["EMBEDDING_MODEL"]
        and args.embedding_dim == int(env["EMBEDDING_DIM"])
        and (
            native
            or (
                args.embedding_model == "Qwen3-VL-Embedding-8B"
                and args.embedding_dim == 4096
            )
        )
        and args.embedding_binding_host == env["EMBEDDING_BINDING_HOST"]
    ):
        raise ValueError("Unexpected managed embedding configuration")
    install_httpx(
        dict(
            admission,
            task_id="rewrite-vector-sync",
            endpoints=[args.embedding_binding_host] + ([route["url"]] if route else []),
        )
    )
    args.embedding_binding_api_key = (
        "local-embedding"
        if env.get("EMBEDDING_OPENAI_ENDPOINT")
        else dotenv_values(options.credentials, interpolate=False)[
            "EMBEDDING_BINDING_API_KEY"
        ]
    )
    args.embedding_timeout = settings["timeout"]
    args.embedding_func_max_async = route["max_async"] + 2 if route else 1
    embed = create_embedding_function_from_args(args)
    monitor = nullcontext()
    if route:
        pool = create_embedding_pool(embed, args, route)
        pool.servers[1].limit = min(2, route["max_async"])
        await pool.verify(replica_reference=reference)
        monitor = pool.monitor()
    tokenizer = Tokenizer.from_file(
        (route or {}).get("qwen_gguf_tokenizer")
        or (
            "/data/Qwen3-Embedding-0.6B/tokenizer.json"
            if args.embedding_dim == 1024
            else "/data/Qwen3-VL-Embedding-8B/tokenizer.json"
        )
    )
    path = ledger_path(env["WORKING_DIR"], spec["workspace"])
    pin = path.with_suffix(".vectors.json")
    marker = path.with_suffix(".pg.json")
    binding = read(marker) if marker.exists() else None
    if binding is not None:
        store = GovernanceStore(path)
        snapshot = store._db
        schema = store.postgres.schema
    else:
        if settings.get("pg_governance") or not path.is_file() or path.is_symlink():
            raise ValueError("Missing pinned governance ledger")
        inode = path.stat().st_ino
        snapshot = partial(sqlite_snapshot, path)
        schema = "sqlite_" + path.stem
    client = MilvusClient(uri=env["MILVUS_URI"], db_name=env["MILVUS_DB_NAME"])
    chunks = read(options.spec.parent / "health.json")["collections"]["chunks"]
    chunk_id = client.describe_collection(chunks)["collection_id"]
    name = f"rewritten_chunks_v1_{schema}_{chunk_id}"

    def fence():
        current = read(marker) if marker.exists() else None
        cache_path = root / "embedding-cache.json"
        changed = cache_path.exists() if native else read(cache_path) != settings
        if (
            current != binding
            or changed
            or (binding is None and path.stat().st_ino != inode)
        ):
            raise RuntimeError("Workspace changed")

    fence()
    if not client.has_collection(name):
        client.create_collection(
            collection_name=name,
            dimension=args.embedding_dim,
            id_type="string",
            max_length=100,
            metric_type="COSINE",
            consistency_level="Strong",
        )
    info = client.describe_collection(name)
    ident = dict(
        collection=name,
        collection_id=info["collection_id"],
        chunks=chunks,
        chunk_id=chunk_id,
        schema=schema,
        batch=batch,
        space=settings["space"],
        revision=settings["revision"],
    )
    if pin.exists() and read(pin)["index"] != ident:
        raise ValueError("Existing vector pin mismatch")
    client.load_collection(name)
    print("Verified", name, flush=True)

    def status(missing, active):
        temp = pin.with_suffix(".tmp")
        temp.write_text(
            json.dumps(
                dict(index=ident, active=active, missing=missing, updated=time.time())
            )
        )
        temp.replace(pin)

    async with monitor:
        while True:
            fence()
            with snapshot() as db:
                active = {
                    tuple(r)
                    for r in db.execute(
                        "SELECT topic_id,revision FROM history_publications WHERE valid=1"
                    )
                }
            missing, obsolete = vector_delta(active, inventory(client, name))
            print(
                "Active",
                len(active),
                "missing",
                len(missing),
                "obsolete",
                len(obsolete),
                flush=True,
            )
            status(len(missing), len(active))
            for i in range(0, len(obsolete), 500):
                fence()
                client.delete(collection_name=name, ids=obsolete[i : i + 500])
            todo = sorted(missing)
            for i in range(0, len(todo), 512):
                fence()
                ids = [t for t, _ in todo[i : i + 512]]
                with snapshot() as db:
                    rows = db.execute(
                        """SELECT p.topic_id,p.revision,p.report,t.title
                        FROM history_publications p JOIN history_topics t ON t.id=p.topic_id
                        WHERE p.valid=1 AND p.topic_id IN (SELECT value FROM json_each(?))""",
                        (json.dumps(ids),),
                    ).fetchall()
                parts = [part for row in rows for part in vector_parts(row, tokenizer)]
                for j in range(0, len(parts), 16 * options.concurrency):
                    fence()
                    async with asyncio.TaskGroup() as tasks:
                        for k in range(
                            j, min(j + 16 * options.concurrency, len(parts)), 16
                        ):
                            tasks.create_task(
                                write_vectors(
                                    client,
                                    name,
                                    parts[k : k + 16],
                                    embed,
                                    args.embedding_dim,
                                )
                            )
                print("Synced", min(i + 512, len(todo)), "of", len(todo), flush=True)
                status(max(0, len(todo) - i - 512), len(active))
            if len(todo) > 512:
                continue
            await asyncio.sleep(120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, choices=range(1, 5), default=2)
    options = parser.parse_args()
    sys.argv = sys.argv[:1]
    os.umask(0o077)
    with (options.spec.parent.parent / "rewrite-vector-sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(options))
