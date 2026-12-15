"""Incremental LLM cache for one managed writer. See PurgeRecoveryContract.md."""

import asyncio
import json
import sqlite3
import time
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from lightrag.base import BaseKVStorage, normalize_kv_create_time
from lightrag.utils import commit_in_storage_io, logger, parse_cache_key


def initialize_cache(path: Path, source: Path) -> int:
    """Import a flat legacy cache once. Publish the migration marker atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            rows = json.loads(source.read_bytes()) if source.exists() else {}
            if not isinstance(rows, dict) or any(
                not isinstance(row, dict)
                or (
                    ":" not in key
                    and row
                    and all(isinstance(v, dict) for v in row.values())
                )
                for key, row in rows.items()
            ):
                raise ValueError("Expected a flat LLM cache")
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "CREATE TABLE cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                db.executemany(
                    "INSERT INTO cache VALUES (?,?)",
                    (
                        (
                            key,
                            json.dumps(row, ensure_ascii=False, separators=(",", ":")),
                        )
                        for key, row in rows.items()
                    ),
                )
                if db.execute("SELECT count(*) FROM cache").fetchone()[0] != len(rows):
                    raise RuntimeError("Incomplete LLM cache import")
                db.execute("PRAGMA user_version=1")
        elif version != 1:
            raise ValueError("Unsupported LLM cache schema")
        return db.execute("SELECT count(*) FROM cache").fetchone()[0]


@dataclass
class SQLiteLLMCache(BaseKVStorage):
    """Keep read-your-writes in memory until the existing chunk → cache barrier."""

    def __post_init__(self):
        self.directory = (
            Path(self.global_config["working_dir"]).resolve() / self.workspace
        )
        self.path = self.directory / "llm_response_cache.sqlite3"
        self._lock = asyncio.Lock()
        self._pending = {}
        self._deletes = set()

    async def initialize(self):
        count = await asyncio.to_thread(
            initialize_cache,
            self.path,
            self.directory / "kv_store_llm_response_cache.json",
        )
        logger.info(
            "SQLite WAL LLM cache ready workspace=%s rows=%d", self.workspace, count
        )

    def _read(self, ids):
        with closing(
            sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=30)
        ) as db:
            found = {}
            for i in range(0, len(ids), 500):
                batch = ids[i : i + 500]
                marks = ",".join("?" for _ in batch)
                for key, value in db.execute(
                    f"SELECT key,value FROM cache WHERE key IN ({marks})", batch
                ):
                    row = json.loads(value)
                    row.setdefault("create_time", 0)
                    row.setdefault("update_time", 0)
                    row["_id"] = key
                    found[key] = row
            return found

    async def _visible(self, ids):
        missing = list(set(ids) - self._pending.keys() - self._deletes)
        found = await asyncio.to_thread(self._read, missing) if missing else {}
        found.update({k: self._pending[k] for k in ids if k in self._pending})
        return found

    async def get_by_ids(self, ids):
        async with self._lock:
            rows = await self._visible(ids)
            return [deepcopy(rows.get(k)) for k in ids]

    async def get_by_id(self, id):
        return (await self.get_by_ids([id]))[0]

    async def filter_keys(self, keys):
        async with self._lock:
            return set(keys) - (await self._visible(keys)).keys()

    async def upsert(self, data):
        async with self._lock:
            existing = await self._visible(data)
            now = int(time.time())
            for key, row in data.items():
                created = (
                    normalize_kv_create_time(existing[key].get("create_time"))
                    if key in existing
                    else now
                )
                self._pending[key] = dict(
                    deepcopy(row), create_time=created, update_time=now, _id=key
                )

    async def delete(self, ids):
        async with self._lock:
            for key in ids:
                self._pending.pop(key, None)
                self._deletes.add(key)

    async def drop_pending_upserts(self, *, cache_types=None):
        async with self._lock:
            keys = [
                k
                for k in self._pending
                if cache_types is None
                or ((parts := parse_cache_key(k)) and parts[1] in cache_types)
            ]
            for key in keys:
                del self._pending[key]
            return len(keys)

    async def has_pending_index_ops(self):
        async with self._lock:
            return bool(self._pending)

    def _write(self, clear):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            if clear:
                db.execute("DELETE FROM cache")
                return
            db.executemany(
                "DELETE FROM cache WHERE key=?", ((k,) for k in self._deletes)
            )
            db.executemany(
                "INSERT OR REPLACE INTO cache VALUES (?,?)",
                (
                    (k, json.dumps(v, ensure_ascii=False, separators=(",", ":")))
                    for k, v in self._pending.items()
                ),
            )

    async def _committed(self):
        self._pending.clear()
        self._deletes.clear()

    async def index_done_callback(self):
        async with self._lock:
            if self._pending or self._deletes:
                await commit_in_storage_io(lambda: self._write(False), self._committed)

    async def drop(self):
        async with self._lock:
            await commit_in_storage_io(lambda: self._write(True), self._committed)
        return {"status": "success", "message": "Cleared LLM cache"}

    async def is_empty(self):
        def empty():
            with closing(sqlite3.connect(self.path)) as db:
                return not any(
                    k not in self._deletes
                    for (k,) in db.execute("SELECT key FROM cache")
                )

        async with self._lock:
            return not self._pending and await asyncio.to_thread(empty)

    async def finalize(self):
        await self.index_done_callback()
