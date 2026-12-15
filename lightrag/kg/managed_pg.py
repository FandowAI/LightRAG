"""Single-worker PostgreSQL row storage for managed Neo4j/Milvus workspaces.

The workspace marker binds the database import to one batch. There is no
implicit creation or fallback to the pre-migration JSON files on startup.
"""

import asyncio
import copy
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from lightrag.base import (
    BaseKVStorage,
    DocStatusStorage,
    DocStatus,
    DocProcessingStatus,
    CURSOR_START,
    CURSOR_END,
    CursorAfter,
    normalize_kv_create_time,
    SourceConflictRepairResult,
)
from lightrag.exceptions import SourceConflictRepairCASError, StorageRecordNotFoundError
from lightrag.kg.json_doc_status_impl import JsonDocStatusStorage
from lightrag.utils import get_pinyin_sort_key, validate_workspace

NAMESPACES = (
    "doc_status",
    "full_docs",
    "text_chunks",
    "full_entities",
    "full_relations",
    "entity_chunks",
    "relation_chunks",
)

# Keep raw JSON text: PostgreSQL jsonb cannot store an escaped NUL in a transcript.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS lr_imports (
    owner text PRIMARY KEY, batch text NOT NULL, workspace text NOT NULL,
    UNIQUE(batch,workspace)
);
CREATE TABLE IF NOT EXISTS lr_rows (
    owner text NOT NULL REFERENCES lr_imports(owner), ns text NOT NULL,
    id text COLLATE "C" NOT NULL, payload text NOT NULL,
    status text, created text COLLATE "C", basename text, content_hash text,
    updated text COLLATE "C", track text, file_sort text COLLATE "C", visible boolean,
    PRIMARY KEY(owner,ns,id)
);
CREATE INDEX IF NOT EXISTS lr_source ON lr_rows(owner,basename) WHERE ns='doc_status';
CREATE INDEX IF NOT EXISTS lr_content ON lr_rows(owner,content_hash) WHERE ns='doc_status';
CREATE INDEX IF NOT EXISTS lr_schedule ON lr_rows(owner,status,created,id) WHERE ns='doc_status';
CREATE INDEX IF NOT EXISTS lr_scan ON lr_rows(owner,created,id) WHERE ns='doc_status';
CREATE INDEX IF NOT EXISTS lr_track ON lr_rows(owner,track) WHERE ns='doc_status';
CREATE INDEX IF NOT EXISTS lr_display ON lr_rows(owner,updated,id) WHERE ns='doc_status' AND visible;
"""
_PUT = """INSERT INTO lr_rows VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
ON CONFLICT(owner,ns,id) DO UPDATE SET payload=excluded.payload,
status=excluded.status,created=excluded.created,basename=excluded.basename,
content_hash=excluded.content_hash,updated=excluded.updated,track=excluded.track,
file_sort=excluded.file_sort,visible=excluded.visible"""


def _record(owner, ns, key, row):
    if not isinstance(row, dict) or not key:
        raise ValueError(f"Malformed managed row in {ns}")
    payload = json.dumps(
        row, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    if ns != "doc_status":
        return (owner, ns, key, payload) + (None,) * 8
    status = DocStatus(row["status"]).value
    created, _ = JsonDocStatusStorage._row_sort_key(key, row)
    try:
        DocProcessingStatus.from_stored(
            JsonDocStatusStorage._normalize_status_row(dict(row))
        )
        visible = True
    except (KeyError, TypeError):
        # Retain incomplete legacy records for strict reads and recovery, but
        # exclude them from both the relaxed display page and its count.
        visible = False
    return (
        owner,
        ns,
        key,
        payload,
        status,
        created,
        row.get("file_path"),
        row.get("content_hash"),
        row.get("updated_at") or "",
        row.get("track_id"),
        get_pinyin_sort_key(row.get("file_path") or "no-file-path"),
        visible,
    )


def _dsn(path):
    path = Path(path)
    if not path.is_absolute() or path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("Expected a private, absolute PostgreSQL credential file")
    return path.read_text().strip()


async def migrate(directory: Path, batch: str, credentials: str):
    """Import all seven frozen files atomically. Caller holds the writer fence."""
    import asyncpg

    marker = directory / "managed-pg.json"
    if marker.exists():
        raise FileExistsError(marker)
    owner = uuid.uuid4().hex
    counts = {}
    conn = await asyncpg.connect(_dsn(credentials))
    try:
        async with conn.transaction():
            # Concurrent first imports can otherwise race in pg_type even with
            # CREATE TABLE IF NOT EXISTS. Never lock during regular ingestion.
            await conn.execute("SELECT pg_advisory_xact_lock(9621, 14701)")
            await conn.execute(_SCHEMA)
            await conn.execute(
                "INSERT INTO lr_imports VALUES($1,$2,$3)", owner, batch, directory.name
            )
            for ns in NAMESPACES:
                data = json.loads((directory / f"kv_store_{ns}.json").read_bytes())
                if not isinstance(data, dict):
                    raise ValueError(f"Malformed namespace {ns}")
                await conn.copy_records_to_table(
                    "lr_rows",
                    records=(_record(owner, ns, key, row) for key, row in data.items()),
                )
                counts[ns] = len(data)
                async for key, raw in conn.cursor(
                    "SELECT id,payload FROM lr_rows WHERE owner=$1 AND ns=$2", owner, ns
                ):
                    if data.pop(key) != json.loads(raw):
                        raise ValueError(f"Import mismatch in {ns}")
                if data:
                    raise ValueError(f"Incomplete import in {ns}")
    finally:
        await conn.close()
    # A crash before this point leaves an unreferenced database import, never
    # a partial namespace. A duplicate batch import fails closed.
    tmp = marker.with_suffix(".pending")
    with tmp.open("x") as out:
        json.dump(
            dict(
                batch=batch,
                workspace=directory.name,
                owner=owner,
                credentials=credentials,
            ),
            out,
        )
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(marker)
    from lightrag.batch_control.writer_claim import sync_directory

    sync_directory(directory)
    return counts


async def migrate_owned(directory: Path, batch: str, credentials: str):
    """Fence the batch manager and acquire the same ownership claim as a worker."""
    import fcntl
    from lightrag.batch_control.writer_claim import (
        WorkspaceClaim,
        managed_owner,
        read_json,
    )

    if directory != directory.resolve() or not directory.is_dir():
        raise ValueError("Expected canonical workspace directory")
    recorded = read_json(directory / ".batch-owner.json")
    owner = managed_owner(batch, recorded["registry"])
    if owner != recorded:
        raise ValueError("Workspace owner mismatch")
    locks = Path(owner["registry"]).parent / "locks"
    locks.mkdir(exist_ok=True, mode=0o700)
    lock = os.open(
        locks / (batch + ".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with WorkspaceClaim(
            directory.parent, directory.name, owner=owner, publish=False
        ):
            return await migrate(directory, batch, credentials)
    finally:
        os.close(lock)


@dataclass
class ManagedPGKVStorage(BaseKVStorage):
    supports_strict_point_reads = True

    def __post_init__(self):
        validate_workspace(self.workspace)
        self.pool = None
        self._write_lock = asyncio.Lock()

    async def initialize(self):
        import asyncpg

        if self.pool is not None:
            return
        directory = Path(self.global_config["working_dir"]) / self.workspace
        config = json.loads((directory / "managed-pg.json").read_bytes())
        batch = os.environ["LIGHTRAG_MANAGED_BATCH_ID"]
        if (
            config["batch"] != batch
            or config["workspace"] != self.workspace
            or self.namespace not in NAMESPACES
        ):
            raise ValueError("Invalid PostgreSQL workspace binding")
        self.owner = config["owner"]
        pool = await asyncpg.create_pool(
            _dsn(config["credentials"]), min_size=1, max_size=3, command_timeout=90
        )
        try:
            if not await pool.fetchval(
                "SELECT 1 FROM lr_imports WHERE owner=$1 AND batch=$2 AND workspace=$3",
                self.owner,
                batch,
                self.workspace,
            ):
                raise RuntimeError("Missing PostgreSQL import")
        except BaseException:
            await pool.close()
            raise
        self.pool = pool

    async def finalize(self):
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    async def index_done_callback(self):
        """All mutations commit before returning."""

    async def snapshot_rows(self):
        rows = await self.pool.fetch(
            "SELECT id,payload FROM lr_rows WHERE owner=$1 AND ns=$2",
            self.owner,
            self.namespace,
        )
        return {k: json.loads(raw) for k, raw in rows}

    async def _fetch(self, ids, connection=None):
        if not ids:
            return {}
        rows = await (connection or self.pool).fetch(
            "SELECT id,payload FROM lr_rows WHERE owner=$1 AND ns=$2 AND id=ANY($3::text[])",
            self.owner,
            self.namespace,
            list(ids),
        )
        return {k: json.loads(raw) for k, raw in rows}

    async def get_by_ids(self, ids):
        data = await self._fetch(ids)
        if self.namespace != "doc_status":
            for k, row in data.items():
                row.setdefault("create_time", 0)
                row.setdefault("update_time", 0)
                row["_id"] = k
        return [copy.deepcopy(data.get(key)) for key in ids]

    async def get_by_id(self, id):
        return (await self.get_by_ids([id]))[0]

    async def get_by_id_strict(self, id):
        return await self.get_by_id(id)

    async def filter_keys(self, keys):
        existing = await self.pool.fetch(
            "SELECT id FROM lr_rows WHERE owner=$1 AND ns=$2 AND id=ANY($3::text[])",
            self.owner,
            self.namespace,
            list(keys),
        )
        return set(keys).difference(row[0] for row in existing)

    async def _put(self, conn, rows):
        await conn.executemany(
            _PUT, [_record(self.owner, self.namespace, k, v) for k, v in rows.items()]
        )

    async def upsert(self, data):
        if not data:
            return
        async with self._write_lock, self.pool.acquire() as conn, conn.transaction():
            if self.namespace == "doc_status":
                for row in data.values():
                    row.setdefault("chunks_list", [])
            else:
                previous = await self._fetch(data, conn)
                now = int(time.time())
                for k, row in data.items():
                    if self.namespace == "text_chunks":
                        row.setdefault("llm_cache_list", [])
                    created = (
                        normalize_kv_create_time(previous[k].get("create_time"))
                        if k in previous
                        else now
                    )
                    row.update(_id=k, create_time=created, update_time=now)
            await self._put(conn, data)

    async def delete(self, ids):
        async with self._write_lock:
            await self.pool.execute(
                "DELETE FROM lr_rows WHERE owner=$1 AND ns=$2 AND id=ANY($3::text[])",
                self.owner,
                self.namespace,
                list(ids),
            )

    async def drop(self):
        async with self._write_lock:
            await self.pool.execute(
                "DELETE FROM lr_rows WHERE owner=$1 AND ns=$2",
                self.owner,
                self.namespace,
            )
        return {"status": "success", "message": "data dropped"}

    async def is_empty(self):
        return not await self.pool.fetchval(
            "SELECT 1 FROM lr_rows WHERE owner=$1 AND ns=$2 LIMIT 1",
            self.owner,
            self.namespace,
        )


class ManagedPGDocStatusStorage(ManagedPGKVStorage, DocStatusStorage):
    """Use the canonical read projections over isolated SQL result sets."""

    def __post_init__(self):
        super().__post_init__()
        self._projection = JsonDocStatusStorage(
            namespace=self.namespace,
            workspace=self.workspace,
            global_config=self.global_config,
            embedding_func=None,
        )

    def _view(self, data):
        view = copy.copy(self._projection)
        view._storage_lock = asyncio.Lock()
        view._data = data
        return view

    async def _select(self, condition, *params, connection=None):
        rows = await (connection or self.pool).fetch(
            "SELECT id,payload FROM lr_rows WHERE owner=$1 AND ns='doc_status' AND "
            + condition,
            self.owner,
            *params,
        )
        return self._view({k: json.loads(raw) for k, raw in rows})

    async def get_status_counts(self):
        counts = {s.value: 0 for s in DocStatus}
        counts.update(
            await self.pool.fetch(
                "SELECT status,count(*) FROM lr_rows WHERE owner=$1 AND ns='doc_status' GROUP BY status",
                self.owner,
            )
        )
        return counts

    async def get_all_status_counts(self):
        counts = await self.get_status_counts()
        return {**counts, "all": sum(counts.values())}

    async def get_docs_by_statuses(self, statuses, strict=False):
        view = await self._select("status=ANY($2::text[])", [s.value for s in statuses])
        return await view.get_docs_by_statuses(statuses, strict=strict)

    async def get_docs_by_statuses_page(
        self, statuses, *, limit, position=CURSOR_START, strict=False
    ):
        if limit <= 0 or not statuses or position is CURSOR_END:
            view = self._view({})
        else:
            last = (
                self._projection._decode_cursor(position.opaque)
                if isinstance(position, CursorAfter)
                else ("", "")
            )
            view = await self._select(
                "status=ANY($2::text[]) AND (created,id)>($3,$4) ORDER BY created,id LIMIT $5",
                [s.value for s in statuses],
                *last,
                limit,
            )
        return await view.get_docs_by_statuses_page(
            statuses, limit=limit, position=position, strict=strict
        )

    async def count_docs_by_statuses(self, statuses, *, strict=True):
        return await self.pool.fetchval(
            "SELECT count(*) FROM lr_rows WHERE owner=$1 AND ns='doc_status' AND status=ANY($2::text[])",
            self.owner,
            [s.value for s in statuses],
        )

    async def get_docs_by_track_id(self, track_id):
        view = await self._select("track=$2", track_id)
        return await view.get_docs_by_track_id(track_id)

    async def get_docs_paginated(
        self,
        status_filter=None,
        status_filters=None,
        page=1,
        page_size=50,
        sort_field="updated_at",
        sort_direction="desc",
    ):
        values = self.resolve_status_filter_values(status_filter, status_filters)
        page_size = min(200, max(10, page_size))
        column = {"created_at": "created", "id": "id", "file_path": "file_sort"}.get(
            sort_field, "updated"
        )
        order = "ASC" if sort_direction.lower() == "asc" else "DESC"
        where = "owner=$1 AND ns='doc_status' AND visible AND ($2::text[] IS NULL OR status=ANY($2))"
        args = (self.owner, list(values) if values else None)
        async with (
            self.pool.acquire() as conn,
            conn.transaction(isolation="repeatable_read", readonly=True),
        ):
            count = await conn.fetchval(
                "SELECT count(*) FROM lr_rows WHERE " + where, *args
            )
            rows = await conn.fetch(
                f"SELECT id,payload FROM lr_rows WHERE {where} ORDER BY {column} {order}, id {order} LIMIT $3 OFFSET $4",
                *args,
                page_size,
                (max(1, page) - 1) * page_size,
            )
        return [
            (key, self._projection._doc_processing_status_from_row(json.loads(raw)))
            for key, raw in rows
        ], count

    async def get_docs_by_ids(self, doc_ids, **kwargs):
        return await self._view(await self._fetch(doc_ids)).get_docs_by_ids(
            doc_ids, **kwargs
        )

    async def get_full_docs_by_ids(self, doc_ids, **kwargs):
        return await self._view(await self._fetch(doc_ids)).get_full_docs_by_ids(
            doc_ids, **kwargs
        )

    async def get_doc_by_file_path(self, file_path):
        view = await self._select("basename=$2", file_path)
        return await view.get_doc_by_file_path(file_path)

    async def get_doc_by_file_basename(self, basename):
        view = await self._select("basename=$2", basename)
        return await view.get_doc_by_file_basename(basename)

    async def get_doc_by_content_hash(self, content_hash, *, exclude_doc_id=None):
        view = await self._select("content_hash=$2", content_hash)
        return await view.get_doc_by_content_hash(
            content_hash, exclude_doc_id=exclude_doc_id
        )

    async def resolve_doc_source_strict(self, canonical_source_key):
        view = await self._select("basename=$2", canonical_source_key)
        return await view.resolve_doc_source_strict(canonical_source_key)

    async def list_source_conflicts_page(self, **kwargs):
        view = await self._select(
            "basename IN (SELECT basename FROM lr_rows WHERE owner=$1 AND ns='doc_status' GROUP BY basename HAVING count(*)>1)"
        )
        return await view.list_source_conflicts_page(**kwargs)

    async def update_doc_status_fields(self, doc_id, fields, *, missing_ok=False):
        if "created_at" in fields:
            raise ValueError("Immutable created_at")
        async with self._write_lock, self.pool.acquire() as conn, conn.transaction():
            data = await self._fetch([doc_id], conn)
            if doc_id not in data:
                if missing_ok:
                    return
                raise StorageRecordNotFoundError(doc_id)
            data[doc_id].update(fields)
            await self._put(conn, data)

    async def repair_source_conflict(
        self,
        canonical_source_key,
        *,
        primary_doc_id,
        expected_candidate_count,
        expected_candidate_fingerprint,
        dry_run=True,
    ):
        async with self._write_lock, self.pool.acquire() as conn, conn.transaction():
            view = await self._select(
                "basename=$2 FOR UPDATE", canonical_source_key, connection=conn
            )
            preview = await view.repair_source_conflict(
                canonical_source_key,
                primary_doc_id=primary_doc_id,
                expected_candidate_count=expected_candidate_count,
                expected_candidate_fingerprint=expected_candidate_fingerprint,
                dry_run=True,
            )
            if dry_run:
                return preview
            if (
                preview.fingerprint != expected_candidate_fingerprint
                or preview.candidate_count != expected_candidate_count
            ):
                raise SourceConflictRepairCASError("Source candidates changed")
            updates = {}
            for key in view._primary_candidates_locked(canonical_source_key):
                if key != primary_doc_id:
                    row = view._data[key]
                    row["metadata"] = {
                        **(row.get("metadata") or {}),
                        "is_duplicate": True,
                        "original_doc_id": primary_doc_id,
                    }
                    updates[key] = row
            await self._put(conn, updates)
            return SourceConflictRepairResult(**{**vars(preview), "committed": True})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Migrate an offline managed workspace to PostgreSQL"
    )
    parser.add_argument("--workspace-directory", type=Path, required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument(
        "--credentials", required=True, help="Absolute path to a private DSN file"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            asyncio.run(
                migrate_owned(args.workspace_directory, args.batch, args.credentials)
            )
        )
    )
