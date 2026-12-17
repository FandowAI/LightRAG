"""Persist admission across processes; elapsed time alone never releases a writer.

See docs/design/BatchProviderAdmission.md for charges, unknown outcomes and FIFO.
This module is also loaded by the unmodified workflow's standalone launcher.
"""

import hashlib
import json
import math
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


class QuotaError(RuntimeError):
    pass


def endpoint(value):
    parsed = urlsplit(str(value))
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Provider endpoints must be credential-free HTTP URLs")
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/embeddings", "/responses"):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    host = parsed.hostname.lower()
    if ":" in host:
        host = "[" + host + "]"
    if parsed.port is not None and (parsed.scheme, parsed.port) not in {
        ("http", 80),
        ("https", 443),
    }:
        host += ":" + str(parsed.port)
    return urlunsplit((parsed.scheme.lower(), host, path, "", ""))


def is_embedding(url):
    return urlsplit(str(url)).path.rstrip("/").endswith(("/embedding", "/embeddings"))


def embedding_backend(url):
    # Preserve existing credential-pool identities, including the custom singular
    # endpoint. Only physical resource matching treats these routes as aliases.
    parsed = urlsplit(endpoint(url))
    return parsed._replace(path=parsed.path.removesuffix("/embedding")).geturl()


# The longest rolling window is 60 seconds. Reclaimed
# detail rows must never fall inside those windows, so retention is floored at
# the window width below.
ROLLING_WINDOW_SECONDS = 60.0
HISTORY_RETENTION_SECONDS = 3600.0
MAINTENANCE_BATCH_SIZE = 256
MAINTENANCE_LEASE_SECONDS = 60.0
MAINTENANCE_INTERVAL_SECONDS = 60.0
TERMINAL_STATES = ("finished", "cancelled", "rejected", "orphaned")


@dataclass(frozen=True)
class Policy:
    max_concurrent: int = 32
    requests_per_minute: int | None = None
    tokens_per_minute: int | None = None
    default_output_tokens: int = 8192
    queue_timeout_seconds: float = 900
    tokens_per_6_seconds: int | None = None

    def __post_init__(self):
        for value in (
            self.max_concurrent,
            self.default_output_tokens,
            self.requests_per_minute,
            self.tokens_per_minute,
            self.tokens_per_6_seconds,
        ):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("Provider capacities must be positive integers")
        if (
            not isinstance(self.queue_timeout_seconds, (float, int))
            or isinstance(self.queue_timeout_seconds, bool)
            or not math.isfinite(self.queue_timeout_seconds)
            or self.queue_timeout_seconds <= 0
        ):
            raise ValueError("Provider queue deadline must be positive and finite")

    def oversized(self, tokens):
        return any(
            cap is not None and tokens > cap
            for cap in (self.tokens_per_minute, self.tokens_per_6_seconds)
        )

    def record(self):
        # Keep existing profiles readable by live workers during rolling upgrades.
        record = asdict(self)
        if self.tokens_per_6_seconds is None:
            del record["tokens_per_6_seconds"]
        return record


def configuration(value):
    if set(value) - {"defaults", "endpoints", "embedding_resources"}:
        raise ValueError("Unknown provider admission settings")
    defaults = Policy(**value.get("defaults", {})).record()
    overrides = {}
    for url, data in value.get("endpoints", {}).items():
        normalized = endpoint(url)
        if normalized in overrides:
            raise ValueError("Provider endpoint has duplicate policy declarations")
        overrides[normalized] = Policy(**{**defaults, **data}).record()
    resources = {}
    assigned = set()
    for name, resource in value.get("embedding_resources", {}).items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(resource, dict)
            or set(resource) != {"endpoints", "max_concurrent"}
            or type(resource["max_concurrent"]) is not int
            or resource["max_concurrent"] < 1
            or not isinstance(resource["endpoints"], list)
            or not resource["endpoints"]
        ):
            raise ValueError(
                "Embedding resources require endpoints and a positive concurrent limit"
            )
        urls = sorted({embedding_backend(url) for url in resource["endpoints"]})
        if assigned.intersection(urls):
            raise ValueError(
                "An embedding endpoint can belong to only one physical resource"
            )
        assigned.update(urls)
        resources[name] = {
            "endpoints": urls,
            "max_concurrent": resource["max_concurrent"],
        }
    return {
        "defaults": defaults,
        "endpoints": overrides,
        "embedding_resources": resources,
    }


def verified_pid_namespace():
    namespace = os.readlink("/proc/self/ns/pid")
    try:
        visible = os.readlink("/proc/1/ns/pid")
    except PermissionError:
        # Linux lists thread-group IDs from the procfs mount's PID namespace
        # through our own. Exactly one matching ID proves both endpoints agree
        # even when this unprivileged service cannot inspect PID 1.
        pid = str(os.getpid())
        status = Path("/proc/self/status").read_text()
        tgids = [
            line.split()[1:]
            for line in status.splitlines()
            if line.startswith("NStgid:")
        ]
        if tgids != [[pid]] or os.readlink("/proc/self") != pid:
            raise QuotaError("Unable to verify the procfs PID namespace") from None
        visible = namespace
    if namespace != visible:
        raise QuotaError("Procfs does not represent this process's PID namespace")
    return namespace


def process_owner():
    namespace = verified_pid_namespace()
    stat = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    return {
        "pid": os.getpid(),
        "start": stat[19],
        "namespace": namespace,
        "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "machine": hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest(),
    }


def owner_gone(owner):
    try:
        current = process_owner()
    except (OSError, QuotaError):
        return False
    if owner["machine"] != current["machine"]:
        return False
    if owner["boot"] != current["boot"]:
        return True
    if owner["namespace"] != current["namespace"]:
        return False
    try:
        stat = Path("/proc") / str(owner["pid"]) / "stat"
        fields = stat.read_text().rsplit(")", 1)[1].split()
        return fields[0] == "Z" or fields[19] != owner["start"]
    except FileNotFoundError:
        return True
    except (OSError, IndexError):
        return False


class QuotaStore:
    def __init__(self, path, *, clock=time.time, gone=owner_gone):
        self.path, self.clock, self.gone = Path(path), clock, gone
        if not self.path.is_absolute() or self.path != self.path.resolve():
            raise ValueError(
                "Provider admission registry must be a canonical absolute path"
            )

    @contextmanager
    def database(self, *, write=False, create=False):
        if self.path != self.path.resolve():
            raise QuotaError("Provider admission registry was redirected")
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        db = sqlite3.connect(
            self.path.as_uri() + ("?mode=rwc" if create else "?mode=rw"),
            uri=True,
            timeout=5,
        )
        db.row_factory = sqlite3.Row
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def configure(self, value=None):
        if value is not None:
            value = configuration(value)
        with self.database(create=True) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS quota_settings (id INTEGER PRIMARY KEY CHECK(id=1), record TEXT NOT NULL)"
            )
            if value is None:
                # Upgrade the current manager-owned policy under the same write lock.
                value = configuration(self._settings(db))
            db.execute(
                "CREATE TABLE IF NOT EXISTS provider_requests (sequence INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE NOT NULL, pool TEXT NOT NULL, endpoint TEXT NOT NULL, batch TEXT NOT NULL, task TEXT, owner TEXT NOT NULL, state TEXT NOT NULL, tokens INTEGER NOT NULL, created REAL NOT NULL, granted REAL, finished REAL, reason TEXT)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS provider_queue ON provider_requests(pool,state,sequence)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS provider_task ON provider_requests(batch,task)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS provider_grants ON provider_requests(pool,granted)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS provider_finishes ON provider_requests(pool,finished)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS provider_recovery (pool TEXT PRIMARY KEY, checked REAL NOT NULL)"
            )
            self._configure_resources(db, value["embedding_resources"])
            self._configure_maintenance(db)
            db.execute(
                "INSERT INTO quota_settings VALUES (1,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record",
                (json.dumps(value),),
            )
        os.chmod(self.path, 0o600)

    @staticmethod
    def _settings(db):
        row = db.execute("SELECT record FROM quota_settings WHERE id=1").fetchone()
        if row is None:
            raise QuotaError("Provider admission is not configured")
        return json.loads(row[0])

    @classmethod
    def policy(cls, db, url):
        value = cls._settings(db)
        return Policy(**value["endpoints"].get(endpoint(url), value["defaults"]))

    @staticmethod
    def _resource(resources, url):
        base = embedding_backend(url)
        return next(
            (name for name, config in resources.items() if base in config["endpoints"]),
            None,
        )

    def _configure_resources(self, db, resources):
        columns = {
            row["name"] for row in db.execute("PRAGMA table_info(provider_requests)")
        }
        if "resource" not in columns:
            db.execute("ALTER TABLE provider_requests ADD COLUMN resource TEXT")
            db.execute("ALTER TABLE provider_requests ADD COLUMN embedding INTEGER")
        db.execute("""CREATE INDEX IF NOT EXISTS provider_resource_queue
            ON provider_requests(resource,state,batch,sequence) WHERE resource IS NOT NULL""")
        db.execute("""CREATE INDEX IF NOT EXISTS provider_ordinary_queue
            ON provider_requests(pool,sequence) WHERE resource IS NULL AND state='queued'""")
        db.execute("""CREATE TABLE IF NOT EXISTS provider_batch_turns (
            turn INTEGER PRIMARY KEY AUTOINCREMENT, resource TEXT NOT NULL,
            batch TEXT NOT NULL, UNIQUE(resource,batch))""")
        db.execute("""CREATE INDEX IF NOT EXISTS provider_resource_turn
            ON provider_batch_turns(resource,turn)""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS provider_remove_empty_turn
            AFTER UPDATE OF state ON provider_requests
            WHEN OLD.state='queued' AND NEW.state!='queued' AND OLD.resource IS NOT NULL
            BEGIN
              DELETE FROM provider_batch_turns WHERE resource=OLD.resource AND batch=OLD.batch
              AND NOT EXISTS (SELECT 1 FROM provider_requests
                              WHERE resource=OLD.resource AND state='queued' AND batch=OLD.batch);
            END""")
        previous = db.execute("SELECT record FROM quota_settings WHERE id=1").fetchone()
        if (
            previous
            and json.loads(previous[0]).get("embedding_resources", {}) == resources
        ):
            return
        # Active legacy rows only stored a base URL. Count ambiguous requests on a
        # declared backend conservatively until the previous process finishes.
        for row in db.execute("""SELECT DISTINCT endpoint FROM provider_requests
                WHERE state IN ('queued','granted') AND embedding IS NOT 0""").fetchall():
            db.execute(
                """UPDATE provider_requests SET resource=? WHERE endpoint=?
                AND state IN ('queued','granted') AND embedding IS NOT 0""",
                (self._resource(resources, row[0]), row[0]),
            )
        db.execute("DELETE FROM provider_batch_turns")
        db.execute("""INSERT INTO provider_batch_turns(resource,batch)
            SELECT resource,batch FROM provider_requests WHERE resource IS NOT NULL AND state='queued'
            GROUP BY resource,batch ORDER BY MIN(sequence)""")

    @staticmethod
    def _configure_maintenance(db):
        # Terminal detail rows are compressed into this aggregate before deletion
        # so per-batch/per-task request and token statistics survive retention.
        db.execute(
            "CREATE TABLE IF NOT EXISTS provider_history ("
            "pool TEXT NOT NULL, endpoint TEXT NOT NULL, batch TEXT NOT NULL, "
            "task TEXT NOT NULL, state TEXT NOT NULL, requests INTEGER NOT NULL, "
            "tokens INTEGER NOT NULL, first_created REAL NOT NULL, "
            "last_finished REAL NOT NULL, "
            "PRIMARY KEY (pool, endpoint, batch, task, state))"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS provider_history_batch ON provider_history(batch)"
        )
        # One coordinator per interval; the lease expires so a crashed sweep is
        # retried by the next process rather than wedging reclamation forever.
        db.execute(
            "CREATE TABLE IF NOT EXISTS provider_maintenance ("
            "id INTEGER PRIMARY KEY CHECK(id=1), lease TEXT NOT NULL, "
            "expires REAL NOT NULL)"
        )
        columns = {
            row["name"] for row in db.execute("PRAGMA table_info(provider_maintenance)")
        }
        if "active_after" not in columns:
            db.execute(
                "ALTER TABLE provider_maintenance ADD COLUMN active_after INTEGER NOT NULL DEFAULT 0"
            )
            db.execute(
                "ALTER TABLE provider_maintenance ADD COLUMN active_through INTEGER NOT NULL DEFAULT 0"
            )
        db.execute("""CREATE INDEX IF NOT EXISTS provider_maintenance_open
            ON provider_requests(sequence) WHERE state IN ('queued','granted')""")
        db.execute("""CREATE INDEX IF NOT EXISTS provider_maintenance_terminal
            ON provider_requests(COALESCE(finished,created),sequence)
            WHERE state IN ('finished','cancelled','rejected','orphaned')""")

    def limits(self, url):
        with self.database() as db:
            return self.policy(db, url)

    def ready(self):
        with self.database() as db:
            row = db.execute("SELECT record FROM quota_settings WHERE id=1").fetchone()
            if row is None:
                raise QuotaError("Shared provider admission is not configured")
            return configuration(json.loads(row[0]))

    def enqueue(self, url, authentication, batch, task, tokens):
        if type(tokens) is not int or tokens < 0:
            raise ValueError("Token reservations must be nonnegative integers")
        embedding = is_embedding(url)
        url = endpoint(url)
        pool = (
            "provider-"
            + hashlib.sha256((url + "\0" + authentication).encode()).hexdigest()
        )
        identity, now = "request-" + uuid.uuid4().hex, self.clock()
        with self.database(write=True) as db:
            settings = self._settings(db)
            policy = Policy(**settings["endpoints"].get(url, settings["defaults"]))
            resource = (
                self._resource(settings["embedding_resources"], url)
                if embedding
                else None
            )
            rejected = policy.oversized(tokens)
            db.execute(
                "INSERT INTO provider_requests(id,pool,endpoint,batch,task,owner,state,tokens,created,reason,resource,embedding) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    identity,
                    pool,
                    url,
                    batch,
                    task,
                    json.dumps(process_owner()),
                    "rejected" if rejected else "queued",
                    tokens,
                    now,
                    "Request token reservation exceeds provider capacity"
                    if rejected
                    else None,
                    resource,
                    embedding,
                ),
            )
            if resource and not rejected:
                db.execute(
                    "INSERT OR IGNORE INTO provider_batch_turns(resource,batch) VALUES (?,?)",
                    (resource, batch),
                )
        return identity

    def recover(self, db, pool, now):
        """Check the pool's holders and its waiting head on the admission path.

        The periodic maintenance cursor handles the rest of the queue.
        """
        previous = db.execute(
            "SELECT checked FROM provider_recovery WHERE pool=?", (pool,)
        ).fetchone()
        if previous and 0 <= now - previous[0] < 1:
            return 0
        rows = db.execute(
            """SELECT id,owner,state FROM provider_requests WHERE pool=? AND state='granted'
            UNION ALL SELECT * FROM (SELECT id,owner,state FROM provider_requests
                WHERE pool=? AND state='queued' ORDER BY sequence LIMIT ?)""",
            (pool, pool, MAINTENANCE_BATCH_SIZE),
        ).fetchall()
        db.execute(
            """INSERT INTO provider_recovery(pool,checked) VALUES (?,?)
            ON CONFLICT(pool) DO UPDATE SET checked=excluded.checked""",
            (pool, now),
        )
        return self._recover_rows(db, rows, now)

    def _recover_rows(self, db, rows, now):
        owners, released = {}, 0
        for row in rows:
            if row["owner"] not in owners:
                try:
                    value = json.loads(row["owner"])
                    # An unreadable owner record cannot prove an exit, so it
                    # retains its reservation rather than freeing capacity.
                    owners[row["owner"]] = (
                        self.gone(value) if isinstance(value, dict) else False
                    )
                except (OSError, QuotaError, KeyError, TypeError, ValueError):
                    owners[row["owner"]] = False
            if owners[row["owner"]]:
                db.execute(
                    "UPDATE provider_requests SET state=?,finished=?,reason=? WHERE id=? AND state IN ('queued','granted')",
                    (
                        "orphaned" if row["state"] == "granted" else "cancelled",
                        now,
                        "Confirmed owner exit; no request was replayed",
                        row["id"],
                    ),
                )
                released += 1
        return released

    def _pool_available(self, db, row, policy, now):
        pool = row["pool"]
        active = db.execute(
            "SELECT COUNT(*) FROM provider_requests WHERE pool=? AND state='granted'",
            (pool,),
        ).fetchone()[0]
        if active >= policy.max_concurrent:
            return False
        if policy.requests_per_minute is not None:
            recent = db.execute(
                "SELECT COUNT(*) FROM provider_requests WHERE pool=? AND granted>=?",
                (pool, now - 60),
            ).fetchone()[0]
            if recent >= policy.requests_per_minute:
                return False
        if policy.tokens_per_6_seconds is not None:
            recent = db.execute(
                """SELECT COALESCE(SUM(tokens),0) FROM provider_requests
                WHERE pool=? AND granted>?""",
                (pool, now - 6),
            ).fetchone()[0]
            if recent + row["tokens"] > policy.tokens_per_6_seconds:
                return False
        if policy.tokens_per_minute is not None:
            # Separate indexed ranges avoid scanning a busy pool's full history.
            tokens = db.execute(
                """SELECT COALESCE(SUM(tokens),0) FROM (
                    SELECT tokens FROM provider_requests WHERE pool=? AND state='granted'
                    UNION ALL
                    SELECT tokens FROM provider_requests
                    WHERE pool=? AND finished>=? AND granted IS NOT NULL
                )""",
                (pool, pool, now - 60),
            ).fetchone()[0]
            if tokens + row["tokens"] > policy.tokens_per_minute:
                return False
        return True

    def _resource_turn(self, db, row, settings, now):
        resource = row["resource"]
        first = db.execute(
            """SELECT id,pool,endpoint,created FROM provider_requests
            WHERE resource=? AND state='queued' AND batch=? ORDER BY sequence LIMIT 1""",
            (resource, row["batch"]),
        ).fetchone()
        if first is None:
            return False
        if first["id"] != row["id"]:
            if first["pool"] != row["pool"]:
                # The FIFO head might have been left by another worker/key of
                # this batch. Its owner/deadline can be recovered by the waiter.
                self.recover(db, first["pool"], now)
                timeout = settings["endpoints"].get(
                    first["endpoint"], settings["defaults"]
                )["queue_timeout_seconds"]
                if now - first["created"] >= timeout:
                    db.execute(
                        """UPDATE provider_requests SET state='rejected',finished=?,
                        reason='Provider admission queue deadline exceeded'
                        WHERE pool=? AND state='queued' AND created<=?""",
                        (now, first["pool"], now - timeout),
                    )
            return False
        limit = settings["embedding_resources"][resource]["max_concurrent"]
        # Recover a dead holder even if it used a different credential from this
        # waiter. Owner checks retain the usual per-pool throttle.
        holders = db.execute(
            """SELECT pool,COUNT(*) AS active FROM provider_requests
            WHERE resource=? AND state='granted' GROUP BY pool""",
            (resource,),
        ).fetchall()
        if sum(item["active"] for item in holders) >= limit:
            for holder in holders:
                self.recover(db, holder["pool"], now)
            if (
                db.execute(
                    """SELECT COUNT(*) FROM provider_requests WHERE resource=?
                AND state='granted'""",
                    (resource,),
                ).fetchone()[0]
                >= limit
            ):
                return False
        # One FIFO head per waiting batch. A credential that exhausted its own
        # RPM/TPM must not block another credential on the same device.
        heads = db.execute(
            """SELECT r.* FROM provider_batch_turns t JOIN provider_requests r
              ON r.sequence=(SELECT sequence FROM provider_requests
                 WHERE resource=t.resource AND state='queued' AND batch=t.batch ORDER BY sequence LIMIT 1)
            WHERE t.resource=? AND t.turn<=(
                SELECT turn FROM provider_batch_turns WHERE resource=t.resource AND batch=?)
            ORDER BY t.turn""",
            (resource, row["batch"]),
        ).fetchall()
        for head in heads:
            self.recover(db, head["pool"], now)
            policy = Policy(
                **settings["endpoints"].get(head["endpoint"], settings["defaults"])
            )
            if now - head["created"] >= policy.queue_timeout_seconds:
                continue
            if (
                db.execute(
                    "SELECT state FROM provider_requests WHERE id=?", (head["id"],)
                ).fetchone()[0]
                != "queued"
            ):
                continue
            # Keep FIFO with ordinary (e.g. chat) attempts sharing this credential.
            if db.execute(
                """SELECT 1 FROM provider_requests WHERE pool=? AND state='queued'
                    AND resource IS NULL AND sequence<? LIMIT 1""",
                (head["pool"], head["sequence"]),
            ).fetchone():
                continue
            if self._pool_available(db, head, policy, now):
                return head["id"] == row["id"]
        return False

    def poll(self, identity):
        now = self.clock()
        with self.database(write=True) as db:
            row = db.execute(
                "SELECT * FROM provider_requests WHERE id=?", (identity,)
            ).fetchone()
            if row is None:
                raise KeyError(identity)
            if row["state"] != "queued":
                return dict(row)
            self.recover(db, row["pool"], now)
            row = db.execute(
                "SELECT * FROM provider_requests WHERE id=?", (identity,)
            ).fetchone()
            if row["state"] != "queued":
                return dict(row)
            policy = self.policy(db, row["endpoint"])
            reason = None
            if now - row["created"] >= policy.queue_timeout_seconds:
                reason = "Provider admission queue deadline exceeded"
            if policy.oversized(row["tokens"]):
                reason = "Request token reservation exceeds provider capacity"
            if reason:
                db.execute(
                    "UPDATE provider_requests SET state='rejected',reason=?,finished=? WHERE id=?",
                    (reason, now, identity),
                )
            else:
                db.execute(
                    "UPDATE provider_requests SET state='rejected',finished=?,reason='Provider admission queue deadline exceeded' WHERE pool=? AND state='queued' AND created<=?",
                    (now, row["pool"], now - policy.queue_timeout_seconds),
                )
                if row["resource"]:
                    grant = self._resource_turn(db, row, self._settings(db), now)
                else:
                    first = db.execute(
                        "SELECT id FROM provider_requests WHERE pool=? AND state='queued' ORDER BY sequence LIMIT 1",
                        (row["pool"],),
                    ).fetchone()
                    grant = (
                        first
                        and first[0] == identity
                        and self._pool_available(db, row, policy, now)
                    )
                if grant:
                    db.execute(
                        "UPDATE provider_requests SET state='granted',granted=?,reason=NULL WHERE id=?",
                        (now, identity),
                    )
                    if row["resource"]:
                        # Move this batch to the back only if it has more work.
                        args = (row["resource"], row["batch"])
                        db.execute(
                            "DELETE FROM provider_batch_turns WHERE resource=? AND batch=?",
                            args,
                        )
                        db.execute(
                            """INSERT INTO provider_batch_turns(resource,batch)
                            SELECT resource,batch FROM provider_requests
                            WHERE resource=? AND batch=? AND state='queued' LIMIT 1""",
                            args,
                        )
            return dict(
                db.execute(
                    "SELECT * FROM provider_requests WHERE id=?", (identity,)
                ).fetchone()
            )

    def finish(self, identity, *, tokens=None, reason=None):
        """Post the one terminal outcome for a request and retain its charge.

        Idempotent: a retry after a successful post is a no-op, and a retry after
        a failed post observes the same either-none-or-all transaction. The first
        terminal state (including an unknown-outcome token reservation) is
        authoritative; elapsed time alone never settles a request.
        """

        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError("Observed token usage must be a nonnegative integer")
        with self.database(write=True) as db:
            row = db.execute(
                "SELECT * FROM provider_requests WHERE id=?", (identity,)
            ).fetchone()
            if row is None:
                raise KeyError(identity)
            if row["state"] not in {"queued", "granted"}:
                return False
            db.execute(
                "UPDATE provider_requests SET state=?,tokens=?,finished=?,reason=? WHERE id=? AND state IN ('queued','granted')",
                (
                    "finished" if row["state"] == "granted" else "cancelled",
                    row["tokens"] if tokens is None else tokens,
                    self.clock(),
                    reason,
                    identity,
                ),
            )
            return True

    def maintain(self, *, now=None, retention_seconds=None, batch_size=None, batches=1):
        """Reclaim stale admission state under a single, bounded coordinator.

        Each pass checks at most ``batch_size`` open requests across all pools
        for confirmed owner exits and expired queue deadlines, and archives at
        most ``batches`` pages of old terminal details. A granted request stays
        active until its owner finishes or is confirmed dead.
        """

        now = self.clock() if now is None else now
        retention = (
            HISTORY_RETENTION_SECONDS
            if retention_seconds is None
            else retention_seconds
        )
        if (
            not isinstance(retention, (int, float))
            or isinstance(retention, bool)
            or not math.isfinite(retention)
            or retention < ROLLING_WINDOW_SECONDS
        ):
            raise ValueError(
                "Provider admission retention must be finite and cover the rolling window"
            )
        size = MAINTENANCE_BATCH_SIZE if batch_size is None else batch_size
        if type(size) is not int or size < 1:
            raise ValueError("Provider admission maintenance batch must be positive")
        if type(batches) is not int or batches < 1:
            raise ValueError(
                "Provider admission maintenance pass count must be positive"
            )
        with self.database(write=True) as db:
            lease = db.execute(
                "SELECT expires,active_after,active_through FROM provider_maintenance WHERE id=1"
            ).fetchone()
            if lease is not None and lease[0] > now:
                return {
                    "skipped": True,
                    "released": 0,
                    "expired": 0,
                    "archived": 0,
                }
            db.execute(
                "INSERT INTO provider_maintenance(id,lease,expires) VALUES (1,?,?) "
                "ON CONFLICT(id) DO UPDATE SET lease=excluded.lease,"
                "expires=excluded.expires",
                ("maintenance-" + uuid.uuid4().hex, now + MAINTENANCE_LEASE_SECONDS),
            )
            after, through = (
                (lease["active_after"], lease["active_through"]) if lease else (0, 0)
            )
            if through == 0:
                # Freeze the upper bound for this lap. Continuous arrivals must
                # not prevent us from checking a previously live owner again.
                through = db.execute("""SELECT COALESCE(MAX(sequence),0)
                    FROM provider_requests WHERE state IN ('queued','granted')""").fetchone()[
                    0
                ]
            page = db.execute(
                """SELECT sequence,id,endpoint,owner,state,created
                FROM provider_requests WHERE state IN ('queued','granted') AND sequence>? AND sequence<=?
                ORDER BY sequence LIMIT ?""",
                (after, through, size),
            ).fetchall()
            released = self._recover_rows(db, page, now)
            after = page[-1]["sequence"] if page else 0
            if len(page) < size or after >= through:
                after, through = 0, 0
            db.execute(
                "UPDATE provider_maintenance SET active_after=?,active_through=? WHERE id=1",
                (after, through),
            )
            expired = 0
            settings = self._settings(db)
            for row in page:
                policy = settings["endpoints"].get(
                    row["endpoint"], settings["defaults"]
                )
                if (
                    row["state"] == "queued"
                    and now - row["created"] >= policy["queue_timeout_seconds"]
                ):
                    expired += db.execute(
                        """UPDATE provider_requests SET state='rejected',finished=?,
                        reason='Provider admission queue deadline exceeded' WHERE sequence=? AND state='queued'""",
                        (now, row["sequence"]),
                    ).rowcount
            cutoff = now - retention
            archived = 0
            for _ in range(batches):
                sequences = [
                    row[0]
                    for row in db.execute(
                        "SELECT sequence FROM provider_requests "
                        "WHERE state IN "
                        "('finished','cancelled','rejected','orphaned') "
                        "AND COALESCE(finished,created)<? "
                        "AND (granted IS NULL OR granted<?) "
                        "ORDER BY COALESCE(finished,created),sequence LIMIT ?",
                        (cutoff, now - ROLLING_WINDOW_SECONDS, size),
                    ).fetchall()
                ]
                if not sequences:
                    break
                placeholders = ",".join("?" * len(sequences))
                # Aggregate before delete so batch/task statistics outlive detail.
                # A historical rejected row never got a finished stamp, hence
                # COALESCE(finished,created) in the cutoff above.
                db.execute(
                    "INSERT INTO provider_history(pool,endpoint,batch,task,state,"
                    "requests,tokens,first_created,last_finished) "
                    "SELECT pool,endpoint,batch,COALESCE(task,''),state,COUNT(*),"
                    "SUM(tokens),MIN(created),MAX(COALESCE(finished,created)) "
                    f"FROM provider_requests WHERE sequence IN ({placeholders}) "
                    "GROUP BY pool,endpoint,batch,COALESCE(task,''),state "
                    "ON CONFLICT(pool,endpoint,batch,task,state) DO UPDATE SET "
                    "requests=provider_history.requests+excluded.requests,"
                    "tokens=provider_history.tokens+excluded.tokens,"
                    "first_created=MIN(provider_history.first_created,"
                    "excluded.first_created),"
                    "last_finished=MAX(provider_history.last_finished,"
                    "excluded.last_finished)",
                    sequences,
                )
                db.execute(
                    f"DELETE FROM provider_requests WHERE sequence IN ({placeholders})",
                    sequences,
                )
                archived += len(sequences)
                if len(sequences) < size:
                    break
            return {
                "skipped": False,
                "released": released,
                "expired": expired,
                "archived": archived,
            }

    def history(self, batch=None, task=None):
        """Return retained per-batch/per-task statistics for reclaimed details."""

        with self.database() as db:
            where, args = [], []
            if batch is not None:
                where.append("batch=?")
                args.append(batch)
            if task is not None:
                where.append("task=?")
                args.append(task)
            clause = " WHERE " + " AND ".join(where) if where else ""
            return {
                "items": [
                    dict(row)
                    for row in db.execute(
                        "SELECT * FROM provider_history"
                        + clause
                        + " ORDER BY last_finished,pool,batch,task,state",
                        args,
                    ).fetchall()
                ]
            }

    def summary(self, batch=None, task=None):
        with self.database(write=True) as db:
            where, args = [], []
            if batch is not None:
                where.append("batch=?")
                args.append(batch)
            if task is not None:
                where.append("task=?")
                args.append(task)
            clause = " WHERE " + " AND ".join(where) if where else ""
            for pool in db.execute(
                "SELECT DISTINCT pool FROM provider_requests WHERE "
                + " AND ".join(["state IN ('queued','granted')", *where]),
                args,
            ).fetchall():
                self.recover(db, pool[0], self.clock())
            rows = db.execute(
                "SELECT pool,endpoint,state,sum(count) AS count FROM ("
                "SELECT pool,endpoint,state,COUNT(*) AS count FROM provider_requests"
                + clause
                + " GROUP BY pool,endpoint,state UNION ALL "
                "SELECT pool,endpoint,state,requests AS count FROM provider_history"
                + clause
                + ") GROUP BY pool,endpoint,state",
                (*args, *args),
            ).fetchall()
            result = {}
            for row in rows:
                item = result.setdefault(
                    row["pool"],
                    {
                        "pool_id": row["pool"],
                        "endpoint": row["endpoint"],
                        "queued": 0,
                        "active": 0,
                        "finished": 0,
                        "cancelled": 0,
                        "rejected": 0,
                        "orphaned": 0,
                        "limits": asdict(self.policy(db, row["endpoint"])),
                    },
                )
                item["active" if row["state"] == "granted" else row["state"]] = row[
                    "count"
                ]
            return {"items": list(result.values())}
