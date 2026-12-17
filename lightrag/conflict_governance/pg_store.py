"""PostgreSQL transactions and SQL dialect for the shared governance queries."""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from threading import Lock
from types import SimpleNamespace

import psycopg
from psycopg_pool import ConnectionPool

from lightrag.kg.managed_pg import _dsn
from lightrag.utils import logger

_UPSERT = {
    "cpt_recovery_gaps": ("doc_id", "error"),
    "history_review_queue": ("topic_id", "revision"),
    "history_verified_cases": ("case_id", "topic_id"),
    "history_human_findings": ("case_id", "conclusion"),
    "topic_supplements": ("topic_id,revision", "state,attempts,updated_at"),
    "issue_question_vectors": ("space,question_hash", "embedding"),
}


def _json_values(match):
    # json_each() in ledger predicates enumerates either text keys or numeric
    # IDs. Keep the indexed column uncast so an IN lookup remains indexable.
    column, arg = match.groups()
    cast = (
        "text"
        if column in {"term", "doc_id", "chunk_id", "question_hash"}
        else "integer"
    )
    return (
        f"{column} IN (SELECT value::{cast} FROM json_array_elements_text({arg}::json))"
    )


@lru_cache(maxsize=512)
def translate(statement):
    """Compile static ledger statements only. Values always travel separately."""
    sql = statement.strip()
    if sql.startswith("INSERT OR IGNORE INTO"):
        sql = (
            sql.replace("INSERT OR IGNORE INTO", "INSERT INTO", 1)
            + " ON CONFLICT DO NOTHING"
        )
    elif sql.startswith("INSERT OR REPLACE INTO"):
        name = sql.split()[4].split("(")[0]
        key, fields = _UPSERT[name]
        update = ",".join(f"{f}=excluded.{f}" for f in fields.split(","))
        sql = sql.replace("INSERT OR REPLACE INTO", "INSERT INTO", 1)
        sql += f" ON CONFLICT ({key}) DO UPDATE SET {update}"
    sql = re.sub(
        r"(\w+)\s+IN\s+\(SELECT value FROM json_each\((\?|:pool)\)\)", _json_values, sql
    )
    sql = sql.replace(
        "SELECT value FROM json_each(?)",
        "SELECT value::integer FROM json_array_elements_text(?::json)",
    )
    sql = sql.replace(
        "SELECT value::integer FROM json_array_elements_text(?::json) WHERE NOT EXISTS",
        "SELECT value FROM (SELECT value::integer FROM json_array_elements_text(?::json)) ids WHERE NOT EXISTS",
    )
    sql = re.sub(
        r"json_each\((\?|:ids)\) (ids|cid|j)\b",
        r"(SELECT value::integer,ordinality AS key FROM json_array_elements_text(\1::json) WITH ORDINALITY) \2",
        sql,
    )
    sql = re.sub(
        r"json_each\(:(terms|chunks)\)",
        r"(SELECT value,ordinality-1 AS key FROM json_array_elements_text(:\1::json) WITH ORDINALITY)",
        sql,
    )
    sql = re.sub(
        r"json_each\(([\w.]+),'\$\.(\w+)'\)",
        r"json_array_elements(\1::json->'\2')",
        sql,
    )
    sql = sql.replace(
        "JOIN json_array_elements(", "CROSS JOIN LATERAL json_array_elements("
    )
    sql = sql.replace("c.id=evidence.value", "c.id=evidence.value::text::integer")
    sql = sql.replace(
        "json_array_length(p.report,'$.sentences')",
        "json_array_length(p.report::json->'sentences')",
    )
    sql = re.sub(
        r"json_extract\(prior.value,'\$\.(lhs|rhs)'\)",
        r"(prior.value->>'\1')::integer",
        sql,
    )
    sql = sql.replace(
        "json_extract(prior.value,'$.conclusion')", "(prior.value->>'conclusion')"
    )
    sql = sql.replace(
        "json_extract(coalesce(g.checkpoint,p.report),'$.verifications')",
        "(coalesce(g.checkpoint,p.report)::json->>'verifications')",
    )
    sql = re.sub(
        r"json_extract\(t.draft,'\$.focus.(\w+)'\)",
        r"(t.draft::json->'focus'->>'\1')",
        sql,
    )
    sql = (
        sql.replace("instr(", "strpos(")
        .replace("max(0,", "greatest(0,")
        .replace("max(1,", "greatest(1,")
    )
    sql = sql.replace("min(max_blocks,", "least(max_blocks,").replace(
        "min(length(term),12)", "least(length(term),12)"
    )
    sql = sql.replace("sum(state='done')", "count(*) FILTER (WHERE state='done')")
    sql = sql.replace(" IS NOT ?", " IS DISTINCT FROM ?").replace(
        " IS ?", " IS NOT DISTINCT FROM ?"
    )
    sql = sql.replace("? IS NULL", "?::integer IS NULL")
    sql = sql.replace(
        "exact*4+(vrank IS NOT NULL)*3", "exact::int*4+(vrank IS NOT NULL)::int*3"
    )
    sql = sql.replace("vrank ASC,id", "vrank ASC NULLS FIRST,id")
    sql = re.sub(r"(?<!:):([a-z]\w*)", r"%(\1)s", sql)
    return sql.replace("?", "%s")


def _row_factory(cursor):
    if cursor.description is None:
        return tuple
    names = tuple(c.name for c in cursor.description)
    return _row_type(names)


@lru_cache(maxsize=256)
def _row_type(names):
    positions = {key: i for i, key in reversed(list(enumerate(names)))}

    class Row(tuple):
        def keys(self):
            return names

        def __getitem__(self, index):
            return super().__getitem__(
                positions[index] if isinstance(index, str) else index
            )

    return Row


class Session:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, statement, params=()):
        if statement == "BEGIN":
            # A transaction is already open on this pooled connection.
            return self.conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        sql = translate(statement)
        if re.match(
            r"INSERT INTO (jobs|claims|cases|history_topics|issue_candidates|history_topic_corrections)\b",
            sql,
        ):
            cur = self.conn.execute(sql + " RETURNING id", params)
            row = cur.fetchone()
            return SimpleNamespace(
                lastrowid=row[0] if row else None, rowcount=cur.rowcount
            )
        return self.conn.execute(sql, params)

    def executemany(self, statement, params):
        sql = translate(statement)
        cur = self.conn.cursor()
        if sql.startswith(
            ("INSERT INTO issue_terms", "INSERT INTO issue_object_terms")
        ):
            rows = list(params)
            head, _ = sql.split("VALUES", 1)
            for i in range(0, len(rows), 512):
                part = rows[i : i + 512]
                cur.execute(
                    head
                    + "VALUES "
                    + ",".join(["(%s,%s,%s)"] * len(part))
                    + " ON CONFLICT DO NOTHING",
                    [v for row in part for v in row],
                )
        else:
            cur.executemany(sql, params)
        return cur

    def postings(self, terms, limit):
        return dict(
            self.conn.execute(
                """SELECT t,ARRAY(SELECT DISTINCT issue_id FROM issue_terms
               WHERE term=t ORDER BY issue_id LIMIT %s)
               FROM unnest(%s::text[]) t""",
                (limit, terms),
            )
        )

    def claim_postings(self, terms):
        return self.conn.execute(
            """SELECT ARRAY(SELECT claim_id FROM issue_terms WHERE term=t LIMIT 201)
               FROM unnest(%s::text[]) WITH ORDINALITY AS terms(t,pos) ORDER BY pos""",
            (terms,),
        )


class PostgresLedger:
    def __init__(self, path):
        info = json.loads(path.with_suffix(".pg.json").read_bytes())
        schema = info["schema"]
        if (
            not re.fullmatch("gov_[0-9a-f]{32}", schema)
            or info["ledger"] != path.name
            or info["batch"] != os.environ["LIGHTRAG_MANAGED_BATCH_ID"]
        ):
            raise ValueError("Invalid governance workspace binding")
        dsn = _dsn(info["credentials"])
        kwargs = dict(
            options=f"-csearch_path={schema},pg_catalog -cjit=off -clock_timeout=30s -cidle_in_transaction_session_timeout=5min",
            application_name="lightrag-governance",
            connect_timeout=8,
        )
        with psycopg.connect(dsn, **kwargs) as conn:
            if conn.execute(
                "SELECT batch,ledger,version FROM ledger_binding"
            ).fetchall() != [(info["batch"], path.name, 1)]:
                raise ValueError("Incorrect governance database")
        self.pool = ConnectionPool(
            dsn,
            min_size=2,
            max_size=20,
            timeout=45,
            open=True,
            kwargs=dict(kwargs, row_factory=_row_factory),
        )
        self.schema = schema
        # Queue exclusive writers before they occupy connections. Leave room
        # for foreground evidence capture, concurrent reads and admin requests.
        self.workers = ThreadPoolExecutor(12, thread_name_prefix="gov-work")
        self.writers = ThreadPoolExecutor(2, thread_name_prefix="gov-write")
        self.capture = ThreadPoolExecutor(2, thread_name_prefix="gov-capture")
        self.lock = Lock()
        self.metrics = {}
        self.updated = time.monotonic()
        logger.info(
            "PostgreSQL governance ready pool=20 workers=12 writers=2 capture=2"
        )

    def close(self):
        self.workers.shutdown(wait=True)
        self.writers.shutdown(wait=True)
        self.capture.shutdown(wait=True)
        self.pool.close()

    @contextmanager
    def transaction(self, write, lane):
        start = time.monotonic()
        with self.pool.connection() as conn:
            acquired = time.monotonic()
            if write:
                # A membership change can touch multiple topics, decisions and
                # release receipts. Keep those transitions atomic relative to
                # other writers; independent queue operations share the fence.
                fn = (
                    "pg_advisory_xact_lock"
                    if lane == "mutation"
                    else "pg_advisory_xact_lock_shared"
                )
                conn.execute(f"SELECT {fn}(hashtext(current_schema()), 1)")
            ready = time.monotonic()
            yield Session(conn)
        end = time.monotonic()
        with self.lock:
            entry = self.metrics.setdefault(lane if write else "read", [0, 0, 0, 0])
            entry[0] += 1
            for i, duration in enumerate(
                (acquired - start, ready - acquired, end - ready), 1
            ):
                entry[i] += round(duration * 1000)
            if end - self.updated >= 60:
                logger.info(
                    "Governance PG [calls,pool_ms,fence_ms,work_ms] %s", self.metrics
                )
                self.updated = end
                self.metrics.clear()
