"""Governance ledger for one workspace. Each mutation owns one transaction."""

import json
import os
import re
import sqlite3
import threading
import time
import unicodedata
from contextlib import contextmanager, nullcontext
from collections import deque
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from . import scoped_claims, source_inventory
from .case_adjudication import CASE_HISTORY_SCHEMA, CaseAdjudicationMixin
from .detection import compare_claims, match_key
from .issue_index import issue_terms
from .lifecycle import EvidenceNotReady
from .topic_store import TOPIC_SCHEMA, TopicStoreMixin, _invalidate

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL, chunk_id TEXT NOT NULL, file_path TEXT NOT NULL, text TEXT NOT NULL,
    state TEXT NOT NULL, token TEXT, deadline REAL NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
    UNIQUE(doc_id,chunk_id)
);
CREATE INDEX IF NOT EXISTS jobs_due ON jobs(state, deadline, id);
CREATE INDEX IF NOT EXISTS jobs_source ON jobs(chunk_id);
CREATE TABLE IF NOT EXISTS claims(
    id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER NOT NULL REFERENCES jobs ON DELETE CASCADE,
    topic TEXT NOT NULL, subject TEXT NOT NULL, predicate TEXT NOT NULL, value TEXT NOT NULL,
    scope TEXT NOT NULL, quote TEXT NOT NULL, start_offset INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS claims_topic ON claims(topic);
CREATE INDEX IF NOT EXISTS claims_job ON claims(job_id);
CREATE INDEX IF NOT EXISTS claims_topic_scope ON claims(topic,scope,id);
CREATE TABLE IF NOT EXISTS cases(
    id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT NOT NULL,
    lhs INTEGER NOT NULL REFERENCES claims ON DELETE CASCADE,
    rhs INTEGER NOT NULL REFERENCES claims ON DELETE CASCADE,
    reason TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
    action TEXT, actor TEXT, rationale TEXT, merged_text TEXT,
    CHECK(lhs < rhs), UNIQUE(lhs,rhs)
);
CREATE INDEX IF NOT EXISTS cases_lhs ON cases(lhs);
CREATE INDEX IF NOT EXISTS cases_rhs ON cases(rhs);
CREATE INDEX IF NOT EXISTS cases_topic_status ON cases(topic,status);
CREATE TABLE IF NOT EXISTS decisions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id INTEGER NOT NULL REFERENCES cases ON DELETE CASCADE,
    action TEXT NOT NULL, actor TEXT NOT NULL, rationale TEXT NOT NULL, merged_text TEXT,
    decided_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS decisions_case ON decisions(case_id,id);
CREATE TABLE IF NOT EXISTS case_debates(
    case_id INTEGER PRIMARY KEY REFERENCES cases(id) ON DELETE CASCADE,
    state TEXT NOT NULL DEFAULT 'queued', requested INTEGER NOT NULL DEFAULT 0,
    token TEXT, deadline REAL NOT NULL DEFAULT 0, result TEXT, error TEXT
);
CREATE INDEX IF NOT EXISTS debates_queue ON case_debates(state,requested DESC,case_id);
CREATE TABLE IF NOT EXISTS debate_attempts(
    case_id INTEGER PRIMARY KEY REFERENCES case_debates(case_id) ON DELETE CASCADE,
    attempts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS withdrawal_reviews(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id INTEGER NOT NULL REFERENCES claims ON DELETE CASCADE,
    prior_case INTEGER NOT NULL, withdrawn_doc TEXT NOT NULL,
    actor TEXT, rationale TEXT, reviewed_at REAL,
    UNIQUE(claim_id,prior_case)
);
CREATE INDEX IF NOT EXISTS withdrawals_claim ON withdrawal_reviews(claim_id);
"""

# A source losing any adjudication cannot be revived by a keep_both elsewhere.
# A merged statement depends on BOTH parents. If another decision suppresses
# either parent, the derived statement must also stay out of effective evidence.
_EFFECTIVE = """
WITH open_fields(topic, scope) AS (
    SELECT c.topic,c.scope FROM cases k JOIN claims c ON c.id=k.lhs WHERE k.status='open'
    UNION
    SELECT c.topic,c.scope FROM cases k JOIN claims c ON c.id=k.rhs WHERE k.status='open'
), suppressions(claim_id, case_id) AS (
    SELECT lhs,id FROM cases WHERE action IN ('choose_right','merge')
    UNION ALL
    SELECT rhs,id FROM cases WHERE action IN ('choose_left','merge')
    UNION ALL
    SELECT claim_id,-id FROM withdrawal_reviews WHERE reviewed_at IS NULL
    UNION ALL
    -- A history replaces the whole source chunk. Suppress the parent even
    -- when a merge was found by searching for its other, uncovered parent.
    SELECT c.id,0 FROM history_rewrite_chunks r
    JOIN jobs j ON j.chunk_id=r.chunk_id JOIN claims c ON c.job_id=j.id
), effective(kind, ref, lhs, rhs, merged) AS (
    SELECT 'claim',c.id,c.id,NULL,NULL FROM claims c
    WHERE NOT EXISTS (SELECT 1 FROM open_fields f WHERE f.topic=c.topic AND f.scope=c.scope)
      AND NOT EXISTS (SELECT 1 FROM suppressions s WHERE s.claim_id=c.id)
    UNION ALL
    SELECT 'merge',k.id,k.lhs,k.rhs,k.merged_text FROM cases k
    WHERE k.status='resolved' AND k.action='merge'
      AND NOT EXISTS (
          SELECT 1 FROM claims p JOIN open_fields f ON f.topic=p.topic AND f.scope=p.scope
          WHERE p.id IN (k.lhs,k.rhs)
      )
      AND NOT EXISTS (
        SELECT 1 FROM suppressions s WHERE s.case_id!=k.id AND s.claim_id IN (k.lhs,k.rhs)
      )
)
"""
_CLAIM = """
SELECT c.id,c.subject,c.predicate,c.value,c.scope,c.quote,c.start_offset,
       j.doc_id,j.chunk_id,j.file_path
FROM claims c JOIN jobs j ON j.id=c.job_id
"""


def _scalar_field(claim):
    # Legacy pair adjudication is useful for a concrete measured field. A
    # date or vote count embedded in a speaker's argument is not such a field.
    if claim["predicate"].strip().casefold() in {
        "观点",
        "主张",
        "看法",
        "提议",
        "意见",
        "作用",
        "理由",
        "内容",
        "opinion",
    }:
        return False
    value = unicodedata.normalize("NFKC", claim["value"]).strip()
    return bool(
        re.fullmatch(
            r"[¥￥$€£]?\s*[+−-]?\d[\d,]*(?:\.\d+)?\s*(?:[%％]|元|万元|亿元|人|天|年|票|个月|小时|次)?",
            value,
        )
    )


class _WriterQueue:
    """Serialize ledger writes, giving lease and ingestion writes bounded priority."""

    def __init__(self):
        self.lock = threading.Lock()
        self.waiters = deque()

    @contextmanager
    def enter(self, urgent=False):
        turn = threading.Event()
        now = time.monotonic()
        ticket = (turn, urgent, now)
        with self.lock:
            if not self.waiters:
                turn.set()
            # Never preempt the current owner or bypass an aged background job.
            pos = len(self.waiters)
            if urgent:
                while pos > 1:
                    _, priority, queued = self.waiters[pos - 1]
                    if priority or now - queued >= 0.5:
                        break
                    pos -= 1
            self.waiters.insert(pos, ticket)
        try:
            turn.wait()
            yield
        finally:
            with self.lock:
                self.waiters.remove(ticket)
                if self.waiters:
                    self.waiters[0][0].set()


@lru_cache(maxsize=128)
def _writers(path):
    return _WriterQueue()


class GovernanceStore(CaseAdjudicationMixin, TopicStoreMixin):
    lease_seconds = 120
    max_attempts = 3

    def __init__(self, path: Path):
        self.path = Path(path)
        self.postgres = None
        if (
            self.path.with_suffix(".pg.json").is_file()
            or os.getenv("KNOWLEDGE_REQUIRE_PG") == "1"
        ):
            from .pg_store import PostgresLedger

            self.postgres = PostgresLedger(self.path)
            return
        self._writer = _writers(self.path.resolve())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                _SCHEMA + TOPIC_SCHEMA + CASE_HISTORY_SCHEMA + source_inventory.SCHEMA
            )

    @contextmanager
    def _db(self, *, write=False, urgent=False, lane="mutation"):
        if self.postgres:
            with self.postgres.transaction(write, lane) as db:
                yield db
            return
        with self._writer.enter(urgent) if write else nullcontext():
            db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
            db.row_factory = sqlite3.Row
            try:
                db.execute("PRAGMA foreign_keys=ON")
                if write:
                    for attempt in range(3):
                        try:
                            db.execute("BEGIN IMMEDIATE")
                            break
                        except sqlite3.OperationalError as exc:
                            if (
                                getattr(exc, "sqlite_errorcode", None)
                                != sqlite3.SQLITE_BUSY
                                or attempt == 2
                            ):
                                raise
                            time.sleep(0.05 * (2**attempt))
                    # The importer publishes the marker under BEGIN IMMEDIATE.
                    # A waiting writer may still hold a pre-cutover store object.
                    if self.path.with_suffix(".pg.json").exists():
                        raise RuntimeError(
                            "Governance ledger migrated; reopen the store"
                        )
                yield db
                db.commit()
            finally:
                db.close()  # Rolls back an interrupted transaction.

    def stage(self, doc_id, file_path, chunks, *, expected_chunks=None):
        self._register(doc_id, file_path, chunks, "staged", expected_chunks)

    def enqueue(
        self,
        doc_id,
        file_path,
        chunks,
        *,
        expected_chunks=None,
        recovery=False,
        fence=None,
    ):
        self._register(
            doc_id, file_path, chunks, "queued", expected_chunks, recovery, fence
        )

    @staticmethod
    def _source_generation(db, doc_id):
        return tuple(
            db.execute(
                "SELECT count(*),max(id) FROM jobs WHERE doc_id=?", (doc_id,)
            ).fetchone()
        )

    def recovery_fence(self, doc_id):
        with self._db() as db:
            return self._source_generation(db, doc_id)

    def _register(
        self,
        doc_id,
        file_path,
        chunks,
        state,
        expected_chunks,
        recovery=False,
        fence=None,
    ):
        with self._db(write=True, urgent=not recovery) as db:
            if recovery:
                if db.execute(
                    "SELECT 1 FROM cpt_withdrawn_documents WHERE doc_id=?", (doc_id,)
                ).fetchone():
                    return
                if fence is not None and fence != self._source_generation(db, doc_id):
                    raise ValueError("Source changed during evidence recovery")
                if expected_chunks != len(chunks):
                    raise ValueError(
                        "Recovery requires the complete committed chunk manifest"
                    )
            if expected_chunks is not None and expected_chunks == len(chunks):
                previous = db.execute(
                    "SELECT chunk_id,text FROM jobs WHERE doc_id=?", (doc_id,)
                )
                changed = source_inventory.replaces_version(previous, chunks)
                if changed and state == "staged":
                    return  # The current version remains authoritative until commit.
                if changed:
                    self._withdraw_document(db, doc_id)
            if state != "staged":
                db.execute(
                    "DELETE FROM cpt_withdrawn_documents WHERE doc_id=?", (doc_id,)
                )
                db.execute("DELETE FROM cpt_recovery_gaps WHERE doc_id=?", (doc_id,))
            source_inventory.register_chunks(
                db, doc_id, file_path, chunks, state, expected_chunks
            )

    def declare_document(self, doc_id, expected_chunks):
        with self._db(write=True) as db:
            if db.execute(
                "SELECT 1 FROM cpt_withdrawn_documents WHERE doc_id=?", (doc_id,)
            ).fetchone():
                return False
            db.execute(
                """INSERT INTO cpt_document_inventory VALUES(?,?)
                ON CONFLICT(doc_id) DO UPDATE SET expected_chunks=excluded.expected_chunks
                WHERE cpt_document_inventory.expected_chunks!=excluded.expected_chunks""",
                (doc_id, expected_chunks),
            )
            return True

    def record_recovery_gap(self, doc_id, error=None):
        with self._db(write=True) as db:
            if error is None:
                db.execute("DELETE FROM cpt_recovery_gaps WHERE doc_id=?", (doc_id,))
            elif not db.execute(
                "SELECT 1 FROM cpt_withdrawn_documents WHERE doc_id=?", (doc_id,)
            ).fetchone():
                db.execute(
                    "INSERT OR REPLACE INTO cpt_recovery_gaps VALUES(?,?)",
                    (doc_id, error),
                )

    def recovery_gaps(self):
        with self._db() as db:
            return [
                row[0]
                for row in db.execute(
                    "SELECT doc_id FROM cpt_recovery_gaps ORDER BY doc_id"
                )
            ]

    def queued_chunk_ids(self, doc_id):
        with self._db() as db:
            return {
                r[0]
                for r in db.execute(
                    "SELECT chunk_id FROM jobs WHERE doc_id=? AND state!='staged'",
                    (doc_id,),
                )
            }

    def joint_claims_for_job(self, job_id):
        with self._db() as db:
            row = db.execute(
                "SELECT payload FROM cpt_joint_claims WHERE job_id=?", (job_id,)
            ).fetchone()
            return row[0] if row else None

    def discard_staged(self, doc_id, chunk_ids):
        with self._db(write=True) as db:
            db.executemany(
                "DELETE FROM jobs WHERE doc_id=? AND chunk_id=? AND state='staged'",
                ((doc_id, key) for key in chunk_ids),
            )

    def take_job(self):
        with self._db(write=True, lane="claims") as db:
            now = time.time()
            db.execute(
                """UPDATE jobs SET state='failed',token=NULL,error='lease expired'
                       WHERE state='running' AND deadline<=? AND attempts>=?""",
                (now, self.max_attempts),
            )
            row = db.execute(
                """SELECT j.id,doc_id,chunk_id,file_path,text,j.error AS previous_error,a.aliases,g.payload FROM jobs j
                LEFT JOIN cpt_subject_aliases a ON a.job_id=j.id
                LEFT JOIN cpt_claim_graph g ON g.job_id=j.id
                WHERE state IN ('queued','running') AND deadline<=? ORDER BY id LIMIT 1"""
                + (" FOR UPDATE OF j SKIP LOCKED" if self.postgres else ""),
                (now,),
            ).fetchone()
            if row is None:
                return None
            token = uuid4().hex
            db.execute(
                """UPDATE jobs SET state='running',attempts=attempts+1,token=?,deadline=?
                WHERE id=?""",
                (token, now + self.lease_seconds, row["id"]),
            )
            job = dict(row)
            job["subject_aliases"] = json.loads(job.pop("aliases") or "{}")
            payload = job.pop("payload")
            job["claim_graph"] = json.loads(payload) if payload else None
            job["token"] = token
            return job

    def renew(self, job):
        with self._db(write=True, urgent=True) as db:
            return bool(
                db.execute(
                    """UPDATE jobs SET deadline=?
                WHERE id=? AND state='running' AND token=? AND deadline>?""",
                    (
                        time.time() + self.lease_seconds,
                        job["id"],
                        job["token"],
                        time.time(),
                    ),
                ).rowcount
            )

    def release(self, job):
        with self._db(write=True) as db:
            db.execute(
                """UPDATE jobs SET state='queued',token=NULL,deadline=0,attempts=attempts-1
                WHERE id=? AND state='running' AND token=?""",
                (job["id"], job["token"]),
            )

    def fail(self, job, error):
        with self._db(write=True) as db:
            db.execute(
                """UPDATE jobs SET state=CASE WHEN attempts>=? THEN 'failed' ELSE 'queued' END,
                token=NULL,error=?,deadline=?+attempts*2 WHERE id=? AND state='running' AND token=?""",
                (
                    self.max_attempts,
                    str(error)[:500],
                    time.time(),
                    job["id"],
                    job["token"],
                ),
            )

    def retry_failed(self):
        with self._db(write=True) as db:
            retried = db.execute("""UPDATE jobs SET state='queued',deadline=0,attempts=0,error=NULL
                WHERE state='failed'""").rowcount
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='issue_jobs'"
            ).fetchone():
                retried += db.execute("""UPDATE issue_jobs SET state='queued',attempts=0,deadline=0,
                    error=NULL,token=NULL WHERE state='failed'""").rowcount
            return retried

    def known_topics(self, chunk_ids):
        with self._db() as db:
            topics = []
            for chunk_id in dict.fromkeys(chunk_ids):
                rows = db.execute(
                    """SELECT c.subject,c.predicate FROM claims c
                    JOIN jobs j ON j.id=c.job_id WHERE j.chunk_id=?
                    GROUP BY c.subject,c.predicate ORDER BY min(c.id) LIMIT 24""",
                    (chunk_id,),
                )
                for row in rows:
                    label = (row[0][:160], row[1][:160])
                    if label not in topics:
                        topics.append(label)
                    if len(topics) == 24:
                        return topics
            return topics

    def local_case_pairs(self, claim_ids):
        """Open, distinct quotations within one discovery packet (at most 24 claims)."""
        if len(claim_ids) < 2:
            return []
        ids = json.dumps(claim_ids)
        with self._db() as db:
            return [
                tuple(row)
                for row in db.execute(
                    """SELECT k.lhs,k.rhs FROM cases k
                   JOIN claims l ON l.id=k.lhs JOIN claims r ON r.id=k.rhs
                   WHERE k.lhs IN (SELECT value FROM json_each(?))
                     AND k.rhs IN (SELECT value FROM json_each(?))
                     AND k.status='open' AND l.quote!=r.quote ORDER BY k.lhs,k.rhs""",
                    (ids, ids),
                )
            ]

    def finish(self, job, claims, queue_debates=False, *, discover_issues=False):
        with self._db(write=True) as db:
            source = db.execute(
                """SELECT text FROM jobs WHERE id=? AND state='running'
                AND token=? AND deadline>?""",
                (job["id"], job["token"], time.time()),
            ).fetchone()
            if source is None:
                return False
            comparable = []
            for claim in claims:
                topic = match_key(claim)
                quote = claim["quote"]
                start = source["text"].find(quote)
                if not quote or start < 0:
                    raise ValueError("Claim quote is absent from its source chunk")
                claim_id = db.execute(
                    """INSERT INTO claims
                    (job_id,topic,subject,predicate,value,scope,quote,start_offset)
                    VALUES(?,?,?,?,?,?,?,?)""",
                    (
                        job["id"],
                        topic,
                        claim["subject"],
                        claim["predicate"],
                        claim["value"],
                        claim.get("scope", ""),
                        quote,
                        start,
                    ),
                ).lastrowid
                # Structured fields can cheaply seed the old case workbench.
                # General discussion and cross-scope evidence go to semantic
                # issue discovery, where evidence is grouped before judgment.
                if not discover_issues or _scalar_field(claim):
                    comparable.append((claim_id, topic, claim))
            scoped = discover_issues and job.get("_local_issue_recall")
            if scoped:
                # Publish scalar anchors in this transaction: a later source
                # can finish before the background issue worker sees this job.
                scoped_claims.index_sources(db, [c[0] for c in comparable], issue_terms)
            for claim_id, topic, claim in comparable:
                scope = claim.get("scope", "")
                if scoped:
                    peers = scoped_claims.scalar_peers(db, claim_id, scope)
                else:
                    peers = db.execute(
                        """SELECT * FROM claims WHERE topic=? AND scope=? AND id<?
                           ORDER BY id DESC LIMIT 8""",
                        (topic, scope, claim_id),
                    )
                for peer in peers:
                    if discover_issues and not _scalar_field(peer):
                        continue
                    left, right = dict(peer), claim
                    if scoped:
                        # compare_claims checks the subject itself. Keep both
                        # original quotations and source spellings in storage.
                        left["subject"] = peer["canonical_subject"]
                        right = {**claim, "subject": peer["canonical_subject"]}
                    reason = compare_claims(left, right)
                    if reason:
                        new_case = db.execute(
                            "INSERT INTO cases(topic,lhs,rhs,reason) VALUES(?,?,?,?)",
                            (topic, peer["id"], claim_id, reason),
                        )
                        if queue_debates:
                            db.execute(
                                "INSERT INTO case_debates(case_id) VALUES(?)",
                                (new_case.lastrowid,),
                            )
            if not discover_issues:
                self._match_new_topic_claims(db, job["id"])
            db.execute(
                "UPDATE jobs SET state='done',token=NULL,deadline=0,error=NULL WHERE id=?",
                (job["id"],),
            )
            return True

    def remove_document(self, doc_id):
        with self._db(write=True) as db:
            self._withdraw_document(db, doc_id)

    def _withdraw_document(self, db, doc_id):
        # Deleting an adopted source must not silently reinstate its
        # rejected predecessor, or one half of an approved synthesis.
        db.execute(
            """
            INSERT OR IGNORE INTO withdrawal_reviews(claim_id,prior_case,withdrawn_doc)
            SELECT peer.id,k.id,? FROM jobs gone
            JOIN claims c ON c.job_id=gone.id
            JOIN cases k ON c.id IN (k.lhs,k.rhs)
            JOIN claims peer ON peer.id=CASE WHEN c.id=k.lhs THEN k.rhs ELSE k.lhs END
            JOIN jobs survivor ON survivor.id=peer.job_id
            WHERE gone.doc_id=? AND survivor.doc_id!=? AND (
                k.status='open' OR k.action='merge'
                OR (c.id=k.lhs AND k.action='choose_left')
                OR (c.id=k.rhs AND k.action='choose_right'))
        """,
            (doc_id, doc_id, doc_id),
        )
        impacted = db.execute(
            """SELECT DISTINCT m.topic_id FROM history_members m JOIN claims c ON c.id=m.claim_id
                JOIN jobs j ON j.id=c.job_id WHERE j.doc_id=? AND m.selected!=0""",
            (doc_id,),
        ).fetchall()
        for review in db.execute(
            """SELECT w.id review_id,k.* FROM withdrawal_reviews w JOIN cases k ON k.id=w.prior_case
               WHERE w.withdrawn_doc=?""",
            (doc_id,),
        ):
            case = self._case(db, review)
            db.execute(
                "INSERT OR IGNORE INTO cpt_withdrawal_evidence VALUES(?,?)",
                (review["review_id"], json.dumps(case, ensure_ascii=False)),
            )
        db.execute("DELETE FROM jobs WHERE doc_id=?", (doc_id,))
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='issue_evidence'"
        ).fetchone():
            db.execute("DELETE FROM issue_evidence WHERE doc_id=?", (doc_id,))
        db.execute("DELETE FROM cpt_document_inventory WHERE doc_id=?", (doc_id,))
        db.execute("DELETE FROM cpt_recovery_gaps WHERE doc_id=?", (doc_id,))
        db.execute("INSERT OR IGNORE INTO cpt_withdrawn_documents VALUES(?)", (doc_id,))
        for row in impacted:
            _invalidate(db, row["topic_id"])

    def withdrawal_reviews(self, limit, offset):
        with self._db() as db:
            db.execute("BEGIN")
            rows = db.execute(
                """SELECT w.*,e.evidence FROM withdrawal_reviews w
                LEFT JOIN cpt_withdrawal_evidence e ON e.review_id=w.id WHERE reviewed_at IS NULL
                ORDER BY w.id LIMIT ? OFFSET ?""",
                (limit, offset),
            )
            return [
                {
                    **row,
                    "evidence": json.loads(row["evidence"])
                    if row["evidence"]
                    else None,
                    "claim": self._claim(db, row["claim_id"]),
                }
                for row in rows
            ]

    def confirm_survivor(self, review_id, actor, rationale):
        if not actor.strip() or not rationale.strip():
            raise ValueError("Actor and rationale are required")
        with self._db(write=True) as db:
            row = db.execute(
                "SELECT * FROM withdrawal_reviews WHERE id=?", (review_id,)
            ).fetchone()
            if row is None:
                raise KeyError(review_id)
            if row["reviewed_at"] is None:
                db.execute(
                    "UPDATE withdrawal_reviews SET actor=?,rationale=?,reviewed_at=? WHERE id=?",
                    (actor.strip(), rationale.strip(), time.time(), review_id),
                )
            elif (row["actor"], row["rationale"]) != (actor.strip(), rationale.strip()):
                raise ValueError("Withdrawal review already completed")
            return dict(
                db.execute(
                    "SELECT * FROM withdrawal_reviews WHERE id=?", (review_id,)
                ).fetchone()
            )

    def clear(self):
        with self._db(write=True) as db:
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='issue_candidates'"
            ).fetchone():
                db.execute("DELETE FROM issue_candidates")
            # A later AI revision may reference an earlier human publication.
            # Remove both cross-revision references before the topic cascade.
            db.execute("DELETE FROM history_auto_saves")
            db.execute("DELETE FROM history_generation")
            db.execute("DELETE FROM history_topics")
            db.execute("DELETE FROM jobs")
            db.execute("DELETE FROM cpt_document_inventory")
            db.execute("DELETE FROM cpt_withdrawn_documents")
            db.execute("DELETE FROM cpt_recovery_gaps")

    def status(self):
        with self._db() as db:
            db.execute("BEGIN")
            jobs = dict(db.execute("SELECT state,count(*) FROM jobs GROUP BY state"))
            cases = dict(
                db.execute("SELECT status,count(*) FROM cases GROUP BY status")
            )
            adjudication = dict.fromkeys(
                (
                    "unassigned",
                    "queued",
                    "running",
                    "retryable_failed",
                    "failed",
                    "awaiting_application",
                    "deferred",
                ),
                0,
            )
            # Classify expired leases exactly as the next queue worker will see them.
            adjudication.update(
                db.execute(
                    """SELECT CASE
                        WHEN c.action='defer' THEN 'deferred'
                        WHEN d.case_id IS NULL THEN 'unassigned'
                        WHEN d.state='completed' THEN 'awaiting_application'
                        WHEN d.state='running' AND d.deadline<=:now THEN
                            CASE WHEN coalesce(a.attempts,0)>=:cap THEN 'failed' ELSE 'queued' END
                        WHEN d.state='failed' AND coalesce(a.attempts,0)<:cap THEN 'retryable_failed'
                        ELSE d.state END AS phase, count(*)
                    FROM cases c LEFT JOIN case_debates d ON d.case_id=c.id
                    LEFT JOIN debate_attempts a ON a.case_id=c.id
                    WHERE c.status='open' GROUP BY phase""",
                    {"now": time.time(), "cap": self.max_attempts},
                )
            )
            return {
                "jobs": jobs,
                "adjudication": adjudication,
                "pending_withdrawal_reviews": db.execute(
                    "SELECT count(*) FROM withdrawal_reviews WHERE reviewed_at IS NULL"
                ).fetchone()[0],
                "cases": cases,
                "claims": db.execute("SELECT count(*) FROM claims").fetchone()[0],
            }

    @staticmethod
    def _claim(db, claim_id):
        return dict(db.execute(_CLAIM + " WHERE c.id=?", (claim_id,)).fetchone())

    def _case(self, db, row):
        history = [
            dict(r)
            for r in db.execute(
                """SELECT action,actor,rationale,merged_text,decided_at
            FROM decisions WHERE case_id=? ORDER BY id""",
                (row["id"],),
            )
        ]
        return {
            "id": row["id"],
            "status": row["status"],
            "reason": row["reason"],
            "left": self._claim(db, row["lhs"]),
            "right": self._claim(db, row["rhs"]),
            "decision": history[-1] if history else None,
            "history": history,
        }

    def get_case(self, case_id):
        with self._db() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM cases WHERE id=?", (case_id,)).fetchone()
            return self._case(db, row) if row else None

    def cases(self, status=None, limit=50, offset=0):
        if status not in (None, "open", "resolved"):
            raise ValueError("Unknown case status")
        with self._db() as db:
            db.execute("BEGIN")
            rows = db.execute(
                """SELECT * FROM cases WHERE (CAST(? AS TEXT) IS NULL OR status=?)
                ORDER BY id LIMIT ? OFFSET ?""",
                (status, status, limit, offset),
            )
            return [self._case(db, row) for row in rows]

    @staticmethod
    def _debate(db, case_id):
        row = db.execute(
            """SELECT c.status AS case_status,d.state,d.result,d.error FROM cases c
            LEFT JOIN case_debates d ON c.id=d.case_id WHERE c.id=?""",
            (case_id,),
        ).fetchone()
        if row is None:
            raise KeyError(case_id)
        state = row["state"] or "none"
        return row["case_status"], {
            "status": "running" if state == "queued" else state,
            "phase": state,
            "result": json.loads(row["result"]) if row["result"] else None,
            "error": row["error"],
        }

    def get_debate(self, case_id):
        with self._db() as db:
            return self._debate(db, case_id)[1]

    def request_debate(self, case_id, refresh=False):
        with self._db(write=True) as db:
            case_status, debate = self._debate(db, case_id)
            if debate["status"] == "completed" and not refresh:
                return debate
            if case_status != "open":
                raise ValueError("Only open cases can start a debate")
            if debate["status"] == "completed":
                db.execute(
                    "UPDATE case_debates SET state='queued',requested=1,error=NULL,result=NULL,token=NULL,deadline=0 WHERE case_id=?",
                    (case_id,),
                )
                db.execute("DELETE FROM debate_attempts WHERE case_id=?", (case_id,))
                return self._debate(db, case_id)[1]
            if debate["phase"] == "failed":
                db.execute("DELETE FROM debate_attempts WHERE case_id=?", (case_id,))
            db.execute(
                """INSERT INTO case_debates(case_id,requested) VALUES(?,1)
                ON CONFLICT(case_id) DO UPDATE SET requested=1,state='queued',error=NULL
                WHERE case_debates.state IN ('failed','queued')""",
                (case_id,),
            )
            return self._debate(db, case_id)[1]

    def queue_missing_debates(self):
        """Recover open cases produced before automatic adjudication was enabled."""
        with self._db(write=True) as db:
            return db.execute(
                """INSERT INTO case_debates(case_id)
                SELECT c.id FROM cases c WHERE c.status='open' AND c.action IS NULL
                AND NOT EXISTS (SELECT 1 FROM case_debates d WHERE d.case_id=c.id)"""
            ).rowcount

    def take_debate(self, *, retry_failed=False, max_concurrent=1):
        # Count and claim inside one SQLite write transaction across all workers
        # sharing this ledger. Human requests precede automatically queued cases.
        with self._db(write=True) as db:
            now = time.time()
            active = db.execute(
                "SELECT count(*) FROM case_debates WHERE state='running' AND deadline>?",
                (now,),
            ).fetchone()[0]
            if active >= max_concurrent:
                return None
            db.execute(
                """UPDATE case_debates SET state='failed',error='LeaseExpired',token=NULL
                WHERE state='running' AND deadline<=? AND case_id IN (
                    SELECT case_id FROM debate_attempts WHERE attempts>=?
                )""",
                (now, self.max_attempts),
            )
            row = db.execute(
                """SELECT c.* FROM case_debates d JOIN cases c ON c.id=d.case_id
                LEFT JOIN debate_attempts a ON a.case_id=d.case_id
                WHERE c.status='open' AND (d.requested=1 OR c.action IS NULL)
                AND (d.state='queued' OR (d.state='running' AND d.deadline<=?) OR (
                    ? AND d.state='failed' AND d.deadline<=? AND COALESCE(a.attempts,0)<?
                ))
                ORDER BY d.requested DESC,d.case_id LIMIT 1""",
                (now, retry_failed, now, self.max_attempts),
            ).fetchone()
            if row is None:
                return None
            token = uuid4().hex
            db.execute(
                """UPDATE case_debates SET state='running',token=?,deadline=?,error=NULL
                WHERE case_id=?""",
                (token, now + self.lease_seconds, row["id"]),
            )
            db.execute(
                """INSERT INTO debate_attempts VALUES(?,1) ON CONFLICT(case_id)
                DO UPDATE SET attempts=debate_attempts.attempts+1""",
                (row["id"],),
            )
            return self._case(db, row), token

    def renew_debate(self, case_id, token):
        with self._db(write=True, urgent=True) as db:
            now = time.time()
            return bool(
                db.execute(
                    """UPDATE case_debates SET deadline=?
                WHERE case_id=? AND token=? AND deadline>?""",
                    (now + self.lease_seconds, case_id, token, now),
                ).rowcount
            )

    def settle_debate(self, case_id, token, state, result=None, error=None):
        with self._db(write=True) as db:
            now = time.time()
            # deadline doubles as next retry time for a failed (unleased) row.
            settled = bool(
                db.execute(
                    """UPDATE case_debates SET state=?,token=NULL,deadline=?,result=?,error=?
                WHERE case_id=? AND token=? AND deadline>?""",
                    (
                        state,
                        now + 15 if state == "failed" else 0,
                        json.dumps(result, ensure_ascii=False)
                        if result is not None
                        else None,
                        error,
                        case_id,
                        token,
                        now,
                    ),
                ).rowcount
            )
            if settled and state == "queued":
                # A graceful shutdown is not a failed model attempt.
                db.execute(
                    "UPDATE debate_attempts SET attempts=max(0,attempts-1) WHERE case_id=?",
                    (case_id,),
                )
            return settled

    def resolve(self, case_id, action, rationale, actor, merged_text=""):
        if action not in {"choose_left", "choose_right", "keep_both", "merge", "defer"}:
            raise ValueError("Unknown decision action")
        rationale, actor, merged_text = (
            rationale.strip(),
            actor.strip(),
            (merged_text or "").strip(),
        )
        if not rationale or not actor or bool(merged_text) != (action == "merge"):
            raise ValueError(
                "Supply an actor, rationale and merged text only for a merge"
            )
        with self._db(write=True) as db:
            row = db.execute("SELECT * FROM cases WHERE id=?", (case_id,)).fetchone()
            if row is None:
                raise KeyError(case_id)
            if (row["action"], row["rationale"], row["actor"], row["merged_text"]) == (
                action,
                rationale,
                actor,
                merged_text,
            ):
                return self._case(db, row)
            if row["status"] != "open":
                raise ValueError("Case has already been resolved")
            self._record_case_decision(
                db, case_id, action, rationale, actor, merged_text
            )
            self._save_human_finding(db, row, action, merged_text)
            return self._case(
                db, db.execute("SELECT * FROM cases WHERE id=?", (case_id,)).fetchone()
            )

    @staticmethod
    def _record_case_decision(db, case_id, action, rationale, actor, merged_text=""):
        """Record a decision under the caller's transaction after verifying the case is open."""
        db.execute(
            """UPDATE cases SET status=?,action=?,rationale=?,actor=?,merged_text=? WHERE id=?""",
            (
                "open" if action == "defer" else "resolved",
                action,
                rationale,
                actor,
                merged_text,
                case_id,
            ),
        )
        db.execute(
            """INSERT INTO decisions(case_id,action,actor,rationale,merged_text,decided_at)
            VALUES(?,?,?,?,?,?)""",
            (case_id, action, actor, rationale, merged_text, time.time()),
        )
        if action != "defer":
            db.execute(
                "DELETE FROM case_debates WHERE case_id=? AND state!='completed'",
                (case_id,),
            )

    def _materialize(self, db, rows):
        output = []
        for row in rows:
            left = self._claim(db, row["lhs"])
            if row["kind"] == "claim":
                output.append({"kind": "claim", **left})
            else:
                right = self._claim(db, row["rhs"])
                output.append(
                    {
                        "kind": "merge",
                        "case_id": row["ref"],
                        "subject": left["subject"],
                        "predicate": left["predicate"],
                        "value": row["merged"],
                        "sources": [left, right],
                    }
                )
        return output

    def effective_claims(self, limit=50, offset=0):
        with self._db() as db:
            db.execute("BEGIN")
            rows = db.execute(
                _EFFECTIVE
                + "SELECT * FROM effective ORDER BY kind,ref LIMIT ? OFFSET ?",
                (limit, offset),
            )
            return self._materialize(db, rows)

    def effective_for_chunks(self, chunk_ids, limit):
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return []
        # Parameterized VALUES pairs preserve vector ranking. Never return the
        # raw chunk, which can contain rejected values alongside valid claims.
        values = ",".join("(?,?)" for _ in ids)
        params = [part for rank, cid in enumerate(ids) for part in (cid, rank)]
        with self._db() as db:
            db.execute("BEGIN")
            unchecked = db.execute(
                f"""WITH hits(chunk_id,rank) AS (VALUES {values})
                SELECT 1 FROM hits h LEFT JOIN jobs j ON j.chunk_id=h.chunk_id
                WHERE (j.id IS NULL OR j.state!='done')
                AND NOT EXISTS (SELECT 1 FROM history_rewrite_chunks r WHERE r.chunk_id=h.chunk_id)
                LIMIT 1""",
                params,
            ).fetchone()
            if unchecked:
                raise EvidenceNotReady(
                    "Some retrieved source chunks do not yet have completed checks"
                )
            rows = db.execute(
                _EFFECTIVE
                + f""", hits(chunk_id,rank) AS (VALUES {values})
                SELECT e.*, MIN(h.rank) AS rank FROM hits h JOIN jobs j ON j.chunk_id=h.chunk_id
                JOIN claims c ON c.job_id=j.id JOIN effective e ON c.id IN (e.lhs,e.rhs)
                GROUP BY e.kind,e.ref,e.lhs,e.rhs,e.merged ORDER BY rank,e.kind,e.ref LIMIT ?""",
                (*params, limit),
            )
            return self._materialize(db, rows)
