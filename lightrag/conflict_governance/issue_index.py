"""Durable concrete-issue index and discovery queue owned by conflict governance.

The index is built from claims the extraction ledger already verified; it never
creates claims and never reads a derived history as evidence. Rules for callers:

- ``recall`` returns at most ``limit`` candidates per chunk. Terms carried by
  more than ``MAX_POSTING`` issues are ignored, so recall never degenerates
  into an all-pairs comparison when a workspace grows to thousands of documents.
- ``apply_discovery`` moves whole fingerprint clusters, never single claims out
  of a promoted issue, and re-checks every decisive quote against the stored
  chunk text before it is recorded.
- Promotion commits the topic, complete evidence membership, generation work
  and source issue link in a single governance transaction.
- All writes are short idempotent transactions on the governance ledger, and
  the discovery queue is leased, so a restart or a second process resumes the
  same work.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections import defaultdict
from itertools import zip_longest
from numbers import Real
from uuid import uuid4

from . import scoped_claims
from .cpt_export import CPT_DISCOVERY_RECEIPTS_SCHEMA
from .detection import match_key
from .issue_neighbors import BALLOT_MARKER
from .issue_neighbors import SCHEMA as NEIGHBOR_SCHEMA
from .issue_reviews import SCHEMA as REVIEW_SCHEMA
from .issue_reviews import IssueReviewMixin, distinct_organizational_scope

DECISIVE_ROLES = frozenset(
    {"proposal", "decision", "approval", "objection", "feedback", "withdrawal"}
)
ISSUE_ROLES = frozenset({"assertion", "context", "reason"}) | DECISIVE_ROLES

MAX_POSTING = 400
MAX_TERMS_PER_CLAIM = 64
MAX_TERMS_PER_QUERY = 96
MAX_EXAMPLES = 2
MAX_EXAMPLE_QUOTE = 400
MAX_EXAMPLE_FIELD = 80

SCHEMA = """
CREATE TABLE IF NOT EXISTS issue_candidates(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    merged_into INTEGER REFERENCES issue_candidates,
    promoted_topic INTEGER,
    truncated INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS issue_candidates_status ON issue_candidates(status);
CREATE TABLE IF NOT EXISTS issue_members(
    issue_id INTEGER NOT NULL REFERENCES issue_candidates ON DELETE CASCADE,
    claim_id INTEGER NOT NULL REFERENCES claims ON DELETE CASCADE,
    role TEXT NOT NULL DEFAULT 'assertion',
    reason TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    PRIMARY KEY(issue_id,claim_id)
);
CREATE INDEX IF NOT EXISTS issue_members_claim ON issue_members(claim_id);
CREATE TABLE IF NOT EXISTS issue_terms(
    issue_id INTEGER NOT NULL REFERENCES issue_candidates ON DELETE CASCADE,
    claim_id INTEGER NOT NULL REFERENCES claims ON DELETE CASCADE,
    term TEXT NOT NULL,
    PRIMARY KEY(issue_id,claim_id,term)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS issue_terms_term ON issue_terms(term);
CREATE INDEX IF NOT EXISTS issue_terms_postings ON issue_terms(term,issue_id);
CREATE INDEX IF NOT EXISTS issue_terms_issue ON issue_terms(issue_id);
CREATE INDEX IF NOT EXISTS issue_terms_claim ON issue_terms(claim_id);
CREATE TABLE IF NOT EXISTS issue_evidence(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_id INTEGER NOT NULL REFERENCES issue_candidates ON DELETE CASCADE,
    doc_id TEXT, chunk_id TEXT NOT NULL,
    quote TEXT NOT NULL, role TEXT NOT NULL DEFAULT '',
    claim_id INTEGER REFERENCES claims ON DELETE SET NULL,
    created_at REAL NOT NULL,
    UNIQUE(issue_id,chunk_id,quote)
);
CREATE INDEX IF NOT EXISTS issue_evidence_issue ON issue_evidence(issue_id);
CREATE INDEX IF NOT EXISTS issue_evidence_claim ON issue_evidence(claim_id);
CREATE TABLE IF NOT EXISTS issue_claim_meta(
    claim_id INTEGER PRIMARY KEY REFERENCES claims ON DELETE CASCADE,
    role TEXT NOT NULL DEFAULT 'assertion',
    reason TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS issue_indexed_claims(
    claim_id INTEGER PRIMARY KEY REFERENCES claims ON DELETE CASCADE,
    indexed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS issue_jobs(
    job_id INTEGER PRIMARY KEY REFERENCES jobs ON DELETE CASCADE,
    doc_id TEXT NOT NULL, chunk_id TEXT NOT NULL,
    nearby TEXT NOT NULL DEFAULT '[]', neighbours TEXT,
    state TEXT NOT NULL DEFAULT 'queued', token TEXT,
    deadline REAL NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS issue_jobs_due ON issue_jobs(state,deadline,job_id);
CREATE TABLE IF NOT EXISTS issue_job_recall_signals(
    job_id INTEGER PRIMARY KEY REFERENCES issue_jobs ON DELETE CASCADE,
    signals TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS topic_supplements(
    topic_id INTEGER NOT NULL, revision INTEGER NOT NULL,
    state TEXT NOT NULL DEFAULT 'running', attempts INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL, PRIMARY KEY(topic_id,revision)
);
"""

_WORD = re.compile(r"[㐀-鿿]{2,}|[a-z][a-z0-9_-]{2,}")
_CJK = re.compile(r"[㐀-鿿]")
_EDGE = " \t\r\n.,;:!?`()[]{}<>'\""


def issue_terms(*texts, limit=MAX_TERMS_PER_CLAIM):
    """Specific words plus CJK bigrams/trigrams, in the order given.

    Whole CJK runs are kept so an exact phrase still ranks above its fragments;
    short Latin words and single characters are dropped as too common to
    discriminate between issues.
    """
    words: list[str] = []
    for text in texts:
        text = unicodedata.normalize("NFKC", str(text or "")).casefold()
        for word in _WORD.findall(text):
            words.append(word.strip(_EDGE))
            if _CJK.match(word):
                words.extend(word[i : i + 2] for i in range(len(word) - 1))
                words.extend(word[i : i + 3] for i in range(len(word) - 2))
    return list(dict.fromkeys(w for w in words if len(w) >= 2))[:limit]


def _interleave_unique(groups):
    """Preserve rank within each input while sharing a finite recall budget."""
    return list(
        dict.fromkeys(
            item for rank in zip_longest(*groups) for item in rank if item is not None
        )
    )


def locate_quote(text: str, quote: str) -> str | None:
    """Return the exact source substring for ``quote`` or ``None``.

    Whitespace-insensitive matching recovers the original spacing so what is
    stored stays a verbatim substring of the source.
    """
    if quote in text:
        return quote
    tokens = quote.split()
    if not tokens:
        return None
    match = re.search(r"\s+".join(re.escape(token) for token in tokens), text)
    return match.group(0) if match else None


def _clip(value, size):
    value = str(value or "").strip()
    return value[:size]


_NAMED_OPTION = re.compile(
    r"“([^”\n]{2,80})”|「([^」\n]{2,80})」|\x22([^\x22\n]{2,80})\x22"
)


def _ballot_subject(db, issue_id, quote):
    """Require an original decision record and a concrete agenda anchor.

    A naked '全票通过' or another agenda's vote in the same minutes must not
    create a claim. Prefer the actual named options over broad issue words.
    """
    if (
        not BALLOT_MARKER.search(quote)
        or re.search(r"建议表决|待表决|若表决|拟表决", quote)
        or re.search(r"[。！？!?]\s*[^”」\s]", quote)
    ):
        return None
    title = db.execute(
        "SELECT title FROM issue_candidates WHERE id=?", (issue_id,)
    ).fetchone()[0]
    members = db.execute(
        """SELECT c.subject,c.value,c.quote FROM issue_members m JOIN claims c ON c.id=m.claim_id
           WHERE m.issue_id=?""",
        (issue_id,),
    ).fetchall()
    discussion = "\n".join([title, *(row["quote"] for row in members)])
    named = [m.group(m.lastindex) for m in _NAMED_OPTION.finditer(discussion)]
    if named:
        return next((option for option in named if option in quote), None)
    for match in _NAMED_OPTION.finditer(quote):
        option = match.group(match.lastindex)
        if option in discussion:
            return option
    for row in members:
        subject, value = row["subject"], row["value"]
        if all(len(term) >= 2 and term in quote for term in (subject, value)):
            return subject
    return None


def valid_cosine(value):
    """Only finite cosine scores in their native [-1, 1] range are comparable."""
    if isinstance(value, Real) and not isinstance(value, bool) and -1 <= value <= 1:
        return float(value)
    return None


def claim_meta(claims, rows):
    """Map verified claim ids to the role/reason the extraction attached to its quote."""
    buckets = defaultdict(list)
    for claim in claims:
        role = claim.get("role") or "assertion"
        if role not in ISSUE_ROLES:
            role = "assertion"
        buckets[claim["quote"]].append((role, _clip(claim.get("reason"), 300)))
    meta = {}
    for row in rows:
        queue = buckets.get(row["quote"])
        if queue:
            meta[row["id"]] = queue.pop(0)
    return meta


class IssueIndex(IssueReviewMixin):
    lease_seconds = 120
    max_attempts = 3

    def __init__(self, store):
        self.store = store
        if store.postgres:
            return
        with store._db() as db:
            db.executescript(
                SCHEMA
                + REVIEW_SCHEMA
                + NEIGHBOR_SCHEMA
                + CPT_DISCOVERY_RECEIPTS_SCHEMA
                + scoped_claims.SCHEMA
            )

    # --- section: deterministic indexing
    def index_claims(self, rows, meta=None):
        """Index claims that are not indexed yet; returns touched issue ids."""
        touched = set()
        with self.store._db(write=True) as db:
            touched |= self._index_rows(db, rows, meta or {})
        return touched

    def _index_rows(self, db, rows, meta):
        touched = set()
        now = time.time()
        rows = list(rows)
        for row in rows:
            row = dict(row)
            claim_id = row["id"]
            if db.execute(
                "SELECT 1 FROM issue_indexed_claims WHERE claim_id=?", (claim_id,)
            ).fetchone():
                continue
            fingerprint = f"claim:{claim_id}"
            db.execute(
                """INSERT OR IGNORE INTO issue_candidates
                (fingerprint,created_at,updated_at) VALUES(?,?,?)""",
                (fingerprint, now, now),
            )
            issue_id = db.execute(
                "SELECT id FROM issue_candidates WHERE fingerprint=?", (fingerprint,)
            ).fetchone()[0]
            role, reason = meta.get(claim_id) or ("assertion", "")
            db.execute(
                """INSERT OR IGNORE INTO issue_members
                (issue_id,claim_id,role,reason,created_at) VALUES(?,?,?,?,?)""",
                (issue_id, claim_id, role, reason, now),
            )
            db.executemany(
                """INSERT OR IGNORE INTO issue_terms(issue_id,claim_id,term)
                VALUES(?,?,?)""",
                (
                    (issue_id, claim_id, term)
                    for term in issue_terms(
                        row.get("subject"),
                        row.get("predicate"),
                        row.get("value"),
                        row.get("scope"),
                        row.get("quote"),
                    )
                ),
            )
            db.execute("INSERT INTO issue_indexed_claims VALUES(?,?)", (claim_id, now))
            touched.add(issue_id)
        scoped_claims.index_sources(db, [r["id"] for r in rows], issue_terms)
        return touched

    def can_scope_subjects(self, job_id, claims):
        with self.store._db() as db:
            return scoped_claims.can_scope(db, job_id, claims)

    def scope_groups(self, rows):
        with self.store._db() as db:
            return scoped_claims.group_sources(db, rows)

    def backfill_scopes(self, limit=500):
        with self.store._db(write=True) as db:
            return scoped_claims.backfill(db, limit, self._index_rows)

    def pending_claims(self, limit=500):
        """Committed claims the index has not seen yet, oldest first (backfill)."""
        with self.store._db() as db:
            return [
                dict(row)
                for row in db.execute(
                    """SELECT c.id,c.subject,c.predicate,c.value,c.scope,c.quote,
                       j.doc_id,j.chunk_id,j.file_path
                    FROM claims c JOIN jobs j ON j.id=c.job_id
                    LEFT JOIN issue_indexed_claims x ON x.claim_id=c.id
                    WHERE x.claim_id IS NULL AND j.state='done'
                    ORDER BY c.id LIMIT ?""",
                    (limit,),
                )
            ]

    def observe_job(
        self, job_id, doc_id, chunk_id, rows, meta, nearby, neighbours, *, signals=None
    ):
        """Persist extraction metadata and enqueue one durable discovery job."""
        now = time.time()
        meta = {**{row["id"]: ("assertion", "") for row in rows}, **meta}
        with self.store._db(write=True, lane="index") as db:
            if self.store.postgres:
                db.execute("SELECT id FROM jobs WHERE id=? FOR UPDATE", (job_id,))
            db.executemany(
                """INSERT OR IGNORE INTO issue_claim_meta(claim_id,role,reason)
                VALUES(?,?,?)""",
                ((cid, role, reason) for cid, (role, reason) in meta.items()),
            )
            self._index_rows(db, rows, meta)
            db.execute(
                """INSERT INTO issue_jobs
                (job_id,doc_id,chunk_id,nearby,neighbours,created_at)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(job_id) DO UPDATE SET
                nearby=CASE WHEN issue_jobs.nearby='[]' THEN excluded.nearby
                            ELSE issue_jobs.nearby END,
                neighbours=coalesce(issue_jobs.neighbours,excluded.neighbours)""",
                (
                    job_id,
                    doc_id,
                    chunk_id,
                    json.dumps(list(nearby)),
                    json.dumps(list(neighbours)) if neighbours is not None else None,
                    now,
                ),
            )
            if signals:
                db.execute(
                    "INSERT OR IGNORE INTO issue_job_recall_signals(job_id,signals) VALUES(?,?)",
                    (job_id, json.dumps(signals, allow_nan=False)),
                )

    def queue_unobserved_jobs(self, limit=200):
        """Done jobs that have no discovery row yet; the restart/backfill path."""
        with self.store._db(write=True) as db:
            return db.execute(
                """INSERT INTO issue_jobs(job_id,doc_id,chunk_id,created_at)
                SELECT j.id,j.doc_id,j.chunk_id,?
                FROM jobs j LEFT JOIN issue_jobs q ON q.job_id=j.id
                WHERE j.state='done' AND q.job_id IS NULL
                ORDER BY j.id LIMIT ?""",
                (time.time(), limit),
            ).rowcount

    # --- section: bounded recall
    def recall(
        self, rows, nearby_chunks=(), limit=8, *, discovery_evidence=False, scoped=False
    ):
        """Recall a shared shortlist, plus up to three field matches per discovery claim."""
        with self.store._db() as db:
            if scoped:
                return self._scoped_recall(db, rows, limit)
            own_ids = []
            for row in rows:
                found = db.execute(
                    "SELECT issue_id FROM issue_members WHERE claim_id=?",
                    (row["id"],),
                ).fetchone()
                if found:
                    own_ids.append(found[0])
            own_ids = list(dict.fromkeys(own_ids))
            claim_terms = []
            for row in rows:
                row = dict(row)
                claim_terms.append(
                    issue_terms(
                        row.get("subject"),
                        row.get("predicate"),
                        row.get("value"),
                        row.get("scope"),
                        row.get("quote"),
                    )
                )
            terms = _interleave_unique(claim_terms)
            limited = len(terms) > MAX_TERMS_PER_QUERY
            scores = defaultdict(float)
            field_terms = (
                [issue_terms(row["predicate"], limit=16) for row in rows]
                if discovery_evidence
                else []
            )
            query_terms = list(
                dict.fromkeys(
                    terms[:MAX_TERMS_PER_QUERY] + _interleave_unique(field_terms)
                )
            )
            postings_by_term = {}
            grouped = (
                db.postings(query_terms, MAX_POSTING + 1)
                if self.store.postgres
                else None
            )
            for term in query_terms:
                postings = (
                    [(i,) for i in grouped[term]]
                    if grouped is not None
                    else db.execute(
                        "SELECT DISTINCT issue_id FROM issue_terms WHERE term=? LIMIT ?",
                        (term, MAX_POSTING + 1),
                    ).fetchall()
                )
                if len(postings) > MAX_POSTING:
                    limited = True
                    continue
                weight = min(len(term), 12) / max(len(postings), 1)
                postings_by_term[term] = [
                    (i, weight) for (i,) in postings if i not in own_ids
                ]
                for i, weight in postings_by_term[term]:
                    scores[i] += weight
            ranked = sorted(scores, key=lambda i: (-scores[i], i))[: limit + 1]
            # A short but specific question in a mixed chunk can have no
            # prospect of winning a slot in the aggregate lexical ranking.
            by_field = []
            for field in field_terms:
                field_scores = defaultdict(float)
                for term in field:
                    for i, weight in postings_by_term.get(term, ()):
                        field_scores[i] += weight
                by_field.append(
                    sorted(
                        field_scores, key=lambda i: (-field_scores[i], -scores[i], i)
                    )[:3]
                )
            # A precise business field may live in an older paragraph of an
            # established issue. Bring that actual paragraph into the local pool.
            exact = defaultdict(list)
            if discovery_evidence:
                for key in dict.fromkeys(match_key(dict(row)) for row in rows):
                    for issue_id, cid in db.execute(
                        """SELECT m.issue_id,c.id FROM claims c JOIN issue_members m
                           ON m.claim_id=c.id WHERE c.topic=? ORDER BY c.id DESC LIMIT 32""",
                        (key,),
                    ):
                        if issue_id not in own_ids and len(exact[issue_id]) < 4:
                            exact[issue_id].append(cid)
            # A SQL IN over all neighbour IDs loses their retrieval rank. Take
            # an indexed, bounded issue list per source chunk, then share slots
            # so one dense passage cannot consume the whole semantic budget.
            # Existing jobs and callers supply only chunk IDs. Missing scores
            # stay unknown, including lexical candidates without a vector hit.
            by_chunk = nearby_chunks if isinstance(nearby_chunks, dict) else {}
            neighbors = list(dict.fromkeys(nearby_chunks))
            own_json = json.dumps(own_ids)
            per_chunk = []
            issue_cosines = defaultdict(list)
            graph_issues = set()
            for chunk_id in neighbors[:100]:
                hits = db.execute(
                    """SELECT m.issue_id FROM jobs j
                    JOIN claims c ON c.job_id=j.id
                    JOIN issue_members m ON m.claim_id=c.id
                    WHERE j.chunk_id=? AND m.issue_id NOT IN
                        (SELECT value FROM json_each(?))
                    GROUP BY m.issue_id ORDER BY min(c.id),m.issue_id LIMIT ?""",
                    (chunk_id, own_json, limit + 1),
                )
                issue_ids = [row[0] for row in hits]
                per_chunk.append(issue_ids)
                source = by_chunk.get(chunk_id) or {}
                cosine = valid_cosine(source.get("cosine"))
                for issue_id in issue_ids:
                    issue_cosines[issue_id].append(cosine)
                    if source.get("graph"):
                        graph_issues.add(issue_id)
            nearby_ids = _interleave_unique(per_chunk)
            others = _interleave_unique((exact, ranked, nearby_ids))
            limited = limited or len(neighbors) > 100 or len(others) > limit
            others = others[:limit]
            if discovery_evidence:
                others = list(dict.fromkeys([*others, *_interleave_unique(by_field)]))
            signals = {}
            for issue_id in others:
                values = issue_cosines[issue_id]
                signals[issue_id] = {
                    "cosine": max(values) if values and None not in values else None,
                    "graph": issue_id in graph_issues,
                    "lexical": issue_id in scores,
                }
            return {
                "own": [
                    self._summary(
                        db, issue_id, [] if discovery_evidence else None, terms
                    )
                    for issue_id in own_ids
                ],
                "other": [
                    self._summary(
                        db,
                        issue_id,
                        exact[issue_id] if discovery_evidence else None,
                        terms,
                    )
                    for issue_id in others
                ],
                "signals": signals,
                "truncated": limited,
            }

    def _scoped_recall(self, db, rows, limit):
        hits, pairs = scoped_claims.find_sources(db, rows, limit, issue_terms)
        current = {r["id"]: r["_canonical_subject"] for r in rows}
        ids = set(current).union(*(h.keys() for h in hits.values()))
        membership = dict(
            db.execute(
                """SELECT claim_id,issue_id FROM issue_members
               WHERE claim_id IN (SELECT value FROM json_each(?))""",
                (json.dumps(sorted(ids)),),
            )
        )
        own = list(
            dict.fromkeys(membership[cid] for cid in current if cid in membership)
        )
        sources = defaultdict(set)
        for cid in current:
            if cid in membership:
                sources[membership[cid]].add(cid)
        by_claim = defaultdict(dict)
        signals = defaultdict(lambda: {"scoped_pairs": {}})
        for new, matches in hits.items():
            for old, why in matches.items():
                issue = membership.get(old)
                if issue is None:
                    continue
                by_claim[new].setdefault(issue, None)
                sources[issue].add(old)
                signals[issue]["scoped_pairs"].setdefault(new, {})[old] = why
        # Give each new question access to its nearest local candidate before
        # spending slots on alternative issues for the same question.
        other = [i for i in _interleave_unique(by_claim.values()) if i not in own]
        cap = max(limit, 2 * len(current))
        selected = own + other[:cap]
        summaries = self._scoped_summaries(db, selected, sources)
        return {
            "own": [summaries[i] for i in own],
            "other": [summaries[i] for i in other[:cap]],
            "signals": {i: signals[i] for i in selected},
            "truncated": len(other) > cap,
            "local_pairs": pairs,
            "matched_source_ids": {
                cid for i in selected for cid in sources[i] if cid not in current
            },
        }

    def note_recall_limit(self, issue_ids):
        with self.store._db(write=True) as db:
            db.executemany(
                "UPDATE issue_candidates SET truncated=1 WHERE id=? AND truncated=0",
                ((i,) for i in issue_ids),
            )

    @staticmethod
    def _scoped_summaries(db, selected, sources):
        if not selected:
            return {}
        # Count every member, but fetch original passages only for the
        # matched claims. Never transfer a hit if its membership changed.
        summaries = dict.fromkeys(selected)
        for row in db.execute(
            """SELECT i.id,i.title,i.kind,i.status,i.promoted_topic,
                      count(j.id) AS members,count(DISTINCT j.doc_id) AS docs
               FROM json_each(?) ids JOIN issue_candidates i ON i.id=ids.value
               LEFT JOIN issue_members m ON m.issue_id=i.id
               LEFT JOIN claims c ON c.id=m.claim_id LEFT JOIN jobs j ON j.id=c.job_id
               GROUP BY i.id,i.title,i.kind,i.status,i.promoted_topic""",
            (json.dumps(selected),),
        ):
            summaries[row["id"]] = dict(row, examples=[])
        claims = [cid for issue in selected for cid in sources[issue]]
        for row in db.execute(
            """SELECT m.issue_id,c.id,c.subject,c.predicate,c.value,c.scope,c.quote,j.file_path,
                      CASE WHEN o.confirmed=1 THEN o.object_id END AS canonical_subject
               FROM json_each(?) ids JOIN claims c ON c.id=ids.value
               JOIN issue_members m ON m.claim_id=c.id JOIN jobs j ON j.id=c.job_id
               JOIN issue_claim_objects o ON o.claim_id=c.id ORDER BY c.id DESC""",
            (json.dumps(claims),),
        ):
            issue = row["issue_id"]
            summary = summaries.get(issue)
            if summary is not None and row["id"] in sources[issue]:
                summary["examples"].append(
                    IssueIndex._example(row, True, row["canonical_subject"])
                )
        return summaries

    @staticmethod
    def _example(row, include_value, canonical_subject=None):
        example = {
            "claim_id": row["id"],
            "quote": _clip(row["quote"], MAX_EXAMPLE_QUOTE),
            "subject": _clip(row["subject"], MAX_EXAMPLE_FIELD),
            "predicate": _clip(row["predicate"], MAX_EXAMPLE_FIELD),
            "scope": _clip(row["scope"], 140),
            "file": _clip(row["file_path"], 140),
        }
        if canonical_subject:
            example["_canonical_subject"] = canonical_subject
        if include_value:
            example["value"] = _clip(row["value"], 160)
        return example

    @staticmethod
    def _summary(db, issue_id, exact=None, terms=()):
        row = db.execute(
            "SELECT id,title,kind,status,promoted_topic FROM issue_candidates WHERE id=?",
            (issue_id,),
        ).fetchone()
        if row is None:
            return None
        members, docs = db.execute(
            """SELECT count(*), count(DISTINCT j.doc_id) FROM issue_members m
            JOIN claims c ON c.id=m.claim_id JOIN jobs j ON j.id=c.job_id
            WHERE m.issue_id=?""",
            (issue_id,),
        ).fetchone()
        examples, seen_docs = [], set()
        source_sql = """SELECT c.id,c.subject,c.predicate,c.value,c.scope,c.quote,j.doc_id,j.file_path
            FROM issue_members m JOIN claims c ON c.id=m.claim_id
               JOIN jobs j ON j.id=c.job_id WHERE m.issue_id=?"""
        sources = db.execute(
            source_sql + " ORDER BY m.claim_id DESC LIMIT 8", (issue_id,)
        ).fetchall()
        if exact is not None and members > 8:
            # Preserve the original proposal as well as later decisions. Also
            # look up the actual matching member, even in a long-lived issue.
            matches = db.execute(
                """SELECT claim_id FROM issue_terms WHERE issue_id=?
                   AND term IN (SELECT value FROM json_each(?)) GROUP BY claim_id
                   ORDER BY sum(min(length(term),12)) DESC,claim_id LIMIT 8""",
                (issue_id, json.dumps(terms[:MAX_TERMS_PER_QUERY])),
            )
            exact = list(dict.fromkeys([*exact, *(r[0] for r in matches)]))
            sources.extend(
                db.execute(source_sql + " ORDER BY m.claim_id LIMIT 8", (issue_id,))
            )
        if exact:
            sources[:0] = db.execute(
                source_sql
                + " AND c.id IN (SELECT value FROM json_each(?)) ORDER BY c.id DESC",
                (issue_id, json.dumps(exact)),
            ).fetchall()
        seen_claims = set()
        for example in sources:
            if example["id"] in seen_claims or (
                exact is None and example["doc_id"] in seen_docs
            ):
                continue
            seen_claims.add(example["id"])
            seen_docs.add(example["doc_id"])
            examples.append(IssueIndex._example(example, exact is not None))
            if exact is None and len(examples) == MAX_EXAMPLES:
                break
        return {
            "id": row["id"],
            "title": row["title"],
            "kind": row["kind"],
            "status": row["status"],
            "promoted_topic": row["promoted_topic"],
            "members": members,
            "docs": docs,
            "examples": examples,
        }

    def member_roles(self, claim_ids):
        ids = list(dict.fromkeys(claim_ids))
        if not ids:
            return {}
        with self.store._db() as db:
            return {
                row[0]: row[1]
                for row in db.execute(
                    """SELECT claim_id,role FROM issue_members
                    WHERE claim_id IN (SELECT value FROM json_each(?))""",
                    (json.dumps(ids),),
                )
            }

    # --- section: source checks
    def verified_claims(self, claim_ids):
        """Claims whose job is committed and whose quote still occurs in its text."""
        ids = list(dict.fromkeys(claim_ids))
        if not ids:
            return []
        with self.store._db() as db:
            return [
                dict(row)
                for row in db.execute(
                    """SELECT c.id,c.subject,c.predicate,c.value,c.scope,c.quote,
                       j.doc_id,j.chunk_id,j.file_path
                    FROM claims c JOIN jobs j ON j.id=c.job_id
                    WHERE c.id IN (SELECT value FROM json_each(?))
                    AND j.state='done' AND instr(j.text,c.quote)>0
                    ORDER BY c.id""",
                    (json.dumps(ids),),
                )
            ]

    def chunk_texts(self, chunk_ids):
        ids = list(dict.fromkeys(chunk_ids))[:8]
        if not ids:
            return []
        with self.store._db() as db:
            return [
                {"chunk_id": row[0], "doc_id": row[1], "text": row[2]}
                for row in db.execute(
                    """SELECT chunk_id,doc_id,text FROM jobs WHERE chunk_id
                    IN (SELECT value FROM json_each(?)) AND state='done'
                    ORDER BY id""",
                    (json.dumps(ids),),
                )
            ]

    def chunk_order(self, doc_id):
        """Chunk order from the CPT positions when available, else job order."""
        with self.store._db() as db:
            try:
                rows = [
                    row[0]
                    for row in db.execute(
                        """SELECT chunk_id FROM cpt_chunk_positions
                        WHERE doc_id=? AND ordinal IS NOT NULL ORDER BY ordinal""",
                        (doc_id,),
                    )
                ]
            except Exception:  # noqa: BLE001 - a ledger without the CPT tables
                rows = []
            if rows:
                return rows
            return [
                row[0]
                for row in db.execute(
                    "SELECT chunk_id FROM jobs WHERE doc_id=? ORDER BY id",
                    (doc_id,),
                )
            ]

    # --- section: discovery queue
    def take_discovery_job(self):
        with self.store._db(write=True, lane="discovery") as db:
            now = time.time()
            db.execute(
                """UPDATE issue_jobs SET state='failed',token=NULL,error='lease expired'
                WHERE state='running' AND deadline<=? AND attempts>=?""",
                (now, self.max_attempts),
            )
            row = db.execute(
                """SELECT q.*,s.signals AS recall_signals,
                (SELECT j.text FROM jobs j WHERE j.id=q.job_id) AS source_text FROM issue_jobs q
                LEFT JOIN issue_job_recall_signals s USING(job_id) WHERE ((state='queued'
                AND attempts<:cap) OR state='running') AND deadline<=:now
                ORDER BY job_id LIMIT 1"""
                + (" FOR UPDATE OF q SKIP LOCKED" if self.store.postgres else ""),
                {"cap": self.max_attempts, "now": now},
            ).fetchone()
            if row is None:
                return None
            token = uuid4().hex
            db.execute(
                """UPDATE issue_jobs SET state='running',attempts=attempts+1,
                token=?,deadline=? WHERE job_id=?""",
                (token, now + self.lease_seconds, row["job_id"]),
            )
            return {**dict(row), "token": token}

    def renew_discovery_job(self, job):
        with self.store._db(write=True, urgent=True) as db:
            now = time.time()
            return bool(
                db.execute(
                    """UPDATE issue_jobs SET deadline=? WHERE job_id=?
                    AND state='running' AND token=? AND deadline>?""",
                    (now + self.lease_seconds, job["job_id"], job["token"], now),
                ).rowcount
            )

    def settle_discovery_job(self, job, state, error=None):
        with self.store._db(write=True) as db:
            db.execute(
                """UPDATE issue_jobs SET
                state=CASE WHEN :state='failed' AND attempts>=:cap THEN 'failed'
                            WHEN :state='failed' THEN 'queued'
                            ELSE :state END,
                token=NULL,error=:error,
                deadline=CASE WHEN :state='failed' AND attempts<:cap THEN :retry ELSE 0 END,
                attempts=CASE WHEN :state='queued' THEN max(0,attempts-1) ELSE attempts END
                WHERE job_id=:job_id AND state='running' AND token=:token AND deadline>:now""",
                {
                    "state": state,
                    "cap": self.max_attempts,
                    "error": _clip(error, 500),
                    "retry": time.time() + 15,
                    "job_id": job["job_id"],
                    "token": job["token"],
                    "now": time.time(),
                },
            )

    def discovery_counts(self):
        with self.store._db() as db:
            return dict(
                db.execute("SELECT state,count(*) FROM issue_jobs GROUP BY state")
            )

    # --- section: applying a model decision
    @staticmethod
    def _require_lease(db, job):
        if (
            job is not None
            and not db.execute(
                """SELECT 1 FROM issue_jobs WHERE job_id=? AND state='running'
            AND token=? AND deadline>?""",
                (job["job_id"], job["token"], time.time()),
            ).fetchone()
        ):
            raise ValueError("Issue discovery lease is no longer current")

    def apply_discovery(self, decisions, job=None):
        """Apply validated decisions in one transaction; returns touched issue ids."""
        touched: set[int] = set()
        now = time.time()
        with self.store._db(write=True) as db:
            self._require_lease(db, job)
            for decision in decisions:
                target = decision.get("issue_id")
                if (
                    target is not None
                    and not db.execute(
                        "SELECT 1 FROM issue_candidates WHERE id=? AND status IN ('open','promoted')",
                        (target,),
                    ).fetchone()
                ):
                    continue
                if target is None:
                    target = self._candidate_of(db, decision["claim_ids"][0])
                    if target is None:
                        continue
                    title = decision.get("title")
                    if title:
                        db.execute(
                            """UPDATE issue_candidates SET title=?,kind=?,updated_at=?
                            WHERE id=? AND status='open' AND title=''""",
                            (title, decision.get("kind") or "issue", now, target),
                        )
                for claim_id in decision["claim_ids"]:
                    self._move_cluster(db, claim_id, target)
                for claim_id in decision["claim_ids"]:
                    role = decision.get("role") or "assertion"
                    reason = decision.get("reason") or ""
                    if reason:
                        reason = self._grounded_reason(db, claim_id, reason)
                    if role != "assertion":
                        db.execute(
                            """UPDATE issue_members SET role=? WHERE issue_id=?
                            AND claim_id=? AND role IN ('assertion','context')""",
                            (role, target, claim_id),
                        )
                    if reason:
                        db.execute(
                            """UPDATE issue_members SET reason=? WHERE issue_id=?
                            AND claim_id=?""",
                            (reason, target, claim_id),
                        )
                if not any(
                    self._candidate_of(db, cid) == target
                    for cid in decision["claim_ids"]
                ):
                    # A withdrawn, excluded or already-promoted source cannot
                    # write new evidence into an unrelated topic via a ballot.
                    continue
                for evidence in decision.get("decisive") or []:
                    claim_id = self._record_evidence(db, target, evidence, now)
                    if claim_id is not None:
                        db.execute(
                            """UPDATE issue_members SET role=CASE WHEN role='assertion'
                            THEN ? ELSE role END WHERE issue_id=? AND claim_id=?""",
                            (evidence.get("role") or "decision", target, claim_id),
                        )
                touched.add(target)
            db.execute(
                """UPDATE issue_candidates SET status='open' WHERE status='promoting'
                AND NOT EXISTS(SELECT 1 FROM issue_members m WHERE m.issue_id=issue_candidates.id)"""
            )
        return sorted(touched)

    def _candidate_of(self, db, claim_id):
        row = db.execute(
            "SELECT issue_id FROM issue_members WHERE claim_id=?", (claim_id,)
        ).fetchone()
        return row[0] if row else None

    def _move_cluster(self, db, claim_id, target, *, reviewed_claim=None):
        source = self._candidate_of(db, claim_id)
        if source is None or source == target:
            return
        if reviewed_claim is None:
            scopes = """SELECT DISTINCT c.scope FROM issue_members m JOIN claims c
                       ON c.id=m.claim_id WHERE m.issue_id=? AND c.scope!=''"""
            source_scopes = [r[0] for r in db.execute(scopes, (source,))]
            if source_scopes and any(
                distinct_organizational_scope(a, b)
                for (b,) in db.execute(scopes, (target,))
                for a in source_scopes
            ):
                db.execute(
                    """INSERT OR IGNORE INTO issue_membership_reviews(claim_id,candidates,reason)
                       VALUES(?,?,?)""",
                    (
                        claim_id,
                        json.dumps([target]),
                        "两份原文的适用人员或部门不同，需要确认是否为同一事项。",
                    ),
                )
                return
        if db.execute(
            """SELECT 1 FROM issue_members m JOIN issue_membership_reviews r USING(claim_id)
               WHERE m.issue_id=? AND r.claim_id IS NOT ? LIMIT 1""",
            (source, reviewed_claim),
        ).fetchone():
            return
        status = db.execute(
            "SELECT status FROM issue_candidates WHERE id=?", (source,)
        ).fetchone()[0]
        if status == "promoted":
            # Never pull a claim out of a published issue behind its back.
            return
        topic = db.execute(
            "SELECT promoted_topic FROM issue_candidates WHERE id=?", (target,)
        ).fetchone()[0]
        if (
            topic is not None
            and db.execute(
                """SELECT 1 FROM history_members h JOIN issue_members m
            ON m.claim_id=h.claim_id WHERE h.topic_id=? AND h.selected=0
            AND m.issue_id=?""",
                (topic, source),
            ).fetchone()
        ):
            # A reviewer excluded part of this cluster from the target topic.
            return
        db.execute(
            """INSERT OR IGNORE INTO issue_members(issue_id,claim_id,role,reason,created_at)
            SELECT ?,claim_id,role,reason,created_at FROM issue_members WHERE issue_id=?""",
            (target, source),
        )
        db.execute(
            """INSERT OR IGNORE INTO issue_terms(issue_id,claim_id,term)
            SELECT ?,claim_id,term FROM issue_terms WHERE issue_id=?""",
            (target, source),
        )
        db.execute("DELETE FROM issue_terms WHERE issue_id=?", (source,))
        db.execute("DELETE FROM issue_members WHERE issue_id=?", (source,))
        db.execute(
            """UPDATE issue_candidates SET status='merged',merged_into=?,updated_at=?
            WHERE id=?""",
            (target, time.time(), source),
        )

    def _grounded_reason(self, db, claim_id, reason):
        row = db.execute(
            """SELECT j.text FROM claims c JOIN jobs j ON j.id=c.job_id WHERE c.id=?""",
            (claim_id,),
        ).fetchone()
        if row is None:
            return ""
        located = locate_quote(row[0], reason)
        return located or ""

    def _record_evidence(self, db, issue_id, evidence, now):
        chunk_id = evidence["chunk_id"]
        rows = db.execute(
            "SELECT id,doc_id,text FROM jobs WHERE chunk_id=? AND state='done' LIMIT 2",
            (chunk_id,),
        ).fetchall()
        if len(rows) != 1:
            return None
        row = rows[0]
        quote = locate_quote(row["text"], evidence["quote"])
        if quote is None or row["text"].count(quote) != 1:
            return None
        start = row["text"].index(quote)
        subject = _ballot_subject(db, issue_id, quote)
        if not subject:
            return None
        if db.execute(
            """SELECT 1 FROM claims c JOIN history_members m ON m.claim_id=c.id
               WHERE m.selected=0 AND m.topic_id=(
                   SELECT promoted_topic FROM issue_candidates WHERE id=?
               ) AND c.job_id=? AND c.start_offset<? AND c.start_offset+length(c.quote)>?""",
            (issue_id, row["id"], start + len(quote), start),
        ).fetchone():
            return None
        claim_row = db.execute(
            """SELECT c.* FROM claims c WHERE c.job_id=? AND c.start_offset=? AND c.quote=?
               ORDER BY c.id LIMIT 1""",
            (row["id"], start, quote),
        ).fetchone()
        if claim_row is None:
            end = start + len(quote)
            boundaries = "。！？!?；;：:\n\r"
            if (start and row["text"][start - 1] not in boundaries + " \t") or (
                end < len(row["text"])
                and quote[-1] not in boundaries
                and row["text"][end] not in boundaries + " \t"
            ):
                return None
            # Persist the verbatim ballot at its exact source location before
            # it becomes an eligible member for generating the paragraph.
            claim = {
                "subject": subject,
                "predicate": "决定性记录",
                "value": quote,
                "scope": "",
                "quote": quote,
            }
            claim_id = db.execute(
                """INSERT INTO claims(job_id,topic,subject,predicate,value,scope,quote,start_offset)
                   VALUES(?,?,?,?,?,'',?,?)""",
                (
                    row["id"],
                    match_key(claim),
                    subject,
                    claim["predicate"],
                    quote,
                    quote,
                    start,
                ),
            ).lastrowid
            claim["id"] = claim_id
            db.execute(
                "INSERT INTO issue_claim_meta VALUES(?, 'decision', '')", (claim_id,)
            )
            self._index_rows(db, [claim], {claim_id: ("decision", "")})
        else:
            claim_id = claim_row["id"]
            if self._candidate_of(db, claim_id) is None:
                self._index_rows(db, [claim_row], {claim_id: ("decision", "")})
        self._move_cluster(db, claim_id, issue_id)
        if self._candidate_of(db, claim_id) != issue_id:
            return None
        db.execute(
            """INSERT INTO issue_evidence
            (issue_id,doc_id,chunk_id,quote,role,claim_id,created_at)
            VALUES(?,?,?,?,?,?,?) ON CONFLICT(issue_id,chunk_id,quote)
            DO UPDATE SET claim_id=excluded.claim_id WHERE issue_evidence.claim_id IS NULL""",
            (
                issue_id,
                row["doc_id"],
                chunk_id,
                quote,
                evidence.get("role") or "decision",
                claim_id,
                now,
            ),
        )
        return claim_id

    # --- section: promotion
    def promotion_view(self, issue_id, min_docs=1):
        with self.store._db() as db:
            return self._promotion_view(db, issue_id, min_docs)

    @staticmethod
    def _promotion_view(db, issue_id, min_docs):
        candidate = db.execute(
            "SELECT * FROM issue_candidates WHERE id=?", (issue_id,)
        ).fetchone()
        if candidate is None:
            return None
        rows = [
            dict(row)
            for row in db.execute(
                """SELECT m.claim_id,m.role,m.reason,c.subject,c.predicate,c.value,c.quote,c.start_offset,j.id job_id,j.doc_id,
                   p.start+c.start_offset AS document_offset
                FROM issue_members m JOIN claims c ON c.id=m.claim_id
                JOIN jobs j ON j.id=c.job_id
                LEFT JOIN cpt_chunk_positions p USING(doc_id,chunk_id)
                WHERE m.issue_id=? ORDER BY m.claim_id""",
                (issue_id,),
            )
        ]
        docs = len({row["doc_id"] for row in rows})
        # A single discussion or ballot stays as original CPT text. The
        # same sentence extracted in overlapping chunks counts once.
        passages = {(r["doc_id"], r["quote"], r["document_offset"]) for r in rows}
        if docs == 1 and len(passages) > 1:
            # Extraction can split one sentence into a proposal and its reason,
            # or a pilot and an operating detail. It is still one original.
            texts = dict(
                db.execute(
                    "SELECT id,text FROM jobs WHERE id IN (SELECT value FROM json_each(?))",
                    (json.dumps(sorted({r["job_id"] for r in rows})),),
                )
            )
            passages = set()
            sentence_end = re.compile(r"[。！？!?\n]|\.(?=\s|$)")
            for r in rows:
                raw, start = texts[r["job_id"]], r["start_offset"]
                left = max(
                    (m.end() for m in sentence_end.finditer(raw, 0, start)), default=0
                )
                endmark = sentence_end.search(raw, start)
                end = endmark.end() if endmark else len(raw)
                location = r["document_offset"]
                passages.add(
                    (
                        raw[left:end].strip(),
                        None if location is None else location - start + left,
                    )
                )
        decisive = any(row["role"] in DECISIVE_ROLES for row in rows)
        worthy = bool(candidate["title"].strip()) or decisive or docs >= 2
        title = candidate["title"].strip()
        if not title and rows:
            seed = rows[0]
            if seed["predicate"] in {
                "观点",
                "主张",
                "看法",
                "提议",
                "内容",
                "提出",
                "提议内容",
            }:
                title = seed["value"].strip("。")
            else:
                title = f"{seed['subject']}：{seed['predicate']}"
        return {
            "id": candidate["id"],
            "status": candidate["status"],
            "promoted_topic": candidate["promoted_topic"],
            "title": _clip(title, 240),
            "kind": candidate["kind"],
            "members": len(rows),
            "docs": docs,
            "decisive": decisive,
            "ready": (
                candidate["status"] in ("open", "promoting")
                and len(passages) > 1
                and docs >= min_docs
                and worthy
            ),
        }

    @staticmethod
    def _eligible_supplements(db, topic_id, claim_ids):
        if not claim_ids:
            return []
        # Semantic similarity cannot override a separate or unresolved identity
        # decision, an explicit exclusion, or the topic's organizational scope.
        eligible = db.execute(
            """SELECT c.id,c.scope FROM json_each(?) cid JOIN claims c ON c.id=cid.value
               WHERE NOT EXISTS (SELECT 1 FROM history_members m WHERE m.topic_id=?
                   AND m.claim_id=c.id AND m.selected IN (0,1))
               AND NOT EXISTS (SELECT 1 FROM issue_membership_reviews r
               WHERE r.claim_id=c.id AND (r.status!='joined' OR NOT EXISTS (
                   SELECT 1 FROM issue_candidates i WHERE i.id=r.chosen AND i.promoted_topic=?)))
               AND NOT EXISTS (SELECT 1 FROM issue_members m JOIN issue_candidates i ON i.id=m.issue_id
                   WHERE m.claim_id=c.id AND i.status='promoted' AND i.promoted_topic!=?)
               ORDER BY cid.key""",
            (json.dumps(claim_ids), topic_id, topic_id, topic_id),
        ).fetchall()
        if not eligible:
            return []
        scopes = [
            r[0]
            for r in db.execute(
                """SELECT DISTINCT c.scope FROM history_members m JOIN claims c ON c.id=m.claim_id
                WHERE m.topic_id=? AND m.selected=1 AND c.scope!=''""",
                (topic_id,),
            )
        ]
        return [
            cid
            for cid, scope in eligible
            if not any(distinct_organizational_scope(scope, s) for s in scopes)
        ]

    def supplement_sources(self, topic_id, claim_ids):
        """Read only matched original quotes that this topic can still accept."""
        with self.store._db() as db:
            ids = self._eligible_supplements(db, topic_id, claim_ids)
        sources = {r["id"]: r for r in self.verified_claims(ids)}
        return [sources[cid] for cid in ids if cid in sources]

    def topic_supplement_needed(self, topic_id, revision):
        with self.store._db() as db:
            return not db.execute(
                """SELECT 1 FROM topic_supplements
                  WHERE topic_id=? AND revision=? AND state='done'""",
                (topic_id, revision),
            ).fetchone()

    def complete_supplement(self, topic_id, revision, token, claim_ids):
        """Record selection for this lease without starving a multi-page edition."""
        from .generation_store import generation_lease, restart_supplemented_generation

        with self.store._db(write=True) as db:
            if not generation_lease(db, topic_id, revision, token):
                return False
            before = db.execute(
                "SELECT revision FROM history_topics WHERE id=?", (topic_id,)
            ).fetchone()[0]
            self.store._offer(
                db, topic_id, self._eligible_supplements(db, topic_id, claim_ids)
            )
            current = db.execute(
                "SELECT revision FROM history_topics WHERE id=?", (topic_id,)
            ).fetchone()[0]
            added = current != before
            completed = [revision]
            if added and before == revision:
                completed.append(current)
            db.executemany(
                """INSERT OR REPLACE INTO topic_supplements(topic_id,revision,state,attempts,updated_at)
                VALUES(?,?,'done',1,?)""",
                ((topic_id, rev, time.time()) for rev in completed),
            )
            if added and restart_supplemented_generation(db, topic_id):
                return False
            return bool(generation_lease(db, topic_id, revision, token))

    def pending_promotions(self, issue_ids, job):
        """Skip confirmed no-ops; promote still checks the lease and all evidence."""
        with self.store._db() as db:
            db.execute("BEGIN")
            self._require_lease(db, job)
            # New topics require at least two distinct passages. Already linked
            # topics can need just one late source, even after a withdrawal.
            pending = {
                row[0]
                for row in db.execute(
                    """SELECT i.id FROM issue_candidates i
                       WHERE i.id IN (SELECT value FROM json_each(?))
                         AND i.status IN ('open','promoting','promoted')
                         AND ((i.promoted_topic IS NULL AND EXISTS (
                             SELECT 1 FROM issue_members m WHERE m.issue_id=i.id
                             LIMIT 1 OFFSET 1))
                           OR (i.promoted_topic IS NOT NULL AND EXISTS (
                             SELECT 1 FROM issue_members m WHERE m.issue_id=i.id
                             AND NOT EXISTS (SELECT 1 FROM history_members h
                                 WHERE h.topic_id=i.promoted_topic AND h.claim_id=m.claim_id))))""",
                    (json.dumps(issue_ids),),
                )
            }
        return [key for key in issue_ids if key in pending]

    def promote(self, issue_id, min_docs, job=None):
        """Publish a complete source-membership handoff in one transaction."""
        with self.store._db(write=True) as db:
            self._require_lease(db, job)
            candidate = db.execute(
                "SELECT * FROM issue_candidates WHERE id=?", (issue_id,)
            ).fetchone()
            if candidate is None or candidate["status"] not in (
                "promoted",
                "open",
                "promoting",
            ):
                return None
            tid = candidate["promoted_topic"]
            if tid is None:
                view = self._promotion_view(db, issue_id, min_docs)
                if not view["ready"]:
                    return None
                title = view["title"]
                collision = db.execute(
                    "SELECT id FROM history_topics WHERE title=?", (title,)
                ).fetchone()
                # A reviewer may have confirmed a concrete pair before automatic
                # discovery. Reuse its existing paragraph on exact source IDs,
                # even when the newly proposed title is worded differently.
                manual = db.execute(
                    """SELECT DISTINCT l.topic_id FROM issue_members a
                       JOIN cases c ON c.lhs=a.claim_id
                       JOIN history_human_findings f ON f.case_id=c.id
                       JOIN issue_members b ON b.issue_id=a.issue_id AND b.claim_id=c.rhs
                       JOIN history_members l ON l.claim_id=c.lhs AND l.selected=1
                       JOIN history_members r ON r.topic_id=l.topic_id AND r.claim_id=c.rhs AND r.selected=1
                       WHERE a.issue_id=? AND NOT EXISTS
                       (SELECT 1 FROM issue_candidates i WHERE i.promoted_topic=l.topic_id)
                       AND NOT EXISTS (SELECT 1 FROM history_members excluded
                         JOIN issue_members m ON m.claim_id=excluded.claim_id
                         WHERE m.issue_id=a.issue_id AND excluded.topic_id=l.topic_id AND excluded.selected=0)
                       LIMIT 2""",
                    (issue_id,),
                ).fetchall()
                if len(manual) == 1:
                    tid = manual[0][0]
                elif (
                    collision
                    and db.execute(
                        """SELECT 1 FROM history_members h JOIN issue_members m USING(claim_id)
                    WHERE h.topic_id=? AND m.issue_id=? AND h.selected=1
                    AND NOT EXISTS (SELECT 1 FROM issue_candidates WHERE promoted_topic=h.topic_id)""",
                        (collision[0], issue_id),
                    ).fetchone()
                ):
                    tid = collision[0]
                else:
                    original, counter = title, 1
                    while db.execute(
                        "SELECT 1 FROM history_topics WHERE title=?", (title,)
                    ).fetchone():
                        title = f"{original}（事项 {issue_id}-{counter}）"
                        counter += 1
                    tid = db.execute(
                        "INSERT INTO history_topics(title) VALUES(?)", (title,)
                    ).lastrowid
                db.execute(
                    """UPDATE issue_candidates SET status='promoted',promoted_topic=?,updated_at=?
                    WHERE id=?""",
                    (tid, time.time(), issue_id),
                )
            rows = db.execute(
                """SELECT m.claim_id FROM issue_members m WHERE m.issue_id=?
                AND NOT EXISTS(SELECT 1 FROM history_members h WHERE h.topic_id=? AND h.claim_id=m.claim_id)
                ORDER BY m.claim_id""",
                (issue_id, tid),
            ).fetchall()
            if rows:
                self.store._offer(db, tid, [r[0] for r in rows])
            return tid

    def mark_promoted(self, issue_id, topic_id):
        with self.store._db(write=True) as db:
            db.execute(
                """UPDATE issue_candidates SET status='promoted',promoted_topic=?,
                updated_at=? WHERE id=?""",
                (topic_id, time.time(), issue_id),
            )

    # --- section: maintenance
    def prune(self):
        with self.store._db(write=True) as db:
            db.execute(
                """DELETE FROM issue_evidence WHERE chunk_id NOT IN
                (SELECT chunk_id FROM jobs)"""
            )
            removed = db.execute(
                """DELETE FROM issue_candidates WHERE status='open'
                AND NOT EXISTS(SELECT 1 FROM issue_members m
                WHERE m.issue_id=issue_candidates.id)
                AND NOT EXISTS(SELECT 1 FROM issue_evidence e
                WHERE e.issue_id=issue_candidates.id)"""
            ).rowcount
            db.execute(
                "UPDATE issue_candidates SET status='open' WHERE status='promoting'"
            )
            return removed

    def stats(self):
        with self.store._db() as db:
            return {
                "indexed_claims": db.execute(
                    "SELECT count(*) FROM issue_indexed_claims"
                ).fetchone()[0],
                "candidates": dict(
                    db.execute(
                        "SELECT status,count(*) FROM issue_candidates GROUP BY status"
                    )
                ),
                "members": db.execute("SELECT count(*) FROM issue_members").fetchone()[
                    0
                ],
                "evidence": db.execute(
                    "SELECT count(*) FROM issue_evidence"
                ).fetchone()[0],
                "discovery": self.discovery_counts(),
            }

    # --- section: model output validation
    @staticmethod
    def validate_discovery(payload, claim_ids, candidate_ids, chunk_ids):
        """Validate a discovery response; raises ``ValueError`` on bad wire data."""
        if not isinstance(payload, dict):
            raise ValueError("Issue discovery must be a JSON object")
        items = payload.get("assignments")
        allowed_claims = set(claim_ids)
        if not isinstance(items, list) or len(items) > len(allowed_claims) + 8:
            raise ValueError("Invalid issue assignment list")
        seen: set[int] = set()
        decisions = []
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Each issue assignment must be an object")
            ids = item.get("claim_ids")
            if (
                not isinstance(ids, list)
                or not ids
                or len(ids) > 12
                or any(type(i) is not int or i not in allowed_claims for i in ids)
                or len(set(ids)) != len(ids)
                or seen & set(ids)
            ):
                raise ValueError("Invalid or repeated claim ids in issue assignment")
            seen |= set(ids)
            issue_id = item.get("issue_id")
            title = item.get("title")
            if (issue_id is None) == (title is None):
                raise ValueError("Give exactly one of issue_id or title")
            if issue_id is not None and (
                type(issue_id) is not int or issue_id not in candidate_ids
            ):
                raise ValueError("Assignment cites an unregistered issue")
            if title is not None:
                if not isinstance(title, str):
                    raise ValueError("Invalid issue title")
                title = " ".join(title.split())
                if not 2 <= len(title) <= 120:
                    raise ValueError("Issue title must be 2–120 characters")
            role = item.get("role") or "assertion"
            if not isinstance(role, str) or role not in ISSUE_ROLES:
                role = "assertion"
            kind = item.get("kind") or ""
            if not isinstance(kind, str) or (kind and kind not in DECISIVE_ROLES):
                kind = ""
            reason = item.get("reason") or ""
            if not isinstance(reason, str):
                raise ValueError("Invalid issue reason")
            reason = _clip(" ".join(reason.split()), 300)
            decisive = item.get("decisive") or []
            if not isinstance(decisive, list) or len(decisive) > 4:
                raise ValueError("Invalid decisive evidence list")
            evidence = []
            for entry in decisive:
                if not isinstance(entry, dict):
                    raise ValueError("Each decisive entry must be an object")
                chunk_id, quote = entry.get("chunk_id"), entry.get("quote")
                if (
                    chunk_id not in chunk_ids
                    or not isinstance(quote, str)
                    or not quote.strip()
                ):
                    raise ValueError(
                        "Decisive evidence cites an unknown chunk or empty quote"
                    )
                evidence.append(
                    {"chunk_id": chunk_id, "quote": _clip(" ".join(quote.split()), 600)}
                )
            decisions.append(
                {
                    "claim_ids": ids,
                    "issue_id": issue_id,
                    "title": title,
                    "kind": kind,
                    "role": role,
                    "reason": reason,
                    "decisive": evidence,
                }
            )
        return decisions
