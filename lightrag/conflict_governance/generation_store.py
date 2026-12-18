"""Durable, paged evidence snapshots for automatic topic rewrites."""

import json
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS history_generation(
    topic_id INTEGER PRIMARY KEY REFERENCES history_topics ON DELETE CASCADE,
    revision INTEGER NOT NULL, base_revision INTEGER, max_blocks INTEGER NOT NULL,
    incremental INTEGER NOT NULL DEFAULT 0,
    cursor_job INTEGER NOT NULL DEFAULT 0, cursor_claim INTEGER NOT NULL DEFAULT 0,
    page_job INTEGER NOT NULL DEFAULT 0, page_claim INTEGER NOT NULL DEFAULT 0,
    has_more INTEGER NOT NULL DEFAULT 0, checkpoint TEXT,
    FOREIGN KEY(topic_id,base_revision) REFERENCES history_publications
);
-- job_id uniquely identifies the (document, chunk) pair. Keep identities only;
-- the composite key permits resuming in the middle of a claim-heavy chunk.
CREATE TABLE IF NOT EXISTS history_generation_rows(
    topic_id INTEGER NOT NULL REFERENCES history_generation ON DELETE CASCADE,
    job_id INTEGER NOT NULL, claim_id INTEGER NOT NULL,
    PRIMARY KEY(topic_id,job_id,claim_id)
) WITHOUT ROWID;
CREATE UNIQUE INDEX IF NOT EXISTS history_generation_claim
    ON history_generation_rows(topic_id,claim_id);
"""

MAX_PAGE_CLAIMS = 96

# Material frozen for this run = previous publication's membership + delta.
# A report can correctly cite only a small part of its registered membership.
FROZEN_MEMBERS = """SELECT claim_id FROM history_generation_rows WHERE topic_id=:tid
    UNION ALL SELECT m.claim_id FROM history_generation g JOIN history_publication_members m
    ON m.topic_id=g.topic_id AND m.revision=g.base_revision WHERE g.topic_id=:tid"""

COVERED_MEMBERS = """SELECT claim_id FROM history_generation_rows WHERE topic_id=:tid
    AND (job_id,claim_id)<=(:job,:claim)
    UNION ALL SELECT m.claim_id FROM history_generation g JOIN history_publication_members m
    ON m.topic_id=g.topic_id AND m.revision=g.base_revision WHERE g.topic_id=:tid"""


def generation_lease(db, topic_id, revision, token):
    return (
        db.execute(
            """SELECT 1 FROM history_topics t LEFT JOIN history_generation g ON g.topic_id=t.id
        WHERE t.id=? AND coalesce(g.revision,t.revision)=? AND t.token=?
        AND t.state='running' AND t.deadline>?""",
            (topic_id, revision, token, time.time()),
        ).fetchone()
        is not None
    )


def restart_supplemented_generation(db, topic_id):
    removed = db.execute(
        """DELETE FROM history_generation WHERE topic_id=? AND checkpoint IS NULL
        AND base_revision IS NULL AND has_more=0""",
        (topic_id,),
    ).rowcount
    if removed:
        db.execute(
            "UPDATE history_topics SET state='queued',token=NULL,deadline=0 WHERE id=?",
            (topic_id,),
        )
    return bool(removed)


def _safe_base(db, topic_id):
    row = db.execute(
        """SELECT p.revision FROM history_publications p
        WHERE p.topic_id=:tid AND p.valid=1 AND NOT EXISTS (
            SELECT 1 FROM history_generation_rebuild WHERE topic_id=:tid)
        AND EXISTS (SELECT 1 FROM history_publication_members m WHERE m.topic_id=:tid
            AND m.revision=p.revision)
        AND NOT EXISTS (SELECT 1 FROM history_publication_members m WHERE m.topic_id=:tid
            AND m.revision=p.revision AND NOT EXISTS (SELECT 1 FROM history_members h
            WHERE h.topic_id=:tid AND h.claim_id=m.claim_id AND h.selected=1))
        AND NOT EXISTS (
            SELECT 1 FROM history_human_findings f JOIN cases c ON c.id=f.case_id
            JOIN history_members l ON l.topic_id=:tid AND l.claim_id=c.lhs AND l.selected=1
            JOIN history_members r ON r.topic_id=:tid AND r.claim_id=c.rhs AND r.selected=1
            WHERE NOT EXISTS (SELECT 1 FROM json_each(p.report,'$.operator_findings') prior
            WHERE json_extract(prior.value,'$.lhs')=c.lhs AND json_extract(prior.value,'$.rhs')=c.rhs
            AND json_extract(prior.value,'$.conclusion')=f.conclusion))
        ORDER BY p.revision DESC LIMIT 1""",
        {"tid": topic_id},
    ).fetchone()
    return row[0] if row else None


def _set_base(db, topic_id):
    revision = _safe_base(db, topic_id)
    if revision is None:
        return
    db.execute(
        "UPDATE history_generation SET base_revision=? WHERE topic_id=?",
        (revision, topic_id),
    )
    db.execute(
        """DELETE FROM history_generation_rows WHERE topic_id=? AND claim_id IN (
            SELECT claim_id FROM history_publication_members WHERE topic_id=? AND revision=?)""",
        (topic_id, topic_id, revision),
    )


def _start(db, topic_id, max_blocks):
    db.execute(
        """INSERT INTO history_generation(topic_id,revision,max_blocks)
        SELECT id,revision,? FROM history_topics WHERE id=?""",
        (max(1, int(max_blocks)), topic_id),
    )
    # If the page overflows, only materialize uncovered IDs. The base itself
    # is immutable, including when new members join this topic mid-generation.
    overflow = db.execute(
        """SELECT 1 WHERE EXISTS (SELECT 1 FROM (
        SELECT DISTINCT c.job_id FROM history_members m JOIN claims c
        ON c.id=m.claim_id WHERE m.topic_id=? AND m.selected=1 LIMIT 1 OFFSET ?))
        OR EXISTS (SELECT 1 FROM history_members WHERE topic_id=? AND selected=1 LIMIT 1 OFFSET ?)""",
        (topic_id, max_blocks, topic_id, MAX_PAGE_CLAIMS),
    ).fetchone()
    base = _safe_base(db, topic_id) if overflow else None
    db.execute(
        "UPDATE history_generation SET base_revision=? WHERE topic_id=?",
        (base, topic_id),
    )
    db.execute(
        """INSERT INTO history_generation_rows(topic_id,job_id,claim_id)
        SELECT m.topic_id,c.job_id,c.id FROM history_members m JOIN claims c ON c.id=m.claim_id
        WHERE m.topic_id=? AND m.selected=1 AND NOT EXISTS (
        SELECT 1 FROM history_publication_members p WHERE p.topic_id=m.topic_id
        AND p.revision=? AND p.claim_id=m.claim_id)""",
        (topic_id, base),
    )


def _page(db, topic_id):
    from .topic_store import _SOURCE

    g = db.execute(
        "SELECT * FROM history_generation WHERE topic_id=?", (topic_id,)
    ).fetchone()
    cursor = (g["cursor_job"], g["cursor_claim"])
    end = cursor
    ids = []
    blocks = 0
    more = False
    for job, claim in db.execute(
        """SELECT job_id,claim_id FROM history_generation_rows WHERE topic_id=?
        AND (job_id,claim_id)>(?,?) ORDER BY job_id,claim_id LIMIT ?""",
        (topic_id, *cursor, MAX_PAGE_CLAIMS + 1),
    ):
        if not ids or job != end[0]:
            blocks += 1
        if blocks > g["max_blocks"] or len(ids) >= MAX_PAGE_CLAIMS:
            more = True
            break
        ids.append(claim)
        end = (job, claim)
    db.execute(
        "UPDATE history_generation SET page_job=?,page_claim=?,has_more=? WHERE topic_id=?",
        (*end, int(more), topic_id),
    )
    by_id = {
        r["id"]: dict(r)
        for r in db.execute(
            _SOURCE + "WHERE c.id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),),
        )
    }
    findings = db.execute(
        """SELECT c.lhs,c.rhs,f.conclusion FROM cases c JOIN history_human_findings f
        ON f.case_id=c.id WHERE c.lhs IN (SELECT value FROM json_each(?))
        AND c.rhs IN (SELECT value FROM json_each(?)) ORDER BY c.id""",
        (json.dumps(ids), json.dumps(ids)),
    )
    for finding in findings:
        by_id[finding["lhs"]].setdefault("operator_findings", []).append(dict(finding))
    base = g["checkpoint"]
    if base is None and g["base_revision"] is not None:
        base = db.execute(
            "SELECT report FROM history_publications WHERE topic_id=? AND revision=? AND valid=1",
            (topic_id, g["base_revision"]),
        ).fetchone()[0]
    title, error = db.execute(
        "SELECT title,error FROM history_topics WHERE id=?", (topic_id,)
    ).fetchone()
    return {
        "id": topic_id,
        "title": title,
        "previous_error": bool(error),
        "revision": g["revision"],
        "members": [by_id[cid] for cid in ids],
        "base_report": json.loads(base) if base else None,
        "next_cursor": end,
        "has_more": more,
        "incremental": bool(g["incremental"] or base or more),
    }


def _covered_ids(db, topic_id, ids, cursor):
    return [
        r[0]
        for r in db.execute(
            """SELECT CAST(j.value AS INTEGER) FROM json_each(:ids) j
        WHERE EXISTS (SELECT 1 FROM history_generation_rows r WHERE r.topic_id=:tid
            AND r.claim_id=j.value AND (r.job_id,r.claim_id)<=(:job,:claim))
        OR EXISTS (SELECT 1 FROM history_generation g JOIN history_publication_members p
            ON p.topic_id=g.topic_id AND p.revision=g.base_revision
            WHERE g.topic_id=:tid AND p.claim_id=j.value)""",
            {
                "tid": topic_id,
                "ids": json.dumps(ids),
                "job": cursor[0],
                "claim": cursor[1],
            },
        )
    ]


def validated_page(db, topic_id, report, cursor):
    """Load original wording only for verification claims, membership for other cites."""
    from .topic_store import _SOURCE, _apply_findings
    from .topic_writer import validate_topic_report

    ids = set()
    verify = set()
    trusted = {}
    if isinstance(report, dict) and report.get("verifications"):
        prior = db.execute(
            """SELECT json_extract(coalesce(g.checkpoint,p.report),'$.verifications')
            FROM history_generation g LEFT JOIN history_publications p
            ON p.topic_id=g.topic_id AND p.revision=g.base_revision AND p.valid=1
            WHERE g.topic_id=?""",
            (topic_id,),
        ).fetchone()[0]
        trusted = {json.dumps(v, sort_keys=True): v for v in json.loads(prior or "[]")}

    def collect(value):
        if isinstance(value, list):
            for entry in value:
                collect(entry)
        elif isinstance(value, dict):
            for key, entry in value.items():
                if key == "verifications" and isinstance(entry, list):
                    for item in entry:
                        if json.dumps(item, sort_keys=True) not in trusted:
                            collect(item)
                elif key in ("authority_id", "id") and type(entry) is int:
                    verify.add(entry)
                elif key == "evidence_ids" and isinstance(entry, list):
                    ids.update(i for i in entry if type(i) is int)
                elif key == "unverified_pairs" and isinstance(entry, list):
                    for pair in entry:
                        if isinstance(pair, list):
                            ids.update(i for i in pair if type(i) is int)
                else:
                    collect(entry)

    collect(report)
    allowed = _covered_ids(db, topic_id, list(ids | verify), cursor)
    members = {i: {"id": i} for i in allowed}
    for row in db.execute(
        _SOURCE + "WHERE c.id IN (SELECT value FROM json_each(?))",
        (json.dumps(list(verify.intersection(allowed))),),
    ):
        members[row["id"]] = dict(row)
    params = {"tid": topic_id, "job": cursor[0], "claim": cursor[1]}
    count = None
    if isinstance(report, dict) and any(
        isinstance(report.get(field), list) and len(report[field]) > bound
        for field, bound in (
            ("sentences", 128),
            ("current", 128),
            ("gaps", 64),
            ("critique", 64),
        )
    ):
        count = db.execute(
            f"SELECT count(*) FROM ({COVERED_MEMBERS})", params
        ).fetchone()[0]
    checked = validate_topic_report(
        report,
        list(members.values()),
        trusted_verifications=trusted,
        source_count=count,
    )
    findings = db.execute(
        f"""WITH members AS ({COVERED_MEMBERS})
        SELECT c.lhs,c.rhs,h.conclusion FROM history_human_findings h JOIN cases c ON c.id=h.case_id
        WHERE c.lhs IN (SELECT claim_id FROM members) AND c.rhs IN (SELECT claim_id FROM members)
        ORDER BY h.case_id""",
        params,
    )
    _apply_findings(checked, findings)
    return checked


class GenerationStoreMixin:
    def take_topic_generation_window(self, max_concurrent=1, max_blocks=24):
        # An idle poll must never wait behind a writer. Capacity and eligibility
        # are rechecked under the admission lock before a token is granted.
        with self._db() as db:
            if not db.execute(
                """SELECT 1 FROM history_topics WHERE state='queued'
                OR (state='running' AND deadline<=?) LIMIT 1""",
                (time.time(),),
            ).fetchone():
                return None
        if self.postgres:
            # Reserve capacity in a short transaction. Loading sources on an
            # independent transaction must recheck the token after any edit.
            with self._db(write=True, lane="capacity") as db:
                db.execute("SELECT pg_advisory_xact_lock(hashtext(current_schema()),2)")
                lease = self._take_generation_lease(db, max_concurrent)
            if lease is None:
                return None
            tid, token = lease
            with self._db(write=True, lane="prepare") as db:
                if not db.execute(
                    """SELECT 1 FROM history_topics WHERE id=? AND token=?
                       AND state='running' AND deadline>? FOR UPDATE""",
                    (tid, token, time.time()),
                ).fetchone():
                    return None
                return self._prepare_window(db, tid, token, max_blocks)
        with self._db(write=True) as db:
            lease = self._take_generation_lease(db, max_concurrent)
            if lease is None:
                return None
            return self._prepare_window(db, *lease, max_blocks)

    @staticmethod
    def _prepare_window(db, tid, token, max_blocks):
        if not db.execute(
            "SELECT 1 FROM history_generation WHERE topic_id=?", (tid,)
        ).fetchone():
            _start(db, tid, max(1, int(max_blocks)))
        return _page(db, tid), token

    def incremental_topic_generation(self, topic_id, revision, token, max_blocks=24):
        """Switch a token-heavy first page to the latest safe published base."""
        with self._db(write=True) as db:
            if not generation_lease(db, topic_id, revision, token):
                return None
            g = db.execute(
                "SELECT * FROM history_generation WHERE topic_id=?", (topic_id,)
            ).fetchone()
            if g is None:
                return None
            if g["checkpoint"] is None and g["base_revision"] is None:
                _set_base(db, topic_id)
                db.execute(
                    "UPDATE history_generation SET incremental=1,max_blocks=min(max_blocks,?) WHERE topic_id=?",
                    (max(1, int(max_blocks)), topic_id),
                )
            return _page(db, topic_id)

    def checkpoint_topic_generation(
        self, topic_id, revision, token, next_cursor, report, max_blocks=24
    ):
        with self._db(write=True) as db:
            if not generation_lease(db, topic_id, revision, token):
                return None
            g = db.execute(
                "SELECT * FROM history_generation WHERE topic_id=?", (topic_id,)
            ).fetchone()
            if (
                not g
                or not g["has_more"]
                or tuple(next_cursor) != (g["page_job"], g["page_claim"])
            ):
                raise ValueError("Generation page changed; reload before checkpointing")
            checked = validated_page(db, topic_id, report, next_cursor)
            db.execute(
                """UPDATE history_generation SET cursor_job=page_job,cursor_claim=page_claim,
                checkpoint=? WHERE topic_id=?""",
                (json.dumps(checked, ensure_ascii=False), topic_id),
            )
            return _page(db, topic_id)

    def generation_old_sources(self, topic_id, revision, token, ids, limit=24):
        from .topic_store import _SOURCE

        with self._db() as db:
            db.execute("BEGIN")
            if not generation_lease(db, topic_id, revision, token):
                return []
            cursor = db.execute(
                "SELECT cursor_job,cursor_claim FROM history_generation WHERE topic_id=?",
                (topic_id,),
            ).fetchone()
            if cursor is None:
                return []
            ids = list(dict.fromkeys(ids))[: max(0, min(limit, MAX_PAGE_CLAIMS))]
            covered = _covered_ids(db, topic_id, ids, tuple(cursor))
            rows = {
                r["id"]: dict(r)
                for r in db.execute(
                    _SOURCE + "WHERE c.id IN (SELECT value FROM json_each(?))",
                    (json.dumps(covered),),
                )
            }
            return [rows[i] for i in covered]
