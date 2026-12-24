"""Versioned, evidence-bound histories derived from the workspace claim ledger."""

import json
import re
import time
from uuid import uuid4

from .generation_store import (
    FROZEN_MEMBERS,
    GenerationStoreMixin,
    generation_lease,
    validated_page,
)
from .generation_store import (
    SCHEMA as GENERATION_SCHEMA,
)
from .publication_search import published_paragraph, search_publications
from .topic_corrections import SCHEMA as CORRECTION_SCHEMA
from .topic_corrections import corrections_for

TOPIC_SCHEMA = (
    """
CREATE TABLE IF NOT EXISTS history_topics(
    id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL UNIQUE,
    revision INTEGER NOT NULL DEFAULT 1, dirty INTEGER NOT NULL DEFAULT 1,
    draft TEXT, state TEXT NOT NULL DEFAULT 'idle', token TEXT,
    deadline REAL NOT NULL DEFAULT 0, error TEXT
);
CREATE INDEX IF NOT EXISTS history_topics_due ON history_topics(state,deadline,id);
CREATE TABLE IF NOT EXISTS history_members(
    topic_id INTEGER NOT NULL REFERENCES history_topics ON DELETE CASCADE,
    claim_id INTEGER NOT NULL REFERENCES claims ON DELETE CASCADE,
    selected INTEGER NOT NULL, anchor INTEGER NOT NULL,
    PRIMARY KEY(topic_id,claim_id)
);
CREATE INDEX IF NOT EXISTS history_reverse ON history_members(claim_id,selected,topic_id);
CREATE TABLE IF NOT EXISTS history_publications(
    topic_id INTEGER NOT NULL REFERENCES history_topics ON DELETE CASCADE,
    revision INTEGER NOT NULL, report TEXT NOT NULL, actor TEXT NOT NULL,
    created_at REAL NOT NULL, approve_current INTEGER NOT NULL, valid INTEGER NOT NULL,
    PRIMARY KEY(topic_id,revision)
);
CREATE INDEX IF NOT EXISTS history_publications_valid ON history_publications(topic_id) WHERE valid=1;
-- Existing publication rows were all created by the manual publish operation.
-- Automatic history saves can carry a prior human policy approval for the
-- same source snapshot; the AI's own proposed "current" is never approved.
CREATE TABLE IF NOT EXISTS history_auto_saves(
    topic_id INTEGER NOT NULL, revision INTEGER NOT NULL,
    origin TEXT NOT NULL CHECK(origin IN ('ai','existing')),
    current_revision INTEGER,
    PRIMARY KEY(topic_id,revision),
    FOREIGN KEY(topic_id,revision) REFERENCES history_publications ON DELETE CASCADE,
    FOREIGN KEY(topic_id,current_revision) REFERENCES history_publications
);
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS history_human_findings(
    case_id INTEGER PRIMARY KEY REFERENCES cases ON DELETE CASCADE,
    conclusion TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS history_manual_cases(
    case_id INTEGER PRIMARY KEY REFERENCES cases ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS history_verified_cases(
    case_id INTEGER PRIMARY KEY REFERENCES cases ON DELETE CASCADE,
    topic_id INTEGER NOT NULL REFERENCES history_topics ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS history_publication_members(
    topic_id INTEGER NOT NULL, revision INTEGER NOT NULL, claim_id INTEGER NOT NULL,
    PRIMARY KEY(topic_id,revision,claim_id),
    FOREIGN KEY(topic_id,revision) REFERENCES history_publications ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS history_review_queue(
    topic_id INTEGER PRIMARY KEY REFERENCES history_topics ON DELETE CASCADE,
    revision INTEGER NOT NULL
);
CREATE TRIGGER IF NOT EXISTS queue_publication_review AFTER INSERT ON history_publications
WHEN NEW.valid=1 BEGIN
    INSERT OR REPLACE INTO history_review_queue VALUES (NEW.topic_id,NEW.revision);
END;
CREATE TRIGGER IF NOT EXISTS remove_publication_review AFTER UPDATE OF valid ON history_publications
WHEN NEW.valid=0 BEGIN
    DELETE FROM history_review_queue WHERE topic_id=NEW.topic_id AND revision=NEW.revision;
END;
CREATE TABLE IF NOT EXISTS history_rewrite_chunks(
    chunk_id TEXT NOT NULL, topic_id INTEGER NOT NULL REFERENCES history_topics ON DELETE CASCADE,
    PRIMARY KEY(chunk_id,topic_id)
);
CREATE INDEX IF NOT EXISTS history_rewrite_topic ON history_rewrite_chunks(topic_id);
-- Live claim links may be deleted with their evidence. The mask above outlives them.
CREATE TABLE IF NOT EXISTS history_rewrite_links(
    chunk_id TEXT NOT NULL, topic_id INTEGER NOT NULL REFERENCES history_topics ON DELETE CASCADE,
    claim_id INTEGER NOT NULL REFERENCES claims ON DELETE CASCADE,
    PRIMARY KEY(chunk_id,topic_id,claim_id)
);
CREATE INDEX IF NOT EXISTS history_rewrite_claim ON history_rewrite_links(claim_id,chunk_id,topic_id);
CREATE TRIGGER IF NOT EXISTS history_mask_link AFTER INSERT ON history_rewrite_links BEGIN
    INSERT OR IGNORE INTO history_rewrite_chunks(chunk_id,topic_id) VALUES(NEW.chunk_id,NEW.topic_id);
END;
-- Only substantial verbatim spans in the SAME document identify a duplicate
-- evidence block. Linking every hit of a short value would hide unrelated text.
CREATE VIEW IF NOT EXISTS history_overlap_seeds AS
SELECT h.topic_id,c.id claim_id,j.doc_id,j.chunk_id,c.quote FROM claims c
JOIN jobs j ON j.id=c.job_id JOIN history_rewrite_links h ON h.claim_id=c.id AND h.chunk_id=j.chunk_id
WHERE length(replace(replace(replace(replace(c.quote,' ',''),char(9),''),char(10),''),char(13),''))>=12;
CREATE VIEW IF NOT EXISTS history_matching_neighbors AS
SELECT other.chunk_id,s.topic_id,s.claim_id FROM history_overlap_seeds s
JOIN jobs other ON other.doc_id=s.doc_id AND other.chunk_id!=s.chunk_id AND instr(other.text,s.quote)>0;
CREATE TRIGGER IF NOT EXISTS history_mask_new_neighbor AFTER INSERT ON jobs BEGIN
    INSERT OR IGNORE INTO history_rewrite_links(chunk_id,topic_id,claim_id)
    SELECT NEW.chunk_id,s.topic_id,s.claim_id FROM history_overlap_seeds s
    WHERE s.doc_id=NEW.doc_id AND NEW.chunk_id!=s.chunk_id AND instr(NEW.text,s.quote)>0;
END;
CREATE TABLE IF NOT EXISTS history_migrations(name TEXT PRIMARY KEY);
INSERT OR IGNORE INTO history_review_queue SELECT topic_id,revision FROM history_publications
WHERE valid=1 AND NOT EXISTS(SELECT 1 FROM history_migrations WHERE name='review_queue');
INSERT OR IGNORE INTO history_migrations(name) VALUES('review_queue');
-- Older automatic rewrites settled an otherwise unverified case either by
-- citing both parents or by translating a moderator's explicit defer into
-- merge. Reopen those identifiable outcomes, preserving the original audit
-- events and human rulings. The replacement draft is generated normally.
CREATE TEMP TABLE legacy_reopen(case_id INTEGER PRIMARY KEY);
INSERT INTO legacy_reopen SELECT c.id FROM cases c WHERE c.status='resolved'
AND c.action='merge' AND NOT EXISTS(SELECT 1 FROM history_migrations WHERE name='verification_v1')
AND ((c.actor IN ('AI 自动改写','系统启用已有改写') AND c.rationale LIKE '%已在沿革正文引用本案双方证据%')
     OR (c.actor='AI 辩论自动裁决' AND c.rationale LIKE '%未能确定唯一口径，按历史分歧保留%'));
INSERT INTO decisions(case_id,action,actor,rationale,merged_text,decided_at)
SELECT case_id,'defer','AI 证据核对','旧版整理稿引用了双方原文，仍需核实裁决依据。','',strftime('%s','now')
FROM legacy_reopen;
UPDATE cases SET status='open',action='defer',actor='AI 证据核对',merged_text='',
rationale='旧版整理稿引用了双方原文，仍需核实裁决依据。'
WHERE id IN (SELECT case_id FROM legacy_reopen);
UPDATE history_topics SET revision=revision+1,dirty=1,state='queued',token=NULL,deadline=0,error=NULL
WHERE id IN (SELECT l.topic_id FROM legacy_reopen o JOIN cases c ON c.id=o.case_id
JOIN history_members l ON l.claim_id=c.lhs JOIN history_members r ON r.claim_id=c.rhs
AND r.topic_id=l.topic_id WHERE l.selected=1 AND r.selected=1);
DROP TABLE legacy_reopen;
INSERT OR IGNORE INTO history_migrations(name) VALUES('verification_v1');
CREATE TABLE IF NOT EXISTS history_generation_rebuild(
    topic_id INTEGER PRIMARY KEY REFERENCES history_topics ON DELETE CASCADE
);
-- On upgrades from before the publication member ledger, the backfill below
-- can infer coverage from today's selections. Rebuild that first edition from
-- original evidence before using it as an incremental base.
INSERT OR IGNORE INTO history_generation_rebuild SELECT DISTINCT topic_id
FROM history_publications WHERE valid=1 AND NOT EXISTS (
    SELECT 1 FROM history_migrations WHERE name='publication_members');
INSERT OR IGNORE INTO history_publication_members(topic_id,revision,claim_id)
SELECT p.topic_id,p.revision,m.claim_id FROM history_publications p
JOIN history_members m ON m.topic_id=p.topic_id AND m.selected=1
WHERE p.valid=1 AND NOT EXISTS (SELECT 1 FROM history_migrations WHERE name='publication_members');
INSERT OR IGNORE INTO history_publication_members(topic_id,revision,claim_id)
SELECT p.topic_id,p.revision,citation.value FROM history_publications p,json_tree(p.report) field
JOIN json_each(CASE WHEN field.key='evidence_ids' AND field.type='array' THEN field.value END) citation
WHERE NOT EXISTS (SELECT 1 FROM history_migrations WHERE name='publication_members');
INSERT OR IGNORE INTO history_migrations(name) VALUES('publication_members');
-- A former per-issue 100-member limit kept overflow evidence unprocessed.
UPDATE history_topics SET revision=revision+1,dirty=1,state='queued',token=NULL,deadline=0,error=NULL
WHERE EXISTS(SELECT 1 FROM history_members m WHERE m.topic_id=history_topics.id AND selected=-1);
UPDATE history_members SET selected=1 WHERE selected=-1;
INSERT OR IGNORE INTO history_rewrite_links(chunk_id,topic_id,claim_id)
SELECT j.chunk_id,t.id,c.id FROM history_topics t
JOIN history_members m ON m.topic_id=t.id AND m.selected!=0
JOIN claims c ON c.id=m.claim_id JOIN jobs j ON j.id=c.job_id
WHERE NOT EXISTS (SELECT 1 FROM history_migrations WHERE name='rewrite_links') AND
      (t.draft IS NOT NULL OR EXISTS(SELECT 1 FROM history_publications p WHERE p.topic_id=t.id) OR
       EXISTS(SELECT 1 FROM history_rewrite_chunks h WHERE h.topic_id=t.id));
-- Past publications can cite a source which has since been deselected.
INSERT OR IGNORE INTO history_rewrite_links(chunk_id,topic_id,claim_id)
SELECT j.chunk_id,p.topic_id,c.id FROM history_publications p, json_tree(p.report) field
JOIN json_each(CASE WHEN field.key='evidence_ids' AND field.type='array' THEN field.value END) citation
JOIN claims c ON c.id=citation.value JOIN jobs j ON j.id=c.job_id
WHERE NOT EXISTS (SELECT 1 FROM history_migrations WHERE name='rewrite_links');
INSERT OR IGNORE INTO history_rewrite_links SELECT chunk_id,topic_id,claim_id FROM history_matching_neighbors
WHERE NOT EXISTS (SELECT 1 FROM history_migrations WHERE name='rewrite_links');
INSERT OR IGNORE INTO history_migrations(name) VALUES('rewrite_links');
COMMIT;
"""
    + CORRECTION_SCHEMA
    + GENERATION_SCHEMA
)

# Source context helps distinguish a retrospective date from a meeting date.
# Quote and offset still point to the original, unmodified chunk.
_SOURCE = """SELECT c.id,c.subject,c.predicate,c.scope,c.value,c.quote,c.start_offset,
       j.doc_id,j.chunk_id,j.file_path,
       substr(j.text,max(1,c.start_offset-399),length(c.quote)+800) AS context
       FROM claims c JOIN jobs j ON c.job_id=j.id """
_MEMBERS = (
    _SOURCE
    + """JOIN history_members m ON m.claim_id=c.id
       WHERE m.topic_id=? AND m.selected=1 ORDER BY c.id"""
)
_LIMIT = 100


def _ids(values):
    values = list(values)
    if any(type(i) is not int or i < 1 for i in values):
        raise ValueError("Expected positive integer evidence IDs")
    return list(dict.fromkeys(values))


def _terms(query):
    """Specific words and literal substrings only; candidate hits need human review."""
    words = re.findall(r"[\u3400-\u9fff]{2,}|[a-zA-Z][a-zA-Z0-9_-]{2,}", query.lower())
    terms = list(words)
    for word in words:
        if len(word) > 4 and re.match(r"[\u3400-\u9fff]", word):
            terms.extend(word[n : n + 3] for n in range(0, len(word) - 2, 2))
    return list(dict.fromkeys(terms))[:20]


def _publications(db, topic_id):
    return [
        {
            **r,
            "report": json.loads(r["report"]),
            "valid": bool(r["valid"]),
            "approve_current": bool(r["approve_current"]),
        }
        for r in db.execute(
            """SELECT p.*, COALESCE(a.origin,'human') origin,
                CASE WHEN p.approve_current=1 THEN p.revision ELSE a.current_revision END current_revision
                FROM history_publications p LEFT JOIN history_auto_saves a USING(topic_id,revision)
                WHERE p.topic_id=? ORDER BY p.revision DESC""",
            (topic_id,),
        )
    ]


def _topic(db, topic_id):
    row = db.execute("SELECT * FROM history_topics WHERE id=?", (topic_id,)).fetchone()
    if row is None:
        raise KeyError(topic_id)
    members = [dict(r) for r in db.execute(_MEMBERS, (topic_id,))]
    by_id = {m["id"]: m for m in members}
    for finding in _human_findings(db, topic_id):
        by_id[finding["lhs"]].setdefault("operator_findings", []).append(dict(finding))
    history = _publications(db, topic_id)
    corrections = corrections_for(db, topic_id)
    latest = history[0] if history else {}
    verification = "unpublished"
    if latest.get("valid"):
        ids = sorted(
            {i for line in latest["report"]["sentences"] for i in line["evidence_ids"]}
        )
        states = db.execute(
            """WITH cited(id) AS (SELECT value FROM json_each(?))
            SELECT status,action FROM cases WHERE lhs IN (SELECT id FROM cited)
            AND rhs IN (SELECT id FROM cited)""",
            (json.dumps(ids),),
        ).fetchall()
        if latest["report"].get("unverified_pairs") or any(
            r["status"] == "open" for r in states
        ):
            verification = "needs_review"
        elif latest["report"].get("verifications") or latest["report"].get(
            "operator_findings"
        ):
            verification = "verified"
        else:
            verification = "recorded"
    return {
        "id": row["id"],
        "title": row["title"],
        "revision": row["revision"],
        "corrections": corrections,
        "merged_into": next(
            (
                e["target_topic_id"]
                for e in corrections
                if e["action"] == "merge" and e["source_topic_id"] == topic_id
            ),
            None,
        ),
        "dirty": bool(row["dirty"]),
        "draft": json.loads(row["draft"]) if row["draft"] else None,
        "generation_status": row["state"],
        "verification_status": verification,
        "error": row["error"],
        "members": members,
        "history": history,
        "published": latest.get("report"),
        "published_valid": latest.get("valid", False),
        "approved_current": bool(latest.get("valid") and latest.get("approve_current")),
    }


def _human_findings(db, topic_id):
    return db.execute(
        """SELECT c.lhs,c.rhs,h.conclusion FROM history_human_findings h
           JOIN cases c ON c.id=h.case_id JOIN history_members l ON l.claim_id=c.lhs
           JOIN history_members r ON r.topic_id=l.topic_id AND r.claim_id=c.rhs
           WHERE l.topic_id=? AND l.selected=1 AND r.selected=1 ORDER BY h.case_id""",
        (topic_id,),
    )


def _apply_findings(checked, findings):
    for finding in findings:
        lhs, rhs, conclusion = finding
        checked.setdefault("operator_findings", []).append(dict(finding))
        if not any(line["text"] == conclusion for line in checked["sentences"]):
            checked["sentences"].append(
                {"text": conclusion, "evidence_ids": [lhs, rhs]}
            )
        if "unverified_pairs" in checked:
            checked["unverified_pairs"] = [
                p for p in checked["unverified_pairs"] if p != [lhs, rhs]
            ]


def _cover_topic_chunks(db, topic_id):
    # Preserve the raw ID even if the claim or job is later deleted. A stale
    # vector/graph hit then remains masked while sources are being rebuilt.
    db.execute(
        """INSERT OR IGNORE INTO history_rewrite_links(chunk_id,topic_id,claim_id)
        SELECT j.chunk_id,m.topic_id,c.id FROM history_members m
        JOIN claims c ON c.id=m.claim_id JOIN jobs j ON j.id=c.job_id
        WHERE m.topic_id=? AND m.selected!=0""",
        (topic_id,),
    )
    db.execute(
        """INSERT OR IGNORE INTO history_rewrite_links(chunk_id,topic_id,claim_id)
        SELECT chunk_id,topic_id,claim_id FROM history_matching_neighbors WHERE topic_id=?""",
        (topic_id,),
    )


def _cover_added_chunks(db, topic_id, ids_sql, params):
    db.execute(
        f"""INSERT OR IGNORE INTO history_rewrite_links(chunk_id,topic_id,claim_id)
        SELECT j.chunk_id,m.topic_id,m.claim_id FROM history_members m
        JOIN claims c ON c.id=m.claim_id JOIN jobs j ON j.id=c.job_id
        WHERE m.topic_id=? AND m.selected=1 AND m.claim_id IN ({ids_sql})""",
        (topic_id, *params),
    )
    db.execute(
        f"""INSERT OR IGNORE INTO history_rewrite_links(chunk_id,topic_id,claim_id)
        SELECT chunk_id,topic_id,claim_id FROM history_matching_neighbors WHERE topic_id=?
        AND claim_id IN ({ids_sql})""",
        (topic_id, *params),
    )


def _reopen_verifications(db, topic_id, retaining=()):
    rows = db.execute(
        """SELECT c.id,c.lhs,c.rhs FROM history_verified_cases v JOIN cases c ON c.id=v.case_id
        WHERE v.topic_id=?""",
        (topic_id,),
    ).fetchall()
    for row in rows:
        if (row["lhs"], row["rhs"]) in retaining:
            continue
        reason = "核实依据已撤回或本版不再支持原裁决，等待复核。"
        db.execute("DELETE FROM history_verified_cases WHERE case_id=?", (row["id"],))
        if db.execute(
            """UPDATE cases SET status='open',action='defer',actor='AI 证据核对',
               rationale=?,merged_text='' WHERE id=? AND status='resolved' AND NOT EXISTS
               (SELECT 1 FROM history_manual_cases WHERE case_id=?)""",
            (reason, row["id"], row["id"]),
        ).rowcount:
            db.execute(
                """INSERT INTO decisions(case_id,action,actor,rationale,merged_text,decided_at)
                VALUES(?,'defer','AI 证据核对',?,'',?)""",
                (row["id"], reason, time.time()),
            )


def _invalidate(db, topic_id, *, revoke=True, appended=None):
    """Fence stale writers. Withdrawals/exclusions also revoke the active edition."""
    if db.execute(
        "SELECT 1 FROM history_rewrite_chunks WHERE topic_id=? LIMIT 1", (topic_id,)
    ).fetchone():
        if appended is None:
            _cover_topic_chunks(db, topic_id)
        else:
            _cover_added_chunks(
                db,
                topic_id,
                "SELECT value FROM json_each(?)",
                (json.dumps(list(appended)),),
            )
    if (
        appended is not None
        and db.execute(
            "SELECT 1 FROM history_generation WHERE topic_id=?", (topic_id,)
        ).fetchone()
    ):
        # Advance the editable topic revision and keep the in-flight edition's
        # independent lease. Finalization will queue exactly one successor.
        db.execute(
            """UPDATE history_topics SET revision=revision+1,dirty=1,draft=NULL,
            state=CASE WHEN state='running' THEN state ELSE 'queued' END,error=NULL WHERE id=?""",
            (topic_id,),
        )
        return
    db.execute("DELETE FROM history_generation WHERE topic_id=?", (topic_id,))
    if appended is None:
        db.execute(
            "INSERT OR IGNORE INTO history_generation_rebuild VALUES(?)", (topic_id,)
        )
    db.execute(
        """UPDATE history_topics SET revision=revision+1, dirty=1, draft=NULL,
        state=CASE WHEN EXISTS(SELECT 1 FROM history_members WHERE topic_id=? AND selected=1)
        THEN 'queued' ELSE 'idle' END, token=NULL, deadline=0, error=NULL WHERE id=?""",
        (topic_id, topic_id),
    )
    if revoke:
        _reopen_verifications(db, topic_id)
        db.execute(
            "UPDATE history_publications SET valid=0 WHERE topic_id=? AND valid=1",
            (topic_id,),
        )


def _check_revision(topic, revision):
    if topic.get("merged_into") is not None:
        raise ValueError("该议题已归并，请在目标议题操作。")
    if topic["revision"] != revision:
        raise ValueError("Topic changed; reload its sources and revision")


def _publish_saved_report(
    db, topic_id, actor, approve_current, origin, *, frozen=False
):
    # Ingesting additional evidence leaves the old narrative searchable until
    # a replacement commits. A human policy approval only carries across the
    # identical source set.
    current_revision = None
    publication_members = (
        FROZEN_MEMBERS
        if frozen
        else ("SELECT claim_id FROM history_members WHERE topic_id=:tid AND selected=1")
    )
    if origin != "human":
        previous = db.execute(
            f"""WITH members AS ({publication_members})
            SELECT CASE WHEN p.approve_current=1 THEN p.revision ELSE a.current_revision END
            FROM history_publications p LEFT JOIN history_auto_saves a USING(topic_id,revision)
            WHERE p.topic_id=:tid AND p.valid=1
            AND NOT EXISTS (SELECT 1 FROM history_generation_rebuild WHERE topic_id=:tid)
            AND NOT EXISTS (
                SELECT claim_id FROM members
                EXCEPT SELECT claim_id FROM history_publication_members
                       WHERE topic_id=p.topic_id AND revision=p.revision)
            AND NOT EXISTS (
                SELECT claim_id FROM history_publication_members WHERE topic_id=p.topic_id AND revision=p.revision
                EXCEPT SELECT claim_id FROM members)""",
            {"tid": topic_id},
        ).fetchone()
        if previous:
            current_revision = previous[0]
    db.execute(
        "UPDATE history_publications SET valid=0 WHERE topic_id=? AND valid=1",
        (topic_id,),
    )
    db.execute(
        """INSERT INTO history_publications(topic_id,revision,report,actor,created_at,approve_current,valid)
        SELECT id,revision,draft,?,?,?,1 FROM history_topics WHERE id=?""",
        (actor, time.time(), int(approve_current), topic_id),
    )
    current_report = json.loads(
        db.execute(
            "SELECT draft FROM history_topics WHERE id=?", (topic_id,)
        ).fetchone()[0]
    )
    _reopen_verifications(
        db,
        topic_id,
        {
            tuple(sorted(a["id"] for a in v["accounts"]))
            for v in current_report.get("verifications", [])
        },
    )
    db.execute(
        f"""WITH members AS ({publication_members})
        INSERT INTO history_publication_members(topic_id,revision,claim_id)
        SELECT t.id,t.revision,m.claim_id FROM history_topics t CROSS JOIN members m WHERE t.id=:tid""",
        {"tid": topic_id},
    )
    db.execute("DELETE FROM history_generation_rebuild WHERE topic_id=?", (topic_id,))
    if origin != "human":
        db.execute(
            """INSERT INTO history_auto_saves(topic_id,revision,origin,current_revision)
            SELECT id,revision,?,? FROM history_topics WHERE id=?""",
            (origin, current_revision, topic_id),
        )


class TopicStoreMixin(GenerationStoreMixin):
    def topic_from_case(self, case_id):
        """Atomically reuse an associated topic or enqueue a new case-based topic."""
        with self._db(write=True) as db:
            case = db.execute(
                "SELECT lhs,rhs FROM cases WHERE id=?", (case_id,)
            ).fetchone()
            if case is None:
                raise KeyError(case_id)
            existing = db.execute(
                """SELECT t.id FROM history_topics t
                   JOIN history_members l ON l.topic_id=t.id AND l.claim_id=? AND l.selected=1
                   JOIN history_members r ON r.topic_id=t.id AND r.claim_id=? AND r.selected=1
                   WHERE NOT EXISTS (SELECT 1 FROM history_topic_corrections c
                     WHERE c.action='merge' AND c.source_topic_id=t.id)
                   ORDER BY t.id DESC LIMIT 1""",
                tuple(case),
            ).fetchone()
            if existing:
                return _topic(db, existing[0])
            claim = self._claim(db, case["lhs"])
            title = f"{claim['subject']} · {claim['predicate']}（案件 #{case_id}）"[
                :300
            ]
            db.execute(
                "INSERT OR IGNORE INTO history_topics(title) VALUES(?)", (title,)
            )
            topic_id = db.execute(
                "SELECT id FROM history_topics WHERE title=?", (title,)
            ).fetchone()[0]
            self._offer(db, topic_id, list(case), anchor=True)
            return _topic(db, topic_id)

    def create_topic(self, title, case_id=None):
        title = title.strip()
        if not 1 <= len(title) <= 300:
            raise ValueError("Provide a topic title of 1–300 characters")
        with self._db(write=True) as db:
            case = None
            if case_id is not None:
                case = db.execute(
                    "SELECT lhs,rhs FROM cases WHERE id=?", (case_id,)
                ).fetchone()
                if case is None:
                    raise KeyError(case_id)
            db.execute(
                "INSERT OR IGNORE INTO history_topics(title) VALUES(?)", (title,)
            )
            topic_id = db.execute(
                "SELECT id FROM history_topics WHERE title=?", (title,)
            ).fetchone()[0]
            if case:
                self._offer(db, topic_id, list(case), anchor=True)
            return _topic(db, topic_id)

    def topics_for_case(self, case_id):
        """Find histories currently covering both pieces of case evidence."""
        with self._db() as db:
            db.execute("BEGIN")
            case = db.execute(
                "SELECT lhs,rhs FROM cases WHERE id=?", (case_id,)
            ).fetchone()
            if case is None:
                raise KeyError(case_id)
            rows = db.execute(
                """SELECT t.id, t.title, COALESCE(p.report, CASE WHEN t.dirty=0 AND t.state='ready'
                    THEN t.draft END) AS draft FROM history_topics t
                    LEFT JOIN history_publications p ON p.topic_id=t.id AND p.valid=1
                    JOIN history_members l ON l.topic_id=t.id AND l.selected=1
                    JOIN history_members r ON r.topic_id=t.id AND r.selected=1
                    WHERE l.claim_id=? AND r.claim_id=?
                    ORDER BY t.id DESC""",
                (case["lhs"], case["rhs"]),
            )
            result = []
            for row in rows:
                report = json.loads(row["draft"]) if row["draft"] else {}
                focus = report.get("focus") or {}
                result.append(
                    {
                        "id": row["id"],
                        "title": row["title"],
                        "focus_kind": focus.get("kind"),
                        "focus_question": focus.get("question"),
                        "summary_text": "".join(
                            line["text"] for line in report["sentences"]
                        )
                        if report
                        else None,
                    }
                )
            return result

    def topics(self):
        with self._db() as db:
            return [
                dict(r)
                for r in db.execute("""SELECT t.id,t.title,t.revision,t.dirty,
                t.state AS generation_status, t.error,
                (SELECT target_topic_id FROM history_topic_corrections e WHERE e.action='merge' AND e.source_topic_id=t.id) merged_into,
                json_extract(t.draft,'$.focus.kind') AS focus_kind,
                json_extract(t.draft,'$.focus.question') AS focus_question,
                (SELECT count(*) FROM history_members m WHERE m.topic_id=t.id AND selected=1) member_count,
                EXISTS(SELECT 1 FROM history_publications p WHERE p.topic_id=t.id AND valid=1) published_valid
                FROM history_topics t ORDER BY t.id DESC""")
            ]

    def topic(self, topic_id):
        with self._db() as db:
            db.execute("BEGIN")
            return _topic(db, topic_id)

    def set_topic_members(self, topic_id, claim_ids, revision=None):
        ids = _ids(claim_ids)
        with self._db(write=True) as db:
            topic = _topic(db, topic_id)
            _check_revision(topic, topic["revision"] if revision is None else revision)
            old_ids = {m["id"] for m in topic["members"]}
            new_ids = set(ids)
            if old_ids != new_ids:
                for claim_id in ids:
                    if not db.execute(
                        "SELECT 1 FROM claims WHERE id=?", (claim_id,)
                    ).fetchone():
                        raise ValueError("One or more claims no longer exist")
                # Keep explicit exclusions so later discovery cannot undo a human edit.
                db.execute(
                    "UPDATE history_members SET selected=0,anchor=0 WHERE topic_id=?",
                    (topic_id,),
                )
                db.executemany(
                    """INSERT INTO history_members VALUES(?,?,1,1)
                    ON CONFLICT(topic_id,claim_id) DO UPDATE SET selected=1,anchor=1""",
                    ((topic_id, i) for i in ids),
                )
                _invalidate(
                    db,
                    topic_id,
                    revoke=not old_ids.issubset(new_ids),
                    appended=new_ids - old_ids if old_ids.issubset(new_ids) else None,
                )
            return _topic(db, topic_id)

    @staticmethod
    def _offer(db, topic_id, claim_ids, *, anchor=False):
        if db.execute(
            "SELECT 1 FROM history_topic_corrections WHERE action='merge' AND source_topic_id=?",
            (topic_id,),
        ).fetchone():
            return
        claim_ids = list(claim_ids)
        added = db.executemany(
            """INSERT OR IGNORE INTO history_members
               SELECT ?,id,1,? FROM claims WHERE id=?""",
            ((topic_id, int(anchor), cid) for cid in claim_ids),
        ).rowcount
        if added:
            _invalidate(db, topic_id, revoke=False, appended=claim_ids)

    def offer_topic_claims(self, topic_id, claim_ids):
        with self._db(write=True) as db:
            if not db.execute(
                "SELECT 1 FROM history_topics WHERE id=?", (topic_id,)
            ).fetchone():
                raise KeyError(topic_id)
            self._offer(db, topic_id, _ids(claim_ids))
            return _topic(db, topic_id)

    def _match_new_topic_claims(self, db, job_id):
        # Only original/human-confirmed anchors supply match keys. A chain of automatic
        # near-neighbours must not broaden a policy topic with every newly ingested file.
        matches = db.execute(
            """SELECT DISTINCT t.id topic_id,n.id claim_id FROM claims n
            JOIN history_topics t ON
            (length(t.title)>=4 AND instr(lower(n.quote),lower(t.title))>0) OR EXISTS(
                SELECT 1 FROM history_members m JOIN claims a ON a.id=m.claim_id
                WHERE m.topic_id=t.id AND m.selected=1 AND m.anchor=1 AND
                (a.topic=n.topic OR (length(a.subject)>=5 AND instr(lower(n.quote),lower(a.subject))>0)))
            WHERE n.job_id=? ORDER BY t.id,n.id""",
            (job_id,),
        )
        grouped = {}
        for row in matches:
            grouped.setdefault(row["topic_id"], []).append(row["claim_id"])
        for tid, ids in grouped.items():
            self._offer(db, tid, ids)

    def topic_ids_for_chunks(self, chunk_ids):
        chunk_ids = list(dict.fromkeys(chunk_ids))[:100]
        with self._db() as db:
            return [
                r[0]
                for r in db.execute(
                    """SELECT DISTINCT m.topic_id FROM jobs j
                JOIN claims c ON c.job_id=j.id JOIN history_members m ON m.claim_id=c.id
                WHERE m.selected=1 AND j.chunk_id IN (SELECT value FROM json_each(?))
                ORDER BY m.topic_id""",
                    (json.dumps(chunk_ids),),
                )
            ]

    def claims_for_job(self, job_id):
        with self._db() as db:
            return [
                dict(r)
                for r in db.execute(
                    _SOURCE + "WHERE c.job_id=? ORDER BY c.id", (job_id,)
                )
            ]

    def topic_candidates(self, topic_id, chunk_ids=(), query=""):
        with self._db() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT title FROM history_topics WHERE id=?", (topic_id,)
            ).fetchone()
            if not row:
                raise KeyError(topic_id)
            terms = _terms(query.strip() or row["title"])
            chunks = list(dict.fromkeys(chunk_ids))[:100]
            pool = None
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='issue_terms'"
            ).fetchone():
                from .candidate_pool import indexed_candidates

                pool = indexed_candidates(
                    db, topic_id, chunks, query.strip() or row["title"]
                )
            # Legacy databases with no issue index use their pre-existing
            # lexical search until the continuous discovery service starts.
            restriction = (
                "c.id IN (SELECT value FROM json_each(:pool)) AND "
                if pool is not None
                else ""
            )
            decisive = (
                " OR id IN (SELECT claim_id FROM issue_claim_meta WHERE role IN "
                "('decision','approval','withdrawal') AND claim_id IN (SELECT value FROM json_each(:pool)))"
                if pool is not None
                else ""
            )
            # Include old supplements that never appeared in a pair conflict. Combine
            # exact keys, direct search words and vector-hit chunks; seed cases are
            # already visible in the member panel and must not use the candidate budget.
            rows = db.execute(
                f"""WITH ranked AS (
                SELECT c.id,
                    EXISTS(SELECT 1 FROM history_members m WHERE m.topic_id=:tid AND
                        m.claim_id=c.id AND m.selected=-1) AS overflow,
                    (SELECT count(*) FROM json_each(:terms) s WHERE
                       instr(lower(c.subject||' '||c.predicate||' '||c.value||' '||c.scope||' '||c.quote),s.value)>0) terms,
                    EXISTS(SELECT 1 FROM history_members m JOIN claims a ON a.id=m.claim_id
                        WHERE m.topic_id=:tid AND m.selected=1 AND m.anchor=1 AND a.topic=c.topic) exact,
                    (SELECT min(CAST(v.key AS INTEGER)) FROM json_each(:chunks) v WHERE v.value=j.chunk_id) vrank
                FROM claims c JOIN jobs j ON j.id=c.job_id
                WHERE {restriction}NOT EXISTS(SELECT 1 FROM history_members m WHERE m.topic_id=:tid
                    AND m.claim_id=c.id AND m.selected IN (0,1)))
                SELECT id FROM ranked WHERE terms>0 OR exact OR vrank IS NOT NULL OR overflow
                {decisive}
                ORDER BY overflow DESC, terms+exact*4+(vrank IS NOT NULL)*3 DESC,vrank ASC,id DESC LIMIT :lim""",
                {
                    "terms": json.dumps(terms),
                    "tid": topic_id,
                    "chunks": json.dumps(chunks),
                    "lim": _LIMIT,
                    "pool": pool,
                },
            )
            ranked = [r[0] for r in rows]
            if not ranked:
                return []
            sources = {
                r["id"]: dict(r)
                for r in db.execute(
                    _SOURCE + "WHERE c.id IN (SELECT value FROM json_each(?))",
                    (json.dumps(ranked),),
                )
            }
            return [sources[key] for key in ranked]

    def request_topic_generation(self, topic_id):
        with self._db(write=True) as db:
            topic = _topic(db, topic_id)
            if not topic["members"]:
                raise ValueError("Select at least one source")
            db.execute(
                """UPDATE history_topics SET state='queued',error=NULL
                WHERE id=? AND state IN ('idle','failed','ready')""",
                (topic_id,),
            )
            return _topic(db, topic_id)

    def _take_generation_lease(self, db, max_concurrent):
        now = time.time()
        if (
            db.execute(
                "SELECT count(*) FROM history_topics WHERE state='running' AND deadline>?",
                (now,),
            ).fetchone()[0]
            >= max_concurrent
        ):
            return None
        row = db.execute(
            """SELECT id FROM history_topics WHERE state='queued'
                OR (state='running' AND deadline<=?) ORDER BY id LIMIT 1"""
            + (" FOR UPDATE SKIP LOCKED" if self.postgres else ""),
            (now,),
        ).fetchone()
        if row is None:
            return None
        token = uuid4().hex
        db.execute(
            "UPDATE history_topics SET state='running',token=?,deadline=? WHERE id=?",
            (token, now + self.lease_seconds, row[0]),
        )
        return row[0], token

    def take_topic_generation(self, max_concurrent=1):
        with self._db(write=True) as db:
            lease = self._take_generation_lease(db, max_concurrent)
            if lease is None:
                return None
            topic_id, token = lease
            db.execute("DELETE FROM history_generation WHERE topic_id=?", (topic_id,))
            return _topic(db, topic_id), token

    def renew_topic_generation(self, topic_id, token):
        with self._db(write=True, urgent=True) as db:
            now = time.time()
            return bool(
                db.execute(
                    """UPDATE history_topics SET deadline=?
                WHERE id=? AND token=? AND deadline>?""",
                    (now + self.lease_seconds, topic_id, token, now),
                ).rowcount
            )

    def finish_topic_generation(self, topic_id, revision, token, report):
        with self._db(write=True) as db:
            if not generation_lease(db, topic_id, revision, token):
                return False
            snapshot = db.execute(
                """SELECT g.*,t.revision!=g.revision followup FROM history_generation g
                JOIN history_topics t ON t.id=g.topic_id WHERE g.topic_id=?""",
                (topic_id,),
            ).fetchone()
            if snapshot and snapshot["has_more"]:
                raise ValueError(
                    "Cannot publish a generation with unread evidence pages"
                )
            unchanged = (
                snapshot
                and snapshot["base_revision"] is not None
                and snapshot["page_job"] == 0
            )
            if unchanged:
                db.execute(
                    """UPDATE history_topics SET draft=(SELECT report FROM history_publications
                    WHERE topic_id=? AND valid=1),dirty=0,state='ready',token=NULL,deadline=0,error=NULL
                    WHERE id=?""",
                    (topic_id, topic_id),
                )
            else:
                self._save_draft(db, topic_id, report, snapshot=snapshot)
                _publish_saved_report(
                    db, topic_id, "AI 自动改写", False, "ai", frozen=bool(snapshot)
                )
                self._close_publication_cases(db, topic_id, "AI 自动改写")
            db.execute("DELETE FROM history_generation WHERE topic_id=?", (topic_id,))
            if snapshot and snapshot["followup"]:
                db.execute(
                    """UPDATE history_topics SET revision=revision+1,dirty=1,draft=NULL,state='queued'
                       WHERE id=?""",
                    (topic_id,),
                )
            return True

    def _close_publication_cases(self, db, topic_id, actor):
        """Only adjudicate the pair explicitly linked to a verified decision."""
        publication = db.execute(
            """SELECT t.title,p.revision,p.report FROM history_publications p
               JOIN history_topics t ON t.id=p.topic_id
               WHERE p.topic_id=? AND p.valid=1""",
            (topic_id,),
        ).fetchone()
        if publication is None:
            return 0
        report = json.loads(publication["report"])
        merged = "".join(line["text"] for line in report["sentences"])
        closed = 0
        for lhs, rhs in report.get("unverified_pairs", []):
            case = self._evidence_case(db, lhs, rhs, publication["title"])
            if case["action"] is None or (
                case["status"] == "resolved"
                and case["actor"] in ("AI 自动改写", "AI 辩论自动裁决")
                and not db.execute(
                    "SELECT 1 FROM history_manual_cases WHERE case_id=?",
                    (case["id"],),
                ).fetchone()
            ):
                self._record_case_decision(
                    db,
                    case["id"],
                    "defer",
                    "正文已保留两份纪要的不同记载，待核实对应决定。",
                    "AI 证据核对",
                )
        for verification in report.get("verifications", []):
            lhs, rhs = sorted(a["id"] for a in verification["accounts"])
            case = self._evidence_case(db, lhs, rhs, publication["title"])
            rationale = (
                f"议题 #{topic_id}《{publication['title']}》第 {publication['revision']} 版"
                f"核对两份记载 #{lhs}、#{rhs}，依据 #{verification['authority_id']}：{verification['quote']}"
            )
            if case["action"] and (
                db.execute(
                    "SELECT 1 FROM history_manual_cases WHERE case_id=?", (case["id"],)
                ).fetchone()
                or case["actor"]
                not in (
                    "AI 证据核对",
                    "AI 辩论自动裁决",
                    "AI 自动改写",
                    "系统启用已有改写",
                )
                or (case["rationale"] == rationale and case["merged_text"] == merged)
            ):
                continue
            self._record_case_decision(
                db, case["id"], "merge", rationale, actor, merged
            )
            db.execute(
                "INSERT OR REPLACE INTO history_verified_cases VALUES(?,?)",
                (case["id"], topic_id),
            )
            closed += 1
        db.execute(
            "DELETE FROM history_review_queue WHERE topic_id=? AND revision=?",
            (topic_id, publication["revision"]),
        )
        return closed

    @staticmethod
    def _evidence_case(db, lhs, rhs, title):
        db.execute(
            """INSERT OR IGNORE INTO cases(topic,lhs,rhs,reason)
               VALUES(?,?,?,'同一事项的会议记载有分歧')""",
            (title, lhs, rhs),
        )
        return db.execute(
            "SELECT * FROM cases WHERE lhs=? AND rhs=?", (lhs, rhs)
        ).fetchone()

    def _save_human_finding(self, db, case, action, merged_text):
        """Remember the operator's decision and resynthesize every affected topic."""
        db.execute(
            "INSERT OR IGNORE INTO history_manual_cases VALUES(?)", (case["id"],)
        )
        rows = db.execute(
            """SELECT l.topic_id FROM history_members l JOIN history_members r USING(topic_id)
               WHERE l.claim_id=? AND r.claim_id=? AND l.selected=1 AND r.selected=1""",
            (case["lhs"], case["rhs"]),
        ).fetchall()
        for row in rows:
            _invalidate(db, row["topic_id"], revoke=False)
        if action not in ("choose_left", "choose_right", "merge"):
            return
        if action == "merge":
            conclusion = merged_text
        else:
            key = case["lhs"] if action == "choose_left" else case["rhs"]
            quote = db.execute(
                "SELECT quote FROM claims WHERE id=?", (key,)
            ).fetchone()[0]
            conclusion = f"经核实，该事项的准确记载为“{quote}”。"
        db.execute(
            "INSERT OR REPLACE INTO history_human_findings VALUES(?,?)",
            (case["id"], conclusion),
        )
        if not rows:
            pair = (case["lhs"], case["rhs"])
            # A manual verdict on this specific pair warrants a paragraph even
            # when discovery has not yet established a topic. Respect previous
            # editorial assignments and exclusions: never conflate two topics.
            if not db.execute(
                "SELECT 1 FROM history_members WHERE claim_id IN (?,?) LIMIT 1", pair
            ).fetchone():
                field = db.execute(
                    "SELECT subject,predicate FROM claims WHERE id=?", (case["lhs"],)
                ).fetchone()
                title = f"{field['subject']}：{field['predicate']}"[:240]
                if db.execute(
                    "SELECT 1 FROM history_topics WHERE title=?", (title,)
                ).fetchone():
                    title = f"{title}（核实记录 {case['id']}）"
                    while db.execute(
                        "SELECT 1 FROM history_topics WHERE title=?", (title,)
                    ).fetchone():
                        title += "·"
                tid = db.execute(
                    "INSERT INTO history_topics(title) VALUES(?)", (title,)
                ).lastrowid
                self._offer(db, tid, pair)

    def reconcile_topic_decisions(self):
        """Drain durable publication receipts without scanning the whole corpus."""
        with self._db(write=True) as db:
            active = db.execute(
                """SELECT p.topic_id,p.actor FROM history_review_queue q
                   JOIN history_publications p USING(topic_id,revision)
                   WHERE p.valid=1 ORDER BY q.topic_id LIMIT 32"""
            ).fetchall()
            return sum(
                self._close_publication_cases(db, row["topic_id"], row["actor"])
                for row in active
            )

    def fail_topic_generation(self, topic_id, revision, token, error):
        with self._db(write=True) as db:
            if not generation_lease(db, topic_id, revision, token):
                return False
            return bool(
                db.execute(
                    """UPDATE history_topics SET state='failed',error=?,token=NULL,deadline=0
                WHERE id=?""",
                    (str(error)[:500], topic_id),
                ).rowcount
            )

    def _save_draft(self, db, topic_id, report, *, snapshot=None):
        from .topic_writer import validate_topic_report

        if snapshot:
            checked = validated_page(
                db, topic_id, report, (snapshot["page_job"], snapshot["page_claim"])
            )
            _cover_added_chunks(
                db,
                topic_id,
                "SELECT claim_id FROM history_generation_rows WHERE topic_id=?",
                (topic_id,),
            )
        else:
            db.execute("DELETE FROM history_generation WHERE topic_id=?", (topic_id,))
            members = [dict(r) for r in db.execute(_MEMBERS, (topic_id,))]
            checked = validate_topic_report(report, members)
            _apply_findings(checked, _human_findings(db, topic_id))
            _cover_topic_chunks(db, topic_id)
        db.execute(
            """UPDATE history_topics SET draft=?,revision=revision+1,dirty=0,
            state='ready',error=NULL,token=NULL,deadline=0 WHERE id=?""",
            (json.dumps(checked, ensure_ascii=False), topic_id),
        )

    def save_topic_draft(self, topic_id, revision, report):
        with self._db(write=True) as db:
            _check_revision(_topic(db, topic_id), revision)
            self._save_draft(db, topic_id, report)
            return _topic(db, topic_id)

    def activate_existing_rewrite(self, topic_id, revision):
        """Activate one pre-upgrade, unserved draft using its exact saved wording."""
        with self._db(write=True) as db:
            topic = _topic(db, topic_id)
            _check_revision(topic, revision)
            if (
                topic["published_valid"]
                or topic["dirty"]
                or topic["generation_status"] != "ready"
                or not topic["draft"]
            ):
                raise ValueError("Expected a ready draft with no active publication")
            self._save_draft(db, topic_id, topic["draft"])
            _publish_saved_report(db, topic_id, "系统启用已有改写", False, "existing")
            self._close_publication_cases(db, topic_id, "系统启用已有改写")
            return _topic(db, topic_id)

    def publish_topic(self, topic_id, revision, report, actor, approve_current):
        actor = actor.strip()
        if not actor or len(actor) > 256 or type(approve_current) is not bool:
            raise ValueError("Provide reviewer and current-policy approval")
        with self._db(write=True) as db:
            topic = _topic(db, topic_id)
            _check_revision(topic, revision)
            if topic["dirty"] or not topic["draft"]:
                raise ValueError("Review the latest draft before publication")
            self._save_draft(db, topic_id, report)
            _publish_saved_report(db, topic_id, actor, approve_current, "human")
            self._close_publication_cases(db, topic_id, actor)
            return _topic(db, topic_id)

    def vector_evidence(self, chunk_ids, versions):
        """Authorize vector hits and both directions of one-hop expansion together."""
        with self._db() as db:
            db.execute("BEGIN")

            def links_for(keys):
                links = {}
                blocked = set()
                if not keys:
                    return links, blocked
                rows = db.execute(
                    """SELECT h.chunk_id,h.topic_id,p.revision,
                              COUNT(m.claim_id),COUNT(*)
                       FROM history_rewrite_chunks h
                       LEFT JOIN history_publications p ON p.topic_id=h.topic_id AND p.valid=1
                       LEFT JOIN history_rewrite_links l ON l.chunk_id=h.chunk_id AND l.topic_id=h.topic_id
                       LEFT JOIN history_publication_members m ON m.topic_id=l.topic_id
                         AND m.claim_id=l.claim_id AND m.revision=p.revision
                       WHERE h.chunk_id IN (SELECT value FROM json_each(?))
                       GROUP BY h.chunk_id,h.topic_id,p.revision
                       ORDER BY h.chunk_id,h.topic_id""",
                    (json.dumps(list(keys)),),
                )
                for sid, tid, rev, selected, total in rows:
                    if selected != total:
                        blocked.add(sid)
                    if selected:
                        links.setdefault(sid, []).append((tid, rev))
                return links, blocked

            links, blocked = links_for(chunk_ids)
            wanted = set(versions)
            seeds = list(chunk_ids)[:100]
            for sid in seeds:
                wanted.update(links.get(sid, ()))
            hits = {}
            if not wanted:
                return links, hits, blocked

            def load_reports(keys):
                ids = json.dumps(sorted({key[0] for key in keys}))
                for row in db.execute(
                    """SELECT p.topic_id,p.revision,p.report,t.title
                        FROM history_publications p JOIN history_topics t ON t.id=p.topic_id
                        WHERE p.valid=1 AND p.topic_id IN (SELECT value FROM json_each(?))""",
                    (ids,),
                ):
                    key = row["topic_id"], row["revision"]
                    if key in keys:
                        hits[key] = dict(published_paragraph(row), source_chunk_ids=[])
                return ids

            ids = load_reports(wanted)
            for tid, rev, sid in db.execute(
                """SELECT DISTINCT m.topic_id,m.revision,j.chunk_id
                    FROM history_publication_members m JOIN claims c ON c.id=m.claim_id
                    JOIN jobs j ON j.id=c.job_id JOIN history_publications p
                    ON p.topic_id=m.topic_id AND p.revision=m.revision AND p.valid=1
                    WHERE m.topic_id IN (SELECT value FROM json_each(?))
                    ORDER BY m.topic_id,m.revision,j.chunk_id""",
                (ids,),
            ):
                if (tid, rev) in hits:
                    hits[tid, rev]["source_chunk_ids"].append(sid)
            extra = {
                sid for hit in hits.values() for sid in hit["source_chunk_ids"]
            } - set(chunk_ids)
            more, hidden = links_for(extra)
            links.update(more)
            blocked.update(hidden)
            for hit in hits.values():
                hit["source_chunk_ids"] = [
                    sid
                    for sid in hit["source_chunk_ids"]
                    if (hit["topic_id"], hit["revision"]) in links.get(sid, ())
                    and sid not in blocked
                ]
            # Complete the text for reverse hits in this snapshot. Do not
            # follow those additional reports to another set of sources.
            reverse_keys = [
                *versions,
                *(
                    key
                    for sid in seeds
                    if sid in blocked
                    for key in links.get(sid, ())[:3]
                ),
            ]
            reverse = dict.fromkeys(
                sid
                for key in reverse_keys
                if key in hits
                for sid in hits[key]["source_chunk_ids"][:3]
            )
            missing = {key for sid in reverse for key in links[sid]} - hits.keys()
            if missing:
                load_reports(missing)
                for sid in reverse:
                    for key in links[sid]:
                        if key in missing and key in hits:
                            hits[key]["source_chunk_ids"].append(sid)
            return links, hits, blocked

    def resolve_rewrite_chunks(
        self, chunk_ids: list[str], *, question: str | None = None, limit: int = 10
    ) -> dict[str | None, list[dict]]:
        """Omitted chunks retain their raw content. Covered chunks never return raw text.

        A covered hit with no approved history is withheld. A published paragraph
        applies to currently selected source chunks; an excluded or withdrawn
        source stays masked even after its claim and job have been removed.
        The optional None key holds direct matches against approved publications.
        """
        if not chunk_ids and not question:
            return {}
        with self._db() as db:
            db.execute("BEGIN")
            sources = db.execute(
                """SELECT h.chunk_id,h.topic_id,EXISTS(
                    SELECT 1 FROM history_rewrite_links l JOIN history_publication_members m
                    ON m.topic_id=l.topic_id AND m.claim_id=l.claim_id
                    JOIN history_publications p ON p.topic_id=m.topic_id AND p.revision=m.revision AND p.valid=1
                    WHERE l.chunk_id=h.chunk_id AND l.topic_id=h.topic_id
                ) AS selected FROM history_rewrite_chunks h
                WHERE h.chunk_id IN (SELECT value FROM json_each(?))
                ORDER BY h.chunk_id,h.topic_id""",
                (json.dumps(list(dict.fromkeys(chunk_ids))),),
            ).fetchall()
            topic_ids = {row["topic_id"] for row in sources if row["selected"]}
            paragraphs = {}
            if topic_ids:
                rows = db.execute(
                    """SELECT p.topic_id,p.revision,p.report,t.title FROM history_publications p
                    JOIN history_topics t ON t.id=p.topic_id WHERE p.valid=1 AND
                    p.topic_id IN (SELECT value FROM json_each(?)) ORDER BY p.revision""",
                    (json.dumps(sorted(topic_ids)),),
                )
                for row in rows:
                    paragraphs[row["topic_id"]] = published_paragraph(row)
            result = {}
            for row in sources:
                replacements = result.setdefault(row["chunk_id"], [])
                if row["selected"] and row["topic_id"] in paragraphs:
                    replacements.append(paragraphs[row["topic_id"]])
            if question:
                hits = search_publications(db, question, limit)
                if hits:
                    result[None] = hits
            return result

    def topic_publications(self, limit=100, offset=0, topic_id=None):
        with self._db() as db:
            db.execute("BEGIN")
            rows = db.execute(
                """SELECT p.topic_id AS id,t.title,p.revision,p.report,p.actor,
                p.created_at,COALESCE(a.origin,'human') origin,
                c.revision current_revision,c.actor current_actor,c.report approved_report
                FROM history_publications p JOIN history_topics t ON p.topic_id=t.id
                LEFT JOIN history_auto_saves a ON a.topic_id=p.topic_id AND a.revision=p.revision
                LEFT JOIN history_publications c ON c.topic_id=p.topic_id AND c.approve_current=1
                    AND c.revision=(CASE WHEN p.approve_current=1 THEN p.revision ELSE a.current_revision END)
                WHERE p.valid=1 AND (? IS NULL OR t.id=?)
                ORDER BY p.created_at DESC LIMIT ? OFFSET ?""",
                (topic_id, topic_id, limit, offset),
            )
            output = []
            for row in rows:
                metadata = dict(row)
                report = json.loads(metadata.pop("report"))
                approved = metadata.pop("approved_report")
                report["current"] = json.loads(approved)["current"] if approved else []
                cited = {
                    i
                    for sentence in report["sentences"] + report["current"]
                    for i in sentence["evidence_ids"]
                }
                members = [
                    dict(r)
                    for r in db.execute(_MEMBERS, (row["id"],))
                    if r["id"] in cited
                ]
                if len(members) == len(cited):
                    output.append(
                        {
                            **metadata,
                            "report": report,
                            "members": members,
                            "approve_current": bool(approved),
                        }
                    )
            return output
