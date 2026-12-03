"""Transactional operator corrections to source membership and its search postings."""

import json
import time


SCHEMA = """
CREATE TABLE IF NOT EXISTS history_topic_corrections(
    id INTEGER PRIMARY KEY, action TEXT NOT NULL CHECK(action IN ('move','merge')),
    source_topic_id INTEGER NOT NULL REFERENCES history_topics ON DELETE CASCADE,
    target_topic_id INTEGER NOT NULL REFERENCES history_topics ON DELETE CASCADE,
    source_revision INTEGER NOT NULL,target_revision INTEGER NOT NULL,
    moved_claim_ids TEXT NOT NULL,actor TEXT NOT NULL,reason TEXT NOT NULL,created_at REAL NOT NULL,
    UNIQUE(source_topic_id,source_revision)
);
CREATE INDEX IF NOT EXISTS history_correction_dest ON history_topic_corrections(target_topic_id,id);
CREATE UNIQUE INDEX IF NOT EXISTS history_merged_source ON history_topic_corrections(source_topic_id)
WHERE action='merge';
"""


def _event(row):
    return {**row, "moved_claim_ids": json.loads(row["moved_claim_ids"])}


def corrections_for(db, topic_id):
    return [
        _event(row)
        for row in db.execute(
            """SELECT * FROM history_topic_corrections WHERE source_topic_id=? OR target_topic_id=?
           ORDER BY id DESC""",
            (topic_id, topic_id),
        )
    ]


def _assign(db, ids, target):
    if not ids:
        return
    param = (target, json.dumps(ids))
    matching = "claim_id IN (SELECT value FROM json_each(?)) AND issue_id!=?"
    db.execute(
        """INSERT OR IGNORE INTO issue_members SELECT ?,claim_id,role,reason,created_at
        FROM issue_members WHERE claim_id IN (SELECT value FROM json_each(?))""",
        param,
    )
    db.execute(
        """INSERT OR IGNORE INTO issue_terms SELECT ?,claim_id,term FROM issue_terms
        WHERE claim_id IN (SELECT value FROM json_each(?))""",
        param,
    )
    db.execute(
        """INSERT OR IGNORE INTO issue_evidence(issue_id,doc_id,chunk_id,quote,role,claim_id,created_at)
        SELECT ?,doc_id,chunk_id,quote,role,claim_id,created_at FROM issue_evidence
        WHERE claim_id IN (SELECT value FROM json_each(?))""",
        param,
    )
    for table in ("issue_members", "issue_terms", "issue_evidence"):
        db.execute(f"DELETE FROM {table} WHERE {matching}", (param[1], target))


def _topic_issue(index, db, topic):
    """Give older manually-created topics a persistent identity for new imports."""
    tid = topic["id"]
    row = db.execute(
        "SELECT id FROM issue_candidates WHERE promoted_topic=? AND status='promoted' ORDER BY id LIMIT 1",
        (tid,),
    ).fetchone()
    if row:
        return row[0]
    now = time.time()
    issue = db.execute(
        """INSERT INTO issue_candidates
        (fingerprint,title,status,promoted_topic,created_at,updated_at) VALUES(?,?,'promoted',?,?,?)""",
        (f"manual-topic:{tid}", topic["title"], tid, now, now),
    ).lastrowid
    # Claims with a published owner elsewhere can appear in multiple older
    # manual panels. Assigning that third issue requires a separate correction.
    index._index_rows(db, topic["members"], {})
    ids = [m["id"] for m in topic["members"]]
    eligible = db.execute(
        """SELECT value FROM json_each(?) WHERE NOT EXISTS
        (SELECT 1 FROM issue_members m JOIN issue_candidates i ON i.id=m.issue_id
         WHERE m.claim_id=value AND i.status='promoted')""",
        (json.dumps(ids),),
    ).fetchall()
    _assign(db, [r[0] for r in eligible], issue)
    return issue


def correct_members(
    index, source, target, action, ids, source_rev, target_rev, actor, reason
):
    from .topic_store import (
        _check_revision,
        _cover_topic_chunks,
        _ids,
        _invalidate,
        _topic,
    )

    actor, reason = actor.strip(), reason.strip()
    requested = sorted(_ids(ids))
    if not actor or not reason or len(actor) > 256 or len(reason) > 2000:
        raise ValueError("请填写处理人和纠正理由。")
    if (
        source == target
        or action not in ("move", "merge")
        or (action == "merge" and requested)
    ):
        raise ValueError("请选择两个不同议题；整题归并须使用全部来源。")
    with index.store._db(write=True) as db:
        previous = db.execute(
            """SELECT * FROM history_topic_corrections WHERE source_topic_id=?
            AND source_revision=? AND target_topic_id=? AND target_revision=?""",
            (source, source_rev + 1, target, target_rev + 1),
        ).fetchone()
        if previous:
            event = _event(previous)
            if (
                event["action"] == action
                and event["actor"] == actor
                and event["reason"] == reason
                and (action == "merge" or event["moved_claim_ids"] == requested)
            ):
                return event
        old, new = _topic(db, source), _topic(db, target)
        _check_revision(old, source_rev)
        _check_revision(new, target_rev)
        existing = {m["id"] for m in old["members"]}
        moving = sorted(existing) if action == "merge" else requested
        moved_ids = set(moving)
        if not moved_ids or not moved_ids <= existing:
            raise ValueError("请选择仍属于原议题的来源。")
        if action == "move" and len(moving) == len(existing):
            raise ValueError("移动全部来源请使用整题归并。")
        source_issue = _topic_issue(index, db, old)
        target_issue = _topic_issue(index, db, new)
        index._index_rows(db, [m for m in old["members"] if m["id"] in moved_ids], {})
        packed, now = json.dumps(moving), time.time()
        if db.execute(
            """SELECT 1 FROM issue_members m JOIN issue_candidates i ON i.id=m.issue_id
            WHERE m.claim_id IN (SELECT value FROM json_each(?)) AND i.status='promoted'
            AND i.promoted_topic NOT IN (?,?)""",
            (packed, source, target),
        ).fetchone():
            raise ValueError("来源已关联第三个已发布议题，请先核实该归属。")
        _assign(db, moving, target_issue)
        db.executemany(
            """INSERT INTO issue_membership_reviews(claim_id,candidates,reason,status,chosen,decided_at)
            VALUES(?,?,?,'joined',?,?) ON CONFLICT(claim_id) DO UPDATE SET candidates=excluded.candidates,
            reason=excluded.reason,status='joined',chosen=excluded.chosen,decided_at=excluded.decided_at""",
            (
                (cid, json.dumps([target_issue]), reason, target_issue, now)
                for cid in moving
            ),
        )
        if action == "merge":
            db.execute(
                """UPDATE issue_candidates SET status='merged',merged_into=?,promoted_topic=NULL,
                updated_at=? WHERE id=?""",
                (target_issue, now, source_issue),
            )
        db.execute(
            """UPDATE history_members SET selected=0,anchor=0 WHERE topic_id=?
            AND claim_id IN (SELECT value FROM json_each(?))""",
            (source, packed),
        )
        db.executemany(
            """INSERT INTO history_members VALUES(?,?,1,1) ON CONFLICT(topic_id,claim_id)
            DO UPDATE SET selected=1,anchor=1""",
            ((target, cid) for cid in moving),
        )
        _cover_topic_chunks(db, target)
        _invalidate(db, source)
        _invalidate(db, target)
        event_id = db.execute(
            """INSERT INTO history_topic_corrections
            (action,source_topic_id,target_topic_id,source_revision,target_revision,moved_claim_ids,actor,reason,created_at)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (
                action,
                source,
                target,
                source_rev + 1,
                target_rev + 1,
                packed,
                actor,
                reason,
                now,
            ),
        ).lastrowid
        return _event(
            db.execute(
                "SELECT * FROM history_topic_corrections WHERE id=?", (event_id,)
            ).fetchone()
        )
