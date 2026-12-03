"""Bounded adjacent evidence lookup and durable late-ballot revisit receipts."""

import json
import re
import time

SCHEMA = """
CREATE INDEX IF NOT EXISTS issue_cpt_positions_order ON cpt_chunk_positions(doc_id,ordinal);
CREATE INDEX IF NOT EXISTS issue_document_job_order ON jobs(doc_id,id);
CREATE TABLE IF NOT EXISTS issue_ballot_revisits(
    ballot_job INTEGER NOT NULL REFERENCES jobs ON DELETE CASCADE,
    discussion_job INTEGER NOT NULL REFERENCES jobs ON DELETE CASCADE,
    seen_token TEXT, checked INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(ballot_job,discussion_job)
);
CREATE INDEX IF NOT EXISTS issue_revisits_due ON issue_ballot_revisits(discussion_job)
WHERE checked=0;
CREATE TRIGGER IF NOT EXISTS issue_ballot_revisit_settle AFTER UPDATE OF state ON issue_jobs
WHEN NEW.state='done' AND OLD.state='running' BEGIN
   UPDATE issue_ballot_revisits SET checked=1 WHERE discussion_job=NEW.job_id AND checked=0
      AND (seen_token IS NULL OR seen_token!=OLD.token);
   UPDATE issue_jobs SET state='queued',deadline=0,attempts=0,error=NULL WHERE job_id=NEW.job_id
      AND EXISTS(SELECT 1 FROM issue_ballot_revisits WHERE discussion_job=NEW.job_id AND checked=0);
END;
"""

BALLOT_MARKER = re.compile(
    r"全票通过|一致通过|表决.{0,32}(?:通过|否决|赞成|反对)|\d+\s*票|"
    r"(?:会议|董事会|委员会)决定|正式(?:签发|印发|决定)|"
    r"\b(?:voted|adopted|rejected|unanimously approved|formally issued)\b",
    re.I,
)


def adjacent_jobs(store, job):
    """Fetch at most two immediate neighbours per side in the same document."""
    doc = job["doc_id"]
    with store._db() as db:
        pos = db.execute(
            "SELECT ordinal FROM cpt_chunk_positions WHERE doc_id=? AND chunk_id=?",
            (doc, job["chunk_id"]),
        ).fetchone()
        if pos is not None and pos[0] is not None:
            rows = db.execute(
                """SELECT j.id,j.chunk_id,j.text,j.state FROM cpt_chunk_positions p
                   JOIN jobs j USING(doc_id,chunk_id) WHERE p.doc_id=? AND p.ordinal IN (?,?,?,?)
                   ORDER BY p.ordinal LIMIT 4""",
                (doc, *(pos[0] + d for d in (-2, -1, 1, 2))),
            )
        else:
            match = re.fullmatch(r"(.*-chunk-)(\d+)", job["chunk_id"])
            if match:
                prefix, digits = match.groups()
                ordinal = int(digits)
                ids = [
                    prefix + str(i).zfill(len(digits))
                    for i in range(max(0, ordinal - 2), ordinal + 3)
                    if i != ordinal
                ]
                rows = db.execute(
                    """SELECT id,chunk_id,text,state FROM jobs WHERE doc_id=?
                       AND chunk_id IN (SELECT value FROM json_each(?)) ORDER BY chunk_id""",
                    (doc, json.dumps(ids)),
                )
            else:
                # Custom IDs with no stored ordinal only have ledger order.
                rows = db.execute(
                    """SELECT * FROM (SELECT id,chunk_id,text,state FROM jobs WHERE doc_id=?
                         AND id<? ORDER BY id DESC LIMIT 2)
                       UNION ALL SELECT * FROM (SELECT id,chunk_id,text,state FROM jobs WHERE doc_id=?
                         AND id>? ORDER BY id LIMIT 2) ORDER BY id""",
                    (doc, job["job_id"], doc, job["job_id"]),
                )
        return [dict(row) for row in rows if row["state"] == "done"]


def signal_unread_ballot(store, job, neighbors):
    if not neighbors:
        return
    with store._db() as db:
        source = db.execute(
            "SELECT text FROM jobs WHERE id=? AND state='done'", (job["job_id"],)
        ).fetchone()
        if source is None:
            return
        markers = list(BALLOT_MARKER.finditer(source[0]))
        if not markers:
            return
        spans = db.execute(
            "SELECT start_offset,start_offset+length(quote) FROM claims WHERE job_id=?",
            (job["job_id"],),
        ).fetchall()
        if all(any(a <= m.start() and m.end() <= b for a, b in spans) for m in markers):
            return
    with store._db(write=True) as db:
        if (
            job.get("token")
            and not db.execute(
                """SELECT 1 FROM issue_jobs WHERE job_id=? AND state='running'
               AND token=? AND deadline>?""",
                (job["job_id"], job["token"], time.time()),
            ).fetchone()
        ):
            raise ValueError("Issue discovery lease is no longer current")
        for neighbour in neighbors:
            result = db.execute(
                """INSERT OR IGNORE INTO issue_ballot_revisits(ballot_job,discussion_job,seen_token)
                   SELECT b.id,j.id,CASE WHEN q.state='running' THEN q.token END
                   FROM jobs b JOIN jobs j ON j.id=? LEFT JOIN issue_jobs q ON q.job_id=j.id
                   WHERE b.id=? AND b.state='done' AND j.state='done' AND EXISTS(
                       SELECT 1 FROM claims c WHERE c.job_id=j.id)""",
                (neighbour["id"], job["job_id"]),
            )
            if result.rowcount:
                db.execute(
                    """UPDATE issue_jobs SET state='queued',deadline=0,attempts=0,error=NULL
                       WHERE job_id=? AND state IN ('done','failed')""",
                    (neighbour["id"],),
                )


def evidence_windows(neighbors):
    """Keep an introduction and every decisive marker with a contiguous source flank."""
    windows = []
    for neighbor in neighbors:
        text = neighbor["text"]
        ranges = [(0, min(len(text), 1500))]
        for marker in BALLOT_MARKER.finditer(text):
            # A dense vote tally can contain dozens of markers in the same
            # paragraph. Reuse a contiguous window while there is enough
            # context on both sides to identify the motion and its outcome.
            left, right = ranges[-1]
            if (
                left <= max(0, marker.start() - 200)
                and min(len(text), marker.end() + 200) <= right
            ):
                continue
            start = max(0, marker.start() - 650)
            end = min(len(text), marker.end() + 650)
            ranges.append((start, end))
        windows.extend(
            {"chunk_id": neighbor["chunk_id"], "text": text[start:end]}
            for start, end in ranges
        )
    return windows
