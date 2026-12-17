"""Human verification of uncertain concrete-issue membership."""

import json
import re
import time


SCHEMA = """
CREATE TABLE IF NOT EXISTS issue_membership_reviews(
    claim_id INTEGER PRIMARY KEY REFERENCES claims ON DELETE CASCADE,
    candidates TEXT NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    chosen INTEGER, decided_at REAL
);
CREATE INDEX IF NOT EXISTS issue_reviews_status ON issue_membership_reviews(status,claim_id);
"""


_UNIVERSAL = re.compile(
    r"全体(?:员工|职工|人员)|所有(?:员工|职工)|全公司|全员|公司范围"
)
_UNIT = re.compile(
    r"(?:销售|运营|研发|人事|行政|财务|采购|法务|生产|技术|客服|市场|仓储)[一二三四五六七八九十\d]*(?:部门|部|组|中心)"
)


def distinct_organizational_scope(left, right):
    a, b = set(_UNIT.findall(left)), set(_UNIT.findall(right))
    return bool(
        (a and _UNIVERSAL.search(right))
        or (b and _UNIVERSAL.search(left))
        or (a and b and a.isdisjoint(b))
    )


class IssueReviewMixin:
    def record_uncertain(self, claim_ids, candidates, reason, job=None):
        if not claim_ids or not candidates:
            return
        with self.store._db(write=True) as db:
            self._require_lease(db, job)
            for claim_id in claim_ids:
                own = self._candidate_of(db, claim_id)
                choices = sorted(set(candidates) - {own})
                if own is not None and choices:
                    db.execute(
                        """INSERT INTO issue_membership_reviews(claim_id,candidates,reason)
                           VALUES(?,?,?) ON CONFLICT(claim_id) DO UPDATE SET
                           candidates=excluded.candidates,reason=excluded.reason
                           WHERE issue_membership_reviews.status='pending'""",
                        (claim_id, json.dumps(choices), reason),
                    )

    def membership_reviews(self, limit, offset):
        with self.store._db() as db:
            db.execute("BEGIN")
            result = []
            for r in db.execute(
                """SELECT r.*,c.quote,j.doc_id,j.chunk_id,j.file_path
                   FROM issue_membership_reviews r JOIN claims c ON c.id=r.claim_id
                   JOIN jobs j ON j.id=c.job_id WHERE r.status='pending'
                   ORDER BY r.claim_id LIMIT ? OFFSET ?""",
                (limit, offset),
            ):
                choices = []
                for issue_id in json.loads(r["candidates"]):
                    c = self._summary(db, issue_id)
                    if c and c["status"] in ("open", "promoted") and c["examples"]:
                        choices.append(
                            {
                                "id": issue_id,
                                "title": c["title"] or c["examples"][0]["quote"],
                            }
                        )
                claim = {k: r[k] for k in ("quote", "doc_id", "chunk_id", "file_path")}
                result.append(
                    {
                        "id": r["claim_id"],
                        "claim": {"id": r["claim_id"], **claim},
                        "reason": r["reason"],
                        "candidates": choices,
                    }
                )
            return result

    def decide_membership(self, review_id, issue_id):
        with self.store._db(write=True) as db:
            row = db.execute(
                "SELECT * FROM issue_membership_reviews WHERE claim_id=?", (review_id,)
            ).fetchone()
            if row is None:
                raise KeyError(review_id)
            status = "separate" if issue_id is None else "joined"
            if row["status"] != "pending":
                if row["status"] == status and row["chosen"] == issue_id:
                    return {"id": review_id, "status": status}
                raise ValueError("This review already has a different decision")
            if issue_id is not None:
                target = self._summary(db, issue_id)
                if (
                    issue_id not in json.loads(row["candidates"])
                    or not target
                    or target["status"] not in ("open", "promoted")
                    or not target["examples"]
                ):
                    raise ValueError("Candidate issue no longer available")
                source = self._candidate_of(db, review_id)
                count = db.execute(
                    "SELECT count(*) FROM issue_members WHERE issue_id=?", (source,)
                ).fetchone()[0]
                if source != issue_id and count != 1:
                    raise ValueError(
                        "The original membership has changed; review the topic first"
                    )
                self._move_cluster(db, review_id, issue_id, reviewed_claim=review_id)
                if self._candidate_of(db, review_id) != issue_id:
                    raise ValueError("This source already belongs to a published topic")
                # Discovery resumes promotion after a restart as well.
                db.execute(
                    """UPDATE issue_jobs SET state='queued',attempts=0,deadline=0,
                              token=NULL,error=NULL WHERE job_id=(SELECT job_id FROM claims WHERE id=?)""",
                    (review_id,),
                )
            db.execute(
                """UPDATE issue_membership_reviews SET status=?,chosen=?,decided_at=?
                          WHERE claim_id=?""",
                (status, issue_id, time.time(), review_id),
            )
            return {"id": review_id, "status": status}
