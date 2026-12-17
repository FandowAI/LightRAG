"""Build a bounded set of source claims before expensive textual ranking."""

import json
from collections import Counter


def indexed_candidates(db, topic_id, chunks, query):
    from .issue_index import issue_terms

    fixed = set()
    fixed.update(
        r[0]
        for r in db.execute(
            """SELECT recent.id FROM (SELECT id FROM claims ORDER BY id DESC LIMIT 256) recent
           LEFT JOIN issue_indexed_claims m ON m.claim_id=recent.id WHERE m.claim_id IS NULL"""
        )
    )
    for (claim_id,) in db.execute(
        "SELECT claim_id FROM history_members WHERE topic_id=? AND selected=-1 LIMIT 200",
        (topic_id,),
    ):
        fixed.add(claim_id)
    fixed.update(
        r[0]
        for r in db.execute(
            """SELECT c.id FROM jobs j JOIN claims c ON c.job_id=j.id
           WHERE j.chunk_id IN (SELECT value FROM json_each(?)) LIMIT 500""",
            (json.dumps(chunks),),
        )
    )
    # Same-document decisions are discoverable even while the historical term
    # index is being filled and when their wording differs from the discussion.
    fixed.update(
        r[0]
        for r in db.execute(
            """SELECT DISTINCT c.id FROM history_members m JOIN claims a ON a.id=m.claim_id
           JOIN jobs j ON j.id=a.job_id JOIN cpt_chunk_positions p USING(doc_id,chunk_id)
           JOIN cpt_chunk_positions next ON next.doc_id=p.doc_id
             AND next.ordinal BETWEEN p.ordinal-2 AND p.ordinal+2
           JOIN jobs n ON n.doc_id=next.doc_id AND n.chunk_id=next.chunk_id
           JOIN claims c ON c.job_id=n.id WHERE m.topic_id=? AND m.selected=1
           LIMIT 500""",
            (topic_id,),
        )
    )
    keys = db.execute(
        """SELECT DISTINCT c.topic FROM history_members m JOIN claims c ON c.id=m.claim_id
           WHERE m.topic_id=? AND m.anchor=1 AND m.selected=1 LIMIT 16""",
        (topic_id,),
    )
    for (key,) in keys:
        fixed.update(
            r[0]
            for r in db.execute(
                "SELECT id FROM claims WHERE topic=? ORDER BY id DESC LIMIT 48", (key,)
            )
        )
    hits = Counter()
    terms = list(issue_terms(query, limit=32))
    if hasattr(db, "claim_postings"):
        groups = (ids for (ids,) in db.claim_postings(terms))
    else:
        groups = (
            [
                r[0]
                for r in db.execute(
                    "SELECT claim_id FROM issue_terms WHERE term=? LIMIT 201", (term,)
                )
            ]
            for term in terms
        )
    for postings in groups:
        if len(postings) <= 200:
            hits.update(postings)
    fixed.update(key for key, _ in hits.most_common(300))
    return json.dumps(sorted(fixed))
