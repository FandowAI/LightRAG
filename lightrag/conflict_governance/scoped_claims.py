"""Locate original claims under their source-confirmed graph entity and edges."""

import json
from collections import Counter, defaultdict

from . import source_inventory
from .detection import match_key

# These predicates describe the act of speaking. Two different statements by
# the same department can share one of them without sharing a question.
_SPEECH_FIELDS = frozenset(
    [
        "观点",
        "主张",
        "认为",
        "表示",
        "提议",
        "意见",
        "建议",
        "内容",
        "讨论",
        "事项",
        "情况",
        "相关",
        "问题",
        "概述",
        "阐述",
        "opinion",
        "proposal",
        "discussion",
        "statement",
        "suggests",
        "suggested",
    ]
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS issue_claim_objects(
    claim_id INTEGER PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
    object_id TEXT, question TEXT NOT NULL, confirmed INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS issue_object_recent ON issue_claim_objects(object_id,claim_id);
CREATE INDEX IF NOT EXISTS issue_object_question ON issue_claim_objects(object_id,question,claim_id);
CREATE INDEX IF NOT EXISTS issue_legacy_object_recent ON issue_claim_objects(object_id,claim_id)
    WHERE confirmed=0 AND object_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS issue_legacy_object_question ON issue_claim_objects(object_id,question,claim_id)
    WHERE confirmed=0 AND object_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS issue_claim_edges(
    object_id TEXT NOT NULL, partner TEXT NOT NULL, question TEXT NOT NULL,
    claim_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    PRIMARY KEY(object_id,partner,question,claim_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS issue_claim_edges_source ON issue_claim_edges(claim_id);
CREATE INDEX IF NOT EXISTS issue_edge_recent ON issue_claim_edges(object_id,partner,claim_id);
CREATE TABLE IF NOT EXISTS issue_object_terms(
    object_id TEXT NOT NULL, term TEXT NOT NULL,
    claim_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    PRIMARY KEY(object_id,term,claim_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS issue_object_terms_source ON issue_object_terms(claim_id);
CREATE TABLE IF NOT EXISTS issue_scope_migration(
    id INTEGER PRIMARY KEY CHECK(id=1), last_id INTEGER NOT NULL, through_id INTEGER NOT NULL
);
INSERT OR IGNORE INTO issue_scope_migration
    SELECT 1,0,coalesce(max(id),0) FROM claims;
"""


def _question(row):
    return match_key({"subject": "", "predicate": row["predicate"]}).removeprefix("::")


def migration_ready(db):
    last, through = db.execute(
        "SELECT last_id,through_id FROM issue_scope_migration WHERE id=1"
    ).fetchone()
    return last >= through


def can_scope(db, job_id, claims):
    if not claims or not migration_ready(db):
        return False
    graph, aliases = db.execute(
        """SELECT (SELECT payload FROM cpt_claim_graph WHERE job_id=?),
                  (SELECT aliases FROM cpt_subject_aliases WHERE job_id=?)""",
        (job_id, job_id),
    ).fetchone()
    names = json.loads(graph)["names"] if graph else json.loads(aliases or "{}")
    return all(names.get(c["subject"]) for c in claims)


def index_sources(db, ids, term_fn):
    """Index verified source IDs in the same transaction as issue membership."""
    if not ids:
        return
    rows = db.execute(
        """SELECT c.id,c.job_id,c.subject,c.predicate,c.value,c.quote
           FROM claims c LEFT JOIN issue_claim_objects o ON o.claim_id=c.id
           WHERE c.id IN (SELECT value FROM json_each(?)) AND o.claim_id IS NULL""",
        (json.dumps(ids),),
    ).fetchall()
    jobs = list({r["job_id"] for r in rows})
    if not jobs:
        return
    payloads = {
        job: (
            json.loads(graph) if graph else {},
            json.loads(aliases) if aliases else {},
        )
        for job, graph, aliases in db.execute(
            """SELECT j.id,g.payload,a.aliases FROM jobs j
               LEFT JOIN cpt_claim_graph g ON g.job_id=j.id
               LEFT JOIN cpt_subject_aliases a ON a.job_id=j.id
               WHERE j.id IN (SELECT value FROM json_each(?))""",
            (json.dumps(jobs),),
        )
    }
    objects, edges, postings = [], [], []
    for record in rows:
        row = dict(record)
        cid, subject = row["id"], row["subject"]
        graph, aliases = payloads[row["job_id"]]
        canonical, partners = source_inventory.claim_graph_anchor(graph, row)
        # Old identity records carry only changed/ambiguous names. A plain
        # original subject remains searchable by that exact spelling, but
        # cannot restrict the discovery of this legacy claim to one entity.
        if not graph and subject in aliases:
            canonical = aliases[subject]
        names = graph.get("names", {})
        ambiguous = (subject in names and names[subject] is None) or (
            subject in aliases and aliases[subject] is None
        )
        key = canonical or (None if ambiguous else subject)
        field = _question(row)
        objects.append((cid, key, field, int(bool(canonical))))
        if not key:
            continue
        edges.extend((key, other, field, cid) for other in partners)
        postings.extend(
            (key, term, cid)
            for term in term_fn(row["predicate"], row["quote"], limit=48)
        )
    db.executemany("INSERT INTO issue_claim_objects VALUES(?,?,?,?)", objects)
    db.executemany("INSERT OR IGNORE INTO issue_claim_edges VALUES(?,?,?,?)", edges)
    db.executemany("INSERT OR IGNORE INTO issue_object_terms VALUES(?,?,?)", postings)


def backfill(db, limit, index_rows):
    last, through = db.execute(
        "SELECT last_id,through_id FROM issue_scope_migration WHERE id=1"
    ).fetchone()
    if last >= through or limit < 1:
        return 0
    rows = db.execute(
        """SELECT c.*,m.role,m.reason FROM claims c JOIN jobs j ON j.id=c.job_id
           LEFT JOIN issue_claim_meta m ON m.claim_id=c.id
           WHERE c.id>? AND c.id<=? AND j.state='done' ORDER BY c.id LIMIT ?""",
        (last, through, limit),
    ).fetchall()
    # A document can have finished storing claims before the old issue worker
    # registered them. Both membership and the local postings must exist before
    # the migration watermark allows any new job to trust an empty lookup.
    index_rows(db, rows, {r["id"]: (r["role"], r["reason"]) for r in rows if r["role"]})
    db.execute(
        "UPDATE issue_scope_migration SET last_id=? WHERE id=1",
        (rows[-1]["id"] if len(rows) == limit else through,),
    )
    return len(rows)


def group_sources(db, rows):
    if not rows or not migration_ready(db):
        return [], list(rows)
    ids = json.dumps([r["id"] for r in rows])
    anchors = {
        cid: (key, job)
        for cid, key, job in db.execute(
            """SELECT o.claim_id,o.object_id,c.job_id FROM issue_claim_objects o
               JOIN claims c ON c.id=o.claim_id
               WHERE o.claim_id IN (SELECT value FROM json_each(?)) AND o.confirmed=1""",
            (ids,),
        )
    }
    aliases = defaultdict(lambda: defaultdict(list))
    jobs = json.dumps(list({job for _, job in anchors.values()}))
    for job, payload in db.execute(
        "SELECT job_id,payload FROM cpt_claim_graph WHERE job_id IN (SELECT value FROM json_each(?))",
        (jobs,),
    ):
        for name, target in json.loads(payload).get("names", {}).items():
            if target and name != target:
                aliases[job][target].append(name)
    groups, unresolved = defaultdict(list), []
    for row in rows:
        anchor = anchors.get(row["id"])
        if not anchor:
            unresolved.append(row)
            continue
        entity, job = anchor
        groups[entity].append(
            {
                **dict(row),
                "_canonical_subject": entity,
                "_scope_aliases": aliases[job][entity],
            }
        )
    return list(groups.values()), unresolved


def scalar_peers(db, claim_id, scope):
    """Workbench cases need a confirmed identity on both measured fields."""
    return db.execute(
        """SELECT c.*,old.object_id AS canonical_subject FROM issue_claim_objects current
           JOIN issue_claim_objects old ON old.object_id=current.object_id
              AND old.question=current.question AND old.claim_id<current.claim_id
           JOIN claims c ON c.id=old.claim_id
           WHERE current.claim_id=? AND current.confirmed=1 AND old.confirmed=1 AND c.scope=?
           ORDER BY old.claim_id DESC LIMIT 8""",
        (claim_id, scope),
    )


def find_sources(db, rows, limit, term_fn):
    """Bound every postings lookup by entity and return the actual matching quote IDs."""
    page = {r["id"]: r for r in rows}
    hits = {}
    local_pairs = set()
    # The same source can move to a different issue while a document is
    # processing. Store only stable claim IDs here; resolve live membership below.
    for row in rows:
        cid, key = row["id"], row["_canonical_subject"]
        field = _question(row)
        ranked = {}
        cap = limit + len(page) + 1
        keys = [(key, "")] + [
            (name, " AND confirmed=0") for name in row.get("_scope_aliases", ())
        ]
        has_peer = any(
            db.execute(
                "SELECT 1 FROM issue_claim_objects WHERE object_id=? AND claim_id<>?"
                + legacy_only
                + " LIMIT 1",
                (name, cid),
            ).fetchone()
            for name, legacy_only in keys
        )
        if not has_peer:
            hits[cid] = {}
            continue

        partners = db.execute(
            "SELECT partner FROM issue_claim_edges WHERE claim_id=?", (cid,)
        ).fetchall()
        specific = field and field not in _SPEECH_FIELDS
        if specific:
            for (partner,) in partners:
                for (old,) in db.execute(
                    """SELECT claim_id FROM issue_claim_edges WHERE object_id=? AND partner=? AND question=?
                       ORDER BY claim_id DESC LIMIT ?""",
                    (key, partner, field, cap),
                ):
                    ranked[old] = "field"
            for name, legacy_only in keys:
                exact = db.execute(
                    """SELECT claim_id FROM issue_claim_objects WHERE object_id=? AND question=?"""
                    + legacy_only
                    + " ORDER BY claim_id DESC LIMIT ?",
                    (name, field, cap),
                )
                for (old,) in exact:
                    ranked.setdefault(old, "field")
        for (partner,) in partners:
            edge = db.execute(
                """SELECT claim_id FROM issue_claim_edges WHERE object_id=? AND partner=?
                   ORDER BY claim_id DESC LIMIT ?""",
                (key, partner, cap),
            )
            for (old,) in edge:
                ranked.setdefault(old, "edge")
        words = term_fn(row["predicate"] if specific else row["quote"], limit=16)
        scores = Counter()
        for word in words:
            postings = db.execute(
                """SELECT claim_id FROM issue_object_terms WHERE object_id=? AND term=?
                   ORDER BY claim_id DESC LIMIT ?""",
                (key, word, cap),
            ).fetchall()
            for (other,) in postings:
                scores[other] += len(word) / len(postings)
        for old, _ in scores.most_common():
            ranked.setdefault(old, "terms")
        for name, legacy_only in keys:
            recent = db.execute(
                "SELECT claim_id FROM issue_claim_objects WHERE object_id=?"
                + legacy_only
                + " ORDER BY claim_id DESC LIMIT ?",
                (name, cap),
            )
            for (old,) in recent:
                ranked.setdefault(old, "object")
        ranked.pop(cid, None)
        for other, why in ranked.items():
            if (
                other in page
                and why == "field"
                and page[other]["quote"] != row["quote"]
            ):
                local_pairs.add(tuple(sorted((cid, other))))
        hits[cid] = {i: why for i, why in ranked.items() if i not in page}
        hits[cid] = dict(list(hits[cid].items())[:limit])
    return hits, sorted(local_pairs)
