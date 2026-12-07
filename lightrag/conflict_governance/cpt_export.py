"""Assemble CPT text from one read-only governance ledger snapshot.

Source offsets count Python Unicode characters. Document versions fingerprint
the ordered chunk texts in this ledger (they are not raw upload byte hashes).
Only evidence actually cited by active narrative sentences covers source text.
"""

import hashlib
import json
import re
from collections import defaultdict
from itertools import groupby
from operator import itemgetter

# A source job that cleared initial document discovery stays visible when
# queued for another pass. This includes sources with no extracted claims.
CPT_DISCOVERY_RECEIPTS_SCHEMA = """
BEGIN IMMEDIATE;
DROP TRIGGER IF EXISTS cpt_release_originals;
CREATE TABLE IF NOT EXISTS cpt_released_sources(
    job_id INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS cpt_standalone_claims(
    claim_id INTEGER PRIMARY KEY REFERENCES claims ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS cpt_first_raw_members(
    topic_id INTEGER NOT NULL REFERENCES history_topics(id) ON DELETE CASCADE,
    claim_id INTEGER REFERENCES claims(id) ON DELETE SET NULL,
    was_visible INTEGER NOT NULL,
    UNIQUE(topic_id,claim_id)
);
CREATE INDEX IF NOT EXISTS cpt_first_raw_visible ON cpt_first_raw_members(topic_id)
WHERE was_visible=1;
CREATE INDEX IF NOT EXISTS cpt_first_raw_claim ON cpt_first_raw_members(claim_id);
CREATE TRIGGER IF NOT EXISTS cpt_first_raw_on_enrol AFTER INSERT ON history_members
WHEN NEW.selected!=0 AND NOT EXISTS(SELECT 1 FROM history_publications p WHERE p.topic_id=NEW.topic_id)
BEGIN
    INSERT OR IGNORE INTO cpt_first_raw_members
    SELECT NEW.topic_id,NEW.claim_id,EXISTS(SELECT 1 FROM claims c JOIN cpt_released_sources s
                                           ON s.job_id=c.job_id WHERE c.id=NEW.claim_id);
END;
CREATE TRIGGER IF NOT EXISTS cpt_first_raw_on_select AFTER UPDATE OF selected ON history_members
WHEN OLD.selected=0 AND NEW.selected!=0
AND NOT EXISTS(SELECT 1 FROM history_publications p WHERE p.topic_id=NEW.topic_id)
BEGIN
    INSERT OR IGNORE INTO cpt_first_raw_members
    SELECT NEW.topic_id,NEW.claim_id,EXISTS(SELECT 1 FROM claims c JOIN cpt_released_sources s
                                           ON s.job_id=c.job_id WHERE c.id=NEW.claim_id);
END;
CREATE TRIGGER IF NOT EXISTS cpt_first_raw_published AFTER INSERT ON history_publications BEGIN
    DELETE FROM cpt_first_raw_members WHERE topic_id=NEW.topic_id;
END;
-- If the initial group had no already-visible member, the entire initial
-- source group becomes its raw baseline as the first members clear discovery.
-- Each file still has to clear its own discovery gate before it can contribute.
CREATE TRIGGER IF NOT EXISTS cpt_first_raw_settled AFTER INSERT ON cpt_released_sources BEGIN
    UPDATE cpt_first_raw_members SET was_visible=1 WHERE topic_id IN (
        SELECT f.topic_id FROM claims c JOIN cpt_first_raw_members f ON f.claim_id=c.id
        WHERE c.job_id=NEW.job_id AND NOT EXISTS(
            SELECT 1 FROM cpt_first_raw_members prior WHERE prior.topic_id=f.topic_id AND prior.was_visible=1
        )
    );
END;
CREATE TRIGGER IF NOT EXISTS cpt_release_settled_sources AFTER UPDATE OF state ON issue_jobs
WHEN NEW.state='done' AND OLD.state!='done' BEGIN
    INSERT OR IGNORE INTO cpt_released_sources SELECT j.id FROM jobs j
    WHERE j.doc_id=NEW.doc_id AND NOT EXISTS(
        SELECT 1 FROM jobs peer LEFT JOIN issue_jobs q ON q.job_id=peer.id
        WHERE peer.doc_id=NEW.doc_id AND (peer.state!='done' OR COALESCE(q.state,'')!='done')
    ) AND NOT EXISTS(
        SELECT 1 FROM cpt_document_inventory i WHERE i.doc_id=NEW.doc_id
        AND i.expected_chunks!=(SELECT count(*) FROM jobs k WHERE k.doc_id=NEW.doc_id)
    ) AND NOT EXISTS(SELECT 1 FROM cpt_recovery_gaps g WHERE g.doc_id=NEW.doc_id)
    AND NOT EXISTS(SELECT 1 FROM issue_ballot_revisits r JOIN jobs k ON k.id=r.discussion_job
                   WHERE k.doc_id=NEW.doc_id AND r.checked=0);
END;
INSERT OR IGNORE INTO cpt_released_sources SELECT j.id FROM jobs j
JOIN (
    SELECT k.doc_id FROM jobs k LEFT JOIN issue_jobs q ON q.job_id=k.id
    LEFT JOIN cpt_document_inventory i ON i.doc_id=k.doc_id
    WHERE NOT EXISTS(SELECT 1 FROM history_migrations WHERE name='cpt_source_receipts_v2')
    AND NOT EXISTS(SELECT 1 FROM cpt_recovery_gaps g WHERE g.doc_id=k.doc_id)
    GROUP BY k.doc_id HAVING count(*)=sum(k.state='done' AND coalesce(q.state,'')='done')
    AND count(*)=coalesce(max(i.expected_chunks),count(*))
) ready USING(doc_id);
INSERT OR IGNORE INTO cpt_released_sources SELECT c.job_id FROM cpt_standalone_claims old
JOIN claims c ON old.claim_id=c.id
WHERE NOT EXISTS(SELECT 1 FROM history_migrations WHERE name='cpt_source_receipts_v2');
INSERT OR IGNORE INTO history_migrations VALUES ('cpt_source_receipts_v2');
INSERT OR IGNORE INTO cpt_first_raw_members
SELECT m.topic_id,m.claim_id,old.claim_id IS NOT NULL FROM history_members m
LEFT JOIN cpt_standalone_claims old ON old.claim_id=m.claim_id
WHERE m.selected!=0 AND NOT EXISTS(SELECT 1 FROM history_publications p WHERE p.topic_id=m.topic_id)
AND NOT EXISTS(SELECT 1 FROM history_migrations WHERE name='cpt_first_raw_enrolment');
INSERT OR IGNORE INTO history_migrations VALUES ('cpt_first_raw_enrolment');
COMMIT;
"""


def _has_table(db, name):
    return (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        is not None
    )


def _pending_members_sql(require_publication=False, has_first_raw=False):
    # A new candidate must not leak as raw while the old, published paragraph
    # is still served. Uncited old members remain ordinary source text.
    prior = ""
    if require_publication:
        baseline = (
            " OR (EXISTS(SELECT 1 FROM cpt_first_raw_members b WHERE b.topic_id=m.topic_id AND b.was_visible=1)"
            " AND NOT EXISTS(SELECT 1 FROM cpt_first_raw_members b WHERE b.topic_id=m.topic_id"
            " AND b.claim_id=m.claim_id AND b.was_visible=1)) "
            if has_first_raw
            else ""
        )
        prior = (
            " AND (EXISTS(SELECT 1 FROM history_publications previous WHERE previous.topic_id=m.topic_id) "
            + baseline
            + ") "
        )
    return (
        """SELECT DISTINCT c.id AS claim_id, j.doc_id FROM history_members m
        JOIN history_topics t ON t.id=m.topic_id
        JOIN claims c ON c.id=m.claim_id JOIN jobs j ON j.id=c.job_id
        WHERE m.selected!=0 AND t.dirty=1 AND t.state!='idle'
          AND NOT EXISTS (SELECT 1 FROM history_publications p
            JOIN history_publication_members pm USING(topic_id,revision)
            WHERE p.topic_id=m.topic_id AND p.valid=1 AND pm.claim_id=m.claim_id)
        """
        + prior
        + """ UNION SELECT c.id, j.doc_id FROM withdrawal_reviews w
        JOIN claims c ON c.id=w.claim_id JOIN jobs j ON j.id=c.job_id
        WHERE w.reviewed_at IS NULL"""
    )


def _inventory(db):
    totals = {
        r["doc_id"]: (r["n"], r["done"])
        for r in db.execute(
            """SELECT doc_id,count(*) n,sum(state='done') done FROM jobs GROUP BY doc_id"""
        )
    }
    pending = {d for d, (n, done) in totals.items() if n != done}
    if _has_table(db, "cpt_document_inventory"):
        for doc_id, expected in db.execute(
            "SELECT doc_id,expected_chunks FROM cpt_document_inventory"
        ):
            observed, _ = totals.setdefault(doc_id, (0, 0))
            if expected != observed:
                pending.add(doc_id)
    if _has_table(db, "cpt_recovery_gaps"):
        for (doc_id,) in db.execute("SELECT doc_id FROM cpt_recovery_gaps"):
            totals.setdefault(doc_id, (0, 0))
            pending.add(doc_id)
    return totals, pending


def _pending_discovery_docs(db):
    # During migration or after an extraction worker crash, a completed
    # source job can still be missing its durable issue queue entry.
    if not _has_table(db, "issue_jobs"):
        return set()
    pending = {
        r[0]
        for r in db.execute(
            """SELECT DISTINCT j.doc_id FROM jobs j
           LEFT JOIN issue_jobs i ON i.job_id=j.id
           WHERE j.state='done' AND (i.job_id IS NULL OR i.state!='done')"""
        )
    }
    if _has_table(db, "issue_ballot_revisits"):
        pending.update(
            row[0]
            for row in db.execute(
                """SELECT DISTINCT j.doc_id FROM issue_ballot_revisits r
               JOIN jobs j ON j.id=r.discussion_job WHERE r.checked=0"""
            )
        )
    return pending


def _discovery_holds(db, discovery_docs):
    if not discovery_docs:
        return {}
    # Job ids are immutable for a source version and disappear on withdrawal.
    receipt = (
        "AND NOT EXISTS(SELECT 1 FROM cpt_released_sources s WHERE s.job_id=j.id)"
        if _has_table(db, "cpt_released_sources")
        else ""
    )
    return dict(
        db.execute(
            f"""SELECT j.id,j.doc_id FROM jobs j
            WHERE j.doc_id IN (SELECT value FROM json_each(?)) {receipt}""",
            (json.dumps(sorted(discovery_docs)),),
        )
    )


def _snapshot_holds(db, pending_docs, discovery_docs):
    waiting = dict(db.execute(_pending_members_sql()))
    held = (
        dict(
            db.execute(
                _pending_members_sql(
                    require_publication=True,
                    has_first_raw=_has_table(db, "cpt_first_raw_members"),
                )
            )
        )
        if waiting
        else {}
    )
    blocked_jobs = _discovery_holds(db, discovery_docs)
    blocked_topics = set()
    if pending_docs or held:
        withdrawals = {
            r[0]
            for r in db.execute(
                "SELECT claim_id FROM withdrawal_reviews WHERE reviewed_at IS NULL"
            )
        }
        citations = list(
            db.execute(
                """SELECT DISTINCT p.topic_id,c.id,j.doc_id FROM history_publications p
               JOIN json_each(p.report,'$.sentences') s
               JOIN json_each(s.value,'$.evidence_ids') evidence
               JOIN claims c ON c.id=evidence.value JOIN jobs j ON j.id=c.job_id
               WHERE p.valid=1"""
            )
        )
        blocked_topics = {
            tid
            for tid, cid, doc in citations
            if doc in pending_docs or cid in withdrawals
        }
        held.update((cid, doc) for tid, cid, doc in citations if tid in blocked_topics)
        for tid, cid, _ in citations:
            if tid not in blocked_topics:
                held.pop(cid, None)
    withheld_docs = pending_docs | set(held.values()) | set(blocked_jobs.values())
    return waiting, blocked_jobs, held, blocked_topics, withheld_docs


def _status(db, totals, pending_docs, discovery_docs, pending_members, withheld_docs):
    pending_evidence_docs = {doc_id for _, doc_id in pending_members}
    cases = db.execute(
        """SELECT count(*),count(CASE WHEN action='defer' THEN 1 END)
           FROM cases WHERE status='open'"""
    ).fetchone()
    return {
        "documents": len(totals),
        "processed_documents": len(totals) - len(pending_docs),
        "pending_documents": len(pending_docs | discovery_docs | pending_evidence_docs),
        "withheld_documents": len(withheld_docs),
        "pending_extraction_documents": len(pending_docs),
        "pending_discovery_documents": len(discovery_docs),
        "pending_topic_documents": len(pending_evidence_docs),
        "pending_topics": db.execute(
            "SELECT count(*) FROM history_topics WHERE dirty=1 AND state!='idle'"
        ).fetchone()[0],
        "open_cases": cases[0],
        "review_required": cases[1],
        "pending_issue_reviews": (
            db.execute(
                "SELECT count(*) FROM issue_membership_reviews WHERE status='pending'"
            ).fetchone()[0]
            if _has_table(db, "issue_membership_reviews")
            else 0
        ),
        "limited_recall_issues": (
            db.execute(
                "SELECT count(*) FROM issue_candidates WHERE truncated=1 AND status!='merged'"
            ).fetchone()[0]
            if _has_table(db, "issue_candidates")
            else 0
        ),
        "original": None,
        "residual": None,
        "rewrite": None,
        "rewritten": None,
    }


def cpt_status(store):
    """Lightweight ledger counts; text counts are populated by an actual export."""
    with store._db() as db:
        db.execute("BEGIN")
        totals, pending_docs = _inventory(db)
        discovery_docs = _pending_discovery_docs(db)
        waiting, _, _, _, withheld = _snapshot_holds(db, pending_docs, discovery_docs)
        return _status(
            db, totals, pending_docs, discovery_docs, waiting.items(), withheld
        )


def _digest(hasher, value):
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    hasher.update(len(data).to_bytes(8, "big"))
    hasher.update(data)


def _legacy_overlap(left, right):
    # Old ledgers only retained text. An exact, substantial suffix/prefix of
    # consecutive ordered chunks is the strongest evidence available there.
    # Never collapse two complete identical chunks: separate records can repeat.
    minimum = 12
    if len(right) < minimum or len(left) < minimum or left == right:
        return 0
    pos = max(0, len(left) - len(right))
    while True:
        pos = left.find(right[:minimum], pos)
        if pos < 0:
            return 0
        if right.startswith(left[pos:]):
            return len(left) - pos
        pos += 1


def _place(rows):
    # Each lane is a single coordinate system. Trusted document coordinates
    # take precedence. Legacy chunks lacking an order remain independent.
    for row in rows:
        if row["ordinal"] is None:
            ordinal = re.search(r"-chunk-(\d+)$", row["chunk_id"])
            row["ordinal"] = int(ordinal.group(1)) if ordinal else None
    rows.sort(key=lambda r: (r["ordinal"] is None, r["ordinal"] or 0, r["id"]))
    previous = None
    for row in rows:
        start, end = row["start"], row["end"]
        if start is not None and end is not None:
            if start < 0 or end - start != len(row["text"]):
                raise ValueError(f"Invalid document span for {row['chunk_id']}")
            row.update(lane="document", offset=start)
        else:
            overlap = 0
            if (
                previous
                and previous["lane"] != "document"
                and previous["ordinal"] is not None
                and row["ordinal"] == previous["ordinal"] + 1
            ):
                overlap = _legacy_overlap(previous["text"], row["text"])
            if overlap:
                row.update(
                    lane=previous["lane"],
                    offset=previous["offset"] + len(previous["text"]) - overlap,
                )
            else:
                row.update(lane=row["id"], offset=0)
        previous = row


def _union(spans):
    result = []
    for start, end in sorted(spans):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def _source(row, doc_version, start, end):
    source = {
        "doc_id": row["doc_id"],
        "doc_version": doc_version,
        "chunk_id": row["chunk_id"],
        "file_path": row["file_path"],
        "start": start,
        "end": end,
    }
    if row["lane"] == "document":
        source.update(doc_start=row["offset"] + start, doc_end=row["offset"] + end)
    return source


def _document(rows, by_job, pending_ids, sources, raw_output, blocked_jobs):
    _place(rows)
    digest = hashlib.sha256()
    for row in rows:
        _digest(digest, [row["chunk_id"], row["text"]])
    version = digest.hexdigest()
    lanes = defaultdict(list)
    masks = defaultdict(list)
    for row in rows:
        lane = row["lane"]
        lanes[lane].append(row)
        for claim in by_job.get(row["id"], ()):
            start = claim["start_offset"]
            quote = claim["quote"]
            end = start + len(quote)
            if start < 0 or not quote or row["text"][start:end] != quote:
                raise ValueError(f"Evidence {claim['id']} no longer matches its source")
            masks[lane].append((row["offset"] + start, row["offset"] + end))
            if claim["id"] not in pending_ids:
                sources[claim["id"]] = {
                    **_source(row, version, start, end),
                    "claim_id": claim["id"],
                }

    raw = []
    overlaps = []
    for lane, members in lanes.items():
        covered = _union(masks[lane])
        mask_index = 0
        # The frontier covers adjacent overlap in both directions, including
        # a citation in a later chunk that removes content from an earlier one.
        frontier = 0
        previous = None
        for row in sorted(members, key=itemgetter("offset")):
            if row["id"] in blocked_jobs:
                continue
            offset, text = row["offset"], row["text"]
            limit = offset + len(text)
            start = max(offset, frontier)
            if previous and offset < frontier:
                overlap_end = min(limit, frontier)
                left = offset - previous["offset"]
                overlap_chars = overlap_end - offset
                if (
                    previous["text"][left : left + overlap_chars]
                    != text[:overlap_chars]
                ):
                    raise ValueError(
                        f"Overlapping source text differs for {row['chunk_id']}"
                    )
                overlaps.append(
                    {
                        "chunk_id": row["chunk_id"],
                        "start": 0,
                        "end": overlap_chars,
                        "same_as": previous["chunk_id"],
                        "same_as_start": left,
                        "basis": "position"
                        if lane == "document"
                        else "legacy_boundary",
                    }
                )
            if limit <= start:
                continue
            previous, frontier = row, limit
            while mask_index < len(covered) and covered[mask_index][1] <= start:
                mask_index += 1
            index = mask_index
            free = []
            cursor = start
            while index < len(covered) and covered[index][0] < limit:
                left, right = covered[index]
                if cursor < left:
                    free.append((cursor - offset, left - offset))
                cursor = max(cursor, right)
                index += 1
            if cursor < limit:
                free.append((cursor - offset, limit - offset))
            for left, right in free:
                content = text[left:right]
                if not content.strip():
                    continue
                kind = "original" if (left, right) == (0, len(text)) else "residual"
                raw.append(
                    (
                        row["ordinal"] is None,
                        row["ordinal"] or 0,
                        row["id"],
                        left,
                        {
                            "id": f"source-{row['id']}:{left}-{right}",
                            "kind": kind,
                            "text": content,
                            "sources": [_source(row, version, left, right)],
                        },
                    )
                )
    raw_output.extend(item[-1] for item in sorted(raw, key=lambda r: r[:4]))
    return {
        "doc_id": rows[0]["doc_id"],
        "doc_version": version,
        "file_path": rows[0]["file_path"],
        "chunks": len(rows),
        "withheld_chunks": [r["chunk_id"] for r in rows if r["id"] in blocked_jobs],
        "legacy_position_chunks": sum(r["lane"] != "document" for r in rows),
        "overlaps": overlaps,
    }


def _touches(left, right):
    if "doc_end" in left and "doc_start" in right:
        return left["doc_end"] == right["doc_start"]
    return left["chunk_id"] == right["chunk_id"] and left["end"] == right["start"]


def _assembled_documents(paragraphs, chunk_order, order_basis, *, all_sources=False):
    """Lay out only released paragraphs; never read back text from withheld gaps."""
    groups = defaultdict(list)
    source_info = {}

    def position(source):
        doc_id = source["doc_id"]
        if order_basis[doc_id] == "document_offsets":
            return (source["doc_start"], 0)
        return (chunk_order[(doc_id, source["chunk_id"])], source["start"])

    for paragraph in paragraphs:
        sources = paragraph["sources"]
        docs = {s["doc_id"] for s in sources}
        for source in sources:
            source_info[source["doc_id"]] = {
                key: source[key] for key in ("doc_id", "doc_version", "file_path")
            }
        if all_sources and paragraph["kind"] == "rewrite":
            # Several claims may cite the same chunk. Insert the publication
            # once at its first cited span in each distinct source chunk.
            anchors = {}
            for source in sources:
                key = (source["doc_id"], source["chunk_id"])
                if key not in anchors or position(source) < position(anchors[key]):
                    anchors[key] = source
            for (doc_id, _), anchor in anchors.items():
                groups[("source", doc_id)].append((anchor, paragraph))
            continue
        if len(docs) == 1:
            group = ("source", sources[0]["doc_id"])
            anchor = min(sources, key=position)
        else:
            group = ("topic", str(paragraph["topic_id"]))
            anchor = None
        groups[group].append((anchor, paragraph))

    documents, manifest = [], []
    digest = hashlib.sha256()
    for (kind, key), entries in sorted(groups.items()):
        if kind == "source":
            entries.sort(key=lambda item: (position(item[0]), item[1]["id"]))
            title, basis = source_info[key]["file_path"], order_basis[key]
        else:
            title, basis = entries[0][1]["title"], "topic"
        pieces, ranges, paragraph_ids = [], [], []
        contributing_docs = set()
        cursor = 0
        previous_anchor = None
        previous_kind = None
        for anchor, paragraph in entries:
            separator = ""
            if pieces:
                # Splice in place when the two boundaries physically touch.
                # This also keeps surrounding Markdown delimiters against a
                # local rewrite. A removed cross-file quote leaves a gap.
                contiguous = (
                    previous_anchor is not None
                    and anchor is not None
                    and _touches(previous_anchor, anchor)
                    and (previous_kind != "rewrite" or paragraph["kind"] != "rewrite")
                )
                separator = "" if contiguous else "\n\n"
            pieces.extend((separator, paragraph["text"]))
            start = cursor + len(separator)
            cursor = start + len(paragraph["text"])
            paragraph_ids.append(paragraph["id"])
            ranges.append(
                {"paragraph_id": paragraph["id"], "start": start, "end": cursor}
            )
            if all_sources and paragraph["kind"] == "rewrite":
                ranges[-1]["anchor_source"] = anchor
            contributing_docs.update(s["doc_id"] for s in paragraph["sources"])
            previous_anchor, previous_kind = anchor, paragraph["kind"]
        doc = {
            "id": f"{kind}:{key}",
            "title": title,
            "paragraph_ids": paragraph_ids,
            "text": "".join(pieces),
        }
        record = {
            "id": doc["id"],
            "title": title,
            "kind": kind,
            "order_basis": basis,
            "paragraph_ids": paragraph_ids,
            "paragraph_ranges": ranges,
            "source_documents": [source_info[k] for k in sorted(contributing_docs)],
        }
        documents.append(doc)
        manifest.append(record)
        _digest(digest, [doc, record])
    return {
        "documents": documents,
        "document_manifest": manifest,
        "document_snapshot_id": digest.hexdigest(),
    }


def export_cpt(store, *, layout="paragraphs"):
    """Return body paragraphs with provenance; all reads use one SQLite snapshot."""
    if layout not in ("paragraphs", "documents", "documents_all_sources"):
        raise ValueError("Unknown CPT export layout")
    with store._db() as db:
        db.execute("BEGIN")
        totals, pending_docs = _inventory(db)
        discovery_docs = _pending_discovery_docs(db)
        waiting, blocked_jobs, held, blocked_topics, withheld = _snapshot_holds(
            db, pending_docs, discovery_docs
        )
        summary = _status(
            db, totals, pending_docs, discovery_docs, waiting.items(), withheld
        )
        publications = []
        cited = set()
        for row in db.execute(
            """SELECT p.topic_id,p.revision,p.report,t.title
               FROM history_publications p JOIN history_topics t ON t.id=p.topic_id
               WHERE p.valid=1 ORDER BY p.topic_id"""
        ):
            lines = json.loads(row["report"])["sentences"]
            ids = sorted({cid for line in lines for cid in line["evidence_ids"]})
            if not ids:
                raise ValueError(
                    f"Published topic {row['topic_id']} has no cited evidence"
                )
            publications.append((row, "".join(line["text"] for line in lines), ids))
            cited.update(ids)
        by_job = defaultdict(list)
        claims = {}
        pending_ids = held.keys()
        for claim in db.execute(
            """SELECT c.*,j.doc_id FROM claims c JOIN jobs j ON j.id=c.job_id
               WHERE c.id IN (SELECT value FROM json_each(?))""",
            (json.dumps(sorted(cited | pending_ids)),),
        ):
            by_job[claim["job_id"]].append(claim)
            claims[claim["id"]] = claim
        if cited - claims.keys():
            raise ValueError("Published topic cites missing or withdrawn evidence")
        position_table = _has_table(db, "cpt_chunk_positions")
        position_fields = (
            "p.start,p.end,p.ordinal"
            if position_table
            else "NULL start,NULL end,NULL ordinal"
        )
        join = (
            "LEFT JOIN cpt_chunk_positions p USING(doc_id,chunk_id)"
            if position_table
            else ""
        )
        rows = db.execute(
            f"""SELECT j.id,j.doc_id,j.chunk_id,j.text,j.file_path,{position_fields}
                FROM jobs j {join} ORDER BY j.doc_id,j.id"""
        )
        paragraphs, documents, sources = [], [], {}
        chunk_order, order_basis = {}, {}
        for doc_id, group in groupby(rows, key=itemgetter("doc_id")):
            if doc_id not in pending_docs:
                members = [dict(r) for r in group]
                documents.append(
                    _document(
                        members,
                        by_job,
                        pending_ids,
                        sources,
                        paragraphs,
                        blocked_jobs,
                    )
                )
                if layout != "paragraphs":
                    # _place has assigned legacy ordinals where known and sorted
                    # the members. Unknown order falls back to ledger job order.
                    if all(r["lane"] == "document" for r in members):
                        order_basis[doc_id] = "document_offsets"
                    elif all(r["ordinal"] is not None for r in members):
                        order_basis[doc_id] = "chunk_order"
                    else:
                        order_basis[doc_id] = "chunk_order_then_ledger"
                    for rank, member in enumerate(members):
                        chunk_order[(doc_id, member["chunk_id"])] = rank
        for row, text, ids in publications:
            if row["topic_id"] in blocked_topics:
                continue
            paragraphs.append(
                {
                    "id": f"topic-{row['topic_id']}-v{row['revision']}",
                    "kind": "rewrite",
                    "topic_id": row["topic_id"],
                    "revision": row["revision"],
                    "title": row["title"],
                    "text": text,
                    "sources": [sources[i] for i in ids],
                }
            )
        digest = hashlib.sha256()
        counts = dict.fromkeys(("original", "residual", "rewrite"), 0)
        for paragraph in paragraphs:
            counts[paragraph["kind"]] += 1
            _digest(digest, paragraph)
        summary.update(counts, rewritten=counts["rewrite"], paragraphs=len(paragraphs))
        snapshot = {
            "snapshot_id": digest.hexdigest(),
            "summary": summary,
            "manifest": {
                "documents": documents,
                "pending_extraction": sorted(pending_docs),
                "pending_discovery": sorted(discovery_docs),
                "pending_topic_documents": sorted(set(waiting.values())),
                "withheld_documents": sorted(withheld),
                "withheld_claims": sorted(held),
                "withheld_publications": sorted(blocked_topics),
                "version_basis": "sha256 of ordered ledger chunk ids and texts",
            },
            "paragraphs": paragraphs,
        }
    if layout != "paragraphs":
        snapshot.update(
            _assembled_documents(
                paragraphs,
                chunk_order,
                order_basis,
                all_sources=layout == "documents_all_sources",
            )
        )
    return snapshot
