"""Durable document inventory and source coordinates for corpus exports."""

import json
import re
from collections import defaultdict

from lightrag.constants import GRAPH_FIELD_SEP

SCHEMA = """
CREATE TABLE IF NOT EXISTS cpt_withdrawn_documents(doc_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS cpt_recovery_gaps(doc_id TEXT PRIMARY KEY, error TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cpt_withdrawal_evidence(
    review_id INTEGER PRIMARY KEY REFERENCES withdrawal_reviews ON DELETE CASCADE,
    evidence TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cpt_joint_claims(
    job_id INTEGER PRIMARY KEY REFERENCES jobs ON DELETE CASCADE, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cpt_subject_aliases(
    job_id INTEGER PRIMARY KEY REFERENCES jobs ON DELETE CASCADE, aliases TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cpt_claim_graph(
    job_id INTEGER PRIMARY KEY REFERENCES jobs ON DELETE CASCADE, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cpt_document_inventory(
    doc_id TEXT PRIMARY KEY, expected_chunks INTEGER NOT NULL CHECK(expected_chunks >= 0)
);
CREATE TABLE IF NOT EXISTS cpt_chunk_positions(
    doc_id TEXT NOT NULL, chunk_id TEXT NOT NULL, ordinal INTEGER, start INTEGER, end INTEGER,
    PRIMARY KEY(doc_id,chunk_id),
    FOREIGN KEY(doc_id,chunk_id) REFERENCES jobs(doc_id,chunk_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS cpt_positions_order ON cpt_chunk_positions(doc_id,ordinal);
"""


def attach_subject_aliases(chunks, original, resolved, decisions):
    """Carry source-local identities and endpoint pairs already produced by the merge."""
    targets = defaultdict(lambda: defaultdict(set))
    pairs = defaultdict(set)
    uncertain = {
        (d["source"], d.get("target") or d["source"])
        for d in decisions
        if d.get("reason") in {"ambiguous_margin", "invalid_type"}
    }

    def record_target(source, name, canonical):
        for chunk_id in (source or "").split(GRAPH_FIELD_SEP):
            if chunk_id in chunks:
                targets[chunk_id][name].add(
                    None if (name, canonical) in uncertain else canonical
                )

    fragment_scopes = False
    for nodes, edges in resolved:
        for canonical, records in nodes.items():
            for record in records:
                record_target(record.get("source_id"), canonical, canonical)
                for alias in record.get("_resolution_aliases", ()):
                    fragment_scopes = True
                    if alias.get("name"):
                        record_target(
                            alias.get("source_id") or record.get("source_id"),
                            alias["name"],
                            canonical,
                        )
        for (left, right), records in edges.items():
            pair = tuple(sorted((left, right)))
            for record in records:
                for chunk_id in (record.get("source_id") or "").split(GRAPH_FIELD_SEP):
                    if chunk_id in chunks and left != right:
                        pairs[chunk_id].add(pair)
                        for name in pair:
                            targets[chunk_id][name].add(
                                None if (name, name) in uncertain else name
                            )
    if not fragment_scopes:
        # The basic resolver maps a source name consistently across this merge.
        # Enterprise decisions can split that name by scope; only its fragments
        # above authorize a mapping for a particular source chunk.
        merged = {
            d["source"]: d["target"]
            for d in decisions
            if d.get("reason") == "merged" and d.get("target")
        }
        if merged:
            for nodes, _ in original:
                for name, records in nodes.items():
                    if name in merged:
                        for record in records:
                            record_target(record.get("source_id"), name, merged[name])
    for chunk_id, chunk in chunks.items():
        if not isinstance(chunk, dict):
            continue
        chunk.pop("_cpt_subject_aliases", None)
        chunk.pop("_cpt_claim_graph", None)
        if chunk_id not in targets:
            continue
        # A null target marks an ambiguous identity. An absent name means the
        # graph extraction supplied no identity for this claim's business object.
        names = {
            name: next(iter(values)) if len(values) == 1 else None
            for name, values in targets[chunk_id].items()
        }
        chunk["_cpt_claim_graph"] = {"names": names, "edges": sorted(pairs[chunk_id])}
        aliases = {name: target for name, target in names.items() if name != target}
        if aliases:
            chunk["_cpt_subject_aliases"] = aliases


def claim_graph_anchor(graph, claim):
    """Return this claim's resolved subject and its evidenced relation partners."""
    if not graph:
        return None, ()
    names = graph["names"]
    canonical = names.get(claim["subject"])
    if canonical is None:
        return None, ()
    adjacent = {
        right if left == canonical else left
        for left, right in graph["edges"]
        if canonical in (left, right)
    }
    if not adjacent:
        return canonical, ()
    # Relation extraction is per chunk; only attach a partner when the
    # claim's own verbatim quote or value actually names that endpoint.
    value = names.get(claim.get("value", ""))
    if value in adjacent:
        return canonical, (value,)
    quote = claim["quote"]
    mentioned = sorted(
        (name for name in names if len(name) > 1 and name in quote),
        key=len,
        reverse=True,
    )
    partners = set()
    for name in mentioned:
        # Consume the longest names first: 李明华 does not also identify 李明.
        # Latin acronyms must stand on their own even within a Chinese sentence.
        if name.isascii():
            remaining = re.sub(
                r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])",
                "\0",
                quote,
            )
        else:
            remaining = quote.replace(name, "\0")
        if remaining != quote and names[name] in adjacent:
            partners.add(names[name])
        quote = remaining
    return canonical, tuple(sorted(partners))


def replaces_version(previous, chunks):
    previous_count = 0
    for chunk_id, text in previous:
        previous_count += 1
        chunk = chunks.get(chunk_id)
        if chunk is None or text != (
            chunk if isinstance(chunk, str) else chunk["content"]
        ):
            return True
    return previous_count > 0 and previous_count != len(chunks)


def register_chunks(db, doc_id, file_path, chunks, state, expected_chunks=None):
    if expected_chunks is not None:
        db.execute(
            """INSERT INTO cpt_document_inventory VALUES(?,?) ON CONFLICT(doc_id)
               DO UPDATE SET expected_chunks=excluded.expected_chunks""",
            (doc_id, expected_chunks),
        )
    records = []
    positions = []
    joint = []
    aliases = []
    graph = []
    for chunk_id, chunk in chunks.items():
        if isinstance(chunk, str):
            content = chunk
        else:
            content = chunk["content"]
            start, end = chunk.get("source_char_start"), chunk.get("source_char_end")
            if not (
                type(start) is int
                and type(end) is int
                and start >= 0
                and end - start == len(content)
            ):
                start = end = None
            order = chunk.get("chunk_order_index")
            positions.append((doc_id, chunk_id, order, start, end))
            if chunk.get("_cpt_joint_claims"):
                joint.append((chunk["_cpt_joint_claims"], doc_id, chunk_id, content))
            if chunk.get("_cpt_subject_aliases"):
                aliases.append(
                    (
                        json.dumps(chunk["_cpt_subject_aliases"], ensure_ascii=False),
                        doc_id,
                        chunk_id,
                        content,
                    )
                )
            if chunk.get("_cpt_claim_graph"):
                graph.append(
                    (
                        json.dumps(chunk["_cpt_claim_graph"], ensure_ascii=False),
                        doc_id,
                        chunk_id,
                        content,
                    )
                )
        records.append((doc_id, chunk_id, file_path, content, state))
    db.executemany(
        """INSERT INTO jobs(doc_id,chunk_id,file_path,text,state) VALUES(?,?,?,?,?)
        ON CONFLICT(doc_id,chunk_id) DO UPDATE SET state=excluded.state
        WHERE jobs.state='staged' AND excluded.state='queued'""",
        records,
    )
    db.executemany(
        """INSERT INTO cpt_chunk_positions(doc_id,chunk_id,ordinal,start,"end")
           VALUES(?,?,?,?,?) ON CONFLICT(doc_id,chunk_id) DO UPDATE SET
           ordinal=coalesce(excluded.ordinal,cpt_chunk_positions.ordinal),
           start=coalesce(excluded.start,cpt_chunk_positions.start),
           "end"=coalesce(excluded."end",cpt_chunk_positions."end")""",
        positions,
    )
    if state == "staged":
        # A retry can resolve a previously mapped alias differently. Only the
        # new attempt's still-unpublished evidence may be replaced here.
        staged = """SELECT id FROM jobs WHERE doc_id=? AND state='staged'
                    AND chunk_id IN (SELECT value FROM json_each(?))"""
        params = (doc_id, json.dumps(list(chunks)))
        db.execute(
            "DELETE FROM cpt_subject_aliases WHERE job_id IN (" + staged + ")", params
        )
        db.execute(
            "DELETE FROM cpt_claim_graph WHERE job_id IN (" + staged + ")", params
        )
        db.execute(
            "DELETE FROM cpt_joint_claims WHERE job_id IN (" + staged + ")", params
        )
    db.executemany(
        """INSERT OR IGNORE INTO cpt_joint_claims(job_id,payload)
           SELECT id,? FROM jobs WHERE doc_id=? AND chunk_id=? AND text=?""",
        joint,
    )
    db.executemany(
        """INSERT INTO cpt_subject_aliases(job_id,aliases)
           SELECT id,? FROM jobs WHERE doc_id=? AND chunk_id=? AND text=?
               AND state IN ('staged','queued')
           ON CONFLICT(job_id) DO UPDATE SET aliases=excluded.aliases""",
        aliases,
    )
    db.executemany(
        """INSERT INTO cpt_claim_graph(job_id,payload)
           SELECT id,? FROM jobs WHERE doc_id=? AND chunk_id=? AND text=?
               AND state IN ('staged','queued')
           ON CONFLICT(job_id) DO UPDATE SET payload=excluded.payload""",
        graph,
    )
