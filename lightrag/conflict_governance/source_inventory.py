"""Durable document inventory and source coordinates for corpus exports."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS cpt_withdrawn_documents(doc_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS cpt_recovery_gaps(doc_id TEXT PRIMARY KEY, error TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cpt_withdrawal_evidence(
    review_id INTEGER PRIMARY KEY REFERENCES withdrawal_reviews ON DELETE CASCADE,
    evidence TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cpt_joint_claims(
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
        records.append((doc_id, chunk_id, file_path, content, state))
    db.executemany(
        """INSERT INTO jobs(doc_id,chunk_id,file_path,text,state) VALUES(?,?,?,?,?)
        ON CONFLICT(doc_id,chunk_id) DO UPDATE SET state=excluded.state
        WHERE jobs.state='staged' AND excluded.state='queued'""",
        records,
    )
    db.executemany(
        """INSERT INTO cpt_chunk_positions(doc_id,chunk_id,ordinal,start,end)
           VALUES(?,?,?,?,?) ON CONFLICT(doc_id,chunk_id) DO UPDATE SET
           ordinal=coalesce(excluded.ordinal,ordinal),start=coalesce(excluded.start,start),
           end=coalesce(excluded.end,end)""",
        positions,
    )
    db.executemany(
        """INSERT OR IGNORE INTO cpt_joint_claims(job_id,payload)
           SELECT id,? FROM jobs WHERE doc_id=? AND chunk_id=? AND text=?""",
        joint,
    )
