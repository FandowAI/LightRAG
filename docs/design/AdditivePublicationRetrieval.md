# Additive retrieval of published histories

This is an opt-in path for managed PostgreSQL or SQLite retrieval and answer
generation (`mix`, `hybrid`, `local`, `global`, `naive`). Exact
graph traversals, and the claims/current-policy endpoints retain their own
contracts. A history is **not** an approved current policy. Treat an original
with `has_conflict` as source material, not a current verdict.

## Storage and rollout

Run `scripts/sync_rewrite_vectors.py --spec <private generation spec.json>
--credentials <private dotenv> --concurrency 2` from a private directory with
the checkout on `PYTHONPATH`. The process uses the same Qwen 4096-dimension
embedding routes, uncached reference probes, and quota registry as the pinned
batch. Keep one supervised instance per batch. Restart on failure with
backoff. Stop the indexer before a workspace reset or embedding migration.

The indexer reads valid publication keys, compares them with the Milvus
primary keys, upserts missing/incomplete versions and deletes obsolete keys.
It reads reports only for missing versions. A key is `topic:revision:part:count`.
The derived collection contains vectors and character offsets, not reports,
reviewer notes or current-policy text. The input includes a title and up to
800 body tokens, with sentence-boundary preference and 80-token overlap.
The next reconciliation catches publications changed during backfill.
Normal reconciliation runs every two minutes plus processing time.

The sibling `<ledger-stem>.vectors.json` is a **progress estimate**, never
an activation signal. Verify the collection identity, current valid keys and
parts independently after catch-up. Check representative questions against
the previous path, including revocations and unrelated sentences, and measure
concurrency with ingestion active. Only after verification atomically install
the `index` object (not the entire progress file) as a private mode-0600
`<ledger-stem>.additive.json` beside the ledger. Removing that switch
returns new requests to the previous projection without rebuilding data.
Never reuse the switch across workspaces, reset collections or vector spaces.

SQLite indexers open a read-only transaction and check the ledger inode before
each batch. Uncached workspaces support local Qwen3-VL on port 9622, the
4096-dimensional FP8 profile, and the 1024-dimensional Qwen3-Embedding-0.6B
profile. Retain each managed endpoint binding for the lifetime of its index.
Validate representative stored document vectors before
starting a new index. A pinned replica must pass both reference probes. A
primary failing the live comparison stays quarantined until recovery passes
both probes. Without a verified pin a mismatch still stops startup.

Set `local_bce: true` in the activation JSON only after testing the loopback
Cohere-compatible BCE endpoint on port 9623. It receives 192-token segments
and has a 60-second deadline. No remote credentials are forwarded. With
reranking enabled, incomplete scores fail the request, including on timeout.
Explicit `enable_rerank: false` remains available for diagnostics.

## Retrieval contract

The reader reuses the question embedding. Overfetching allows stale versions
to be discarded. A single repeatable-read ledger snapshot authorizes vector
hits, looks up source links, and supplies the published text. A denied,
excluded, withdrawn or unverified contributor blocks its whole raw chunk.
For fully authorized sources the original text survives. Affected graph
summaries are still withheld. Missing vectors cannot override ledger policy.
An index failure fails the request instead of treating it as an empty hit.

`rewrite_top_k` (1–100, default 20) applies to independent semantic hits.
`include_original` and `include_rewritten` select chunk types (at least one).
All three switches including `enable_evidence_expansion` default to true.
With these defaults, each authorized original is one ranking document.
Its `content` starts with the unmodified source, followed by each linked
published discussion once, labeled with its versioned ID in `related_rewrites`.
These discussions do not grant final decision authority. A vector part brings
in the full linked discussion. Each source of a shared discussion keeps its
own context. The same publication never competes separately once attached.
Direct hits may recover up to three authorized sources per publication.
Blocked sources remain hidden; an authorized sibling can supply the context.
Published hits without usable source text can still appear independently.
The first 100 source seeds and up to 100 additional sources feed at most
100 ranking documents. BCE aggregates segment scores per document; threshold,
Top-K and token truncation keep or drop the complete document. Explicit
single-type or expansion-disabled diagnostics retain separate records.
Standalone `span` uses half-open character offsets in the published text.

`metadata.timings_ms` contains the stages executed for that request. The
priority queue wait is cumulative and overlaps stage times. The total includes
retrieval and cleanup, not HTTP transit. Index refresh and ingestion are
separate workloads; do not infer end-to-end QPS from vector-only measurements.
