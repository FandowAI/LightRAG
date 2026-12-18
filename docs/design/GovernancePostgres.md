# Managed PostgreSQL governance

One managed batch owns one ledger. `GovernanceStore` opens the PostgreSQL
schema named by the private `.pg.json` sibling of the old ledger. The binding
checks the batch ID, ledger basename and schema version. `pg_governance: true`
in the pinned worker settings makes a missing marker fatal. The JSON stores
the credential **path**, not a DSN. Other workspaces still use SQLite.

## Cutover

1. Install the locked `offline-storage` dependencies. Check available disk,
   WAL, connections, and backups. Use a separate database for integration
   tests (`GOV_TEST_DSN_FILE` points to a private file).
2. Drain ingestion and stop the batch worker. Hold the runtime lock and
   workspace writer claim until the switch is finished. Back up the current
   PostgreSQL rows, workspace and SQLite ledger including its WAL. Initialize
   the source using the current SQLite store and `IssueIndex` before importing
   a legacy ledger. Do not import a running ledger.
3. Call `lightrag.conflict_governance.pg_migration.migrate(path, batch,
   credentials)` with the original ledger path and an absolute private DSN
   file path. It creates a new schema, copies every table, restores sequence
   high water marks, builds indexes, validates foreign keys and installs the
   release, revisit and masking triggers. Triggers must not replay during COPY.
   The marker is published only after commit. A crash between commit and
   publication can leave an unreferenced schema; identify it by its
   `ledger_binding` before any cleanup.
4. Compare ordered source records against the frozen backup before resuming.
   Set `pg_governance`, `claim_workers`, `discovery_workers`, `topic_workers`
   in the batch's pinned settings. Start the same batch and check the
   governance status, evidence gaps, queue deltas and quota ledger. Resume
   the original pipeline after verifying its active revision and collections.
   Expired leases are reclaimed by the usual deadline and attempt checks.
5. Before the first PostgreSQL write by a worker, rollback can restore the
   prior settings and move the marker out of the way under the same fence.
   After that point the SQLite copy is historical only. Keep PostgreSQL as
   the authority; use its backups and transaction log for recovery.

## Pause the dedicated provider

Set `local_paused: true` with `local_governance: true`, or `bailian_paused: true`
with `bailian_governance: true`, in the batch's revision-pinned worker
settings before starting the worker. Keep the provider
binding in place: removing it could route governance to the ingestion model.
Evidence capture and recovery continue. Claims, issue discovery, debates and
topic drafts stay in the ledger without workers taking new leases. Direct
provider calls are refused. Resume only after restoring the intended provider
and explicitly clearing the pause on a subsequent worker start.

## Concurrency

The synchronous ledger API runs in worker threads over a bounded psycopg
pool. Claim and discovery leases use `FOR UPDATE SKIP LOCKED`. Draft
admission serializes only the capacity check and reservation. The page
loader rechecks the token under a row lock; a crash in between leaves a
recoverable lease. Independent job indexing, queue readers and draft
preparation use shared transaction advisory locks. Cross-topic transitions,
withdrawal, final decisions and publication use the exclusive side of that
fence. Model calls never hold a connection or lock. Read snapshots use
repeatable read. The worker reports aggregate pool, fence and transaction
times without query parameters.

Each PostgreSQL ledger owns separate executors for background work (12),
drained background writes (2), and foreground document staging and commit
(2). These are scheduling limits, not permission to bypass the advisory
fence. Keep headroom in the 20-connection pool for direct callers. Shutdown
joins the executors before closing connections. A read snapshot filters
single-passage candidates and already synchronized memberships before
promotion; a late unregistered member of a linked topic still needs a
handoff. Every actual promotion rechecks the lease and evidence under the
exclusive fence. During a manual retry freeze or scan classification the
evidence sweep waits without a reservation, then reacquires admission before
reading that document. A scan can trigger both phases in sequence.

Scoped recall fetches counts for all selected issues in one query and the
matched examples in a second. Counts cover full membership. Examples must
still belong to the same issue as in the initial shortlist, even if the
issue was edited between statements. The original per-issue order and
descending claim IDs are retained.

The dialect adapter only handles the repository's static SQL. Changes to
ledger schemas, triggers, SQLite-specific functions, JSON predicates or
generated IDs must be checked on both backends. Existing PostgreSQL schemas
require an explicit versioned upgrade before accepting incompatible changes.
