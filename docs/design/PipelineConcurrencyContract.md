# Pipeline Concurrency Contract

Read this before changing `lightrag/pipeline.py`, `lightrag/kg/pipeline_ingress.py`, `pipeline_status` fields, or any `/documents/*` endpoint that enqueues, scans, clears or deletes. Summary in [AGENTS.md](../../AGENTS.md#pipeline-concurrency-contract).

The document ingestion pipeline coordinates concurrent writers through `pipeline_status` (a per-workspace shared dict in `lightrag.kg.shared_storage`). These fields are mutated under `get_namespace_lock("pipeline_status", workspace=...)`:

- **`busy`**: any pipeline-busy state. Set by the processing loop, by destructive jobs (clear / per-doc delete), AND by an **admin graph write** on a graph storage that declares `requires_single_writer` (`NetworkXStorage` only; see *Admin graph writes* below). So `busy` now has a holder that is not a pipeline job. On its own, `busy=True` does NOT block enqueue — see `destructive_busy` for the exclusive subset.
- **`destructive_busy`**: the busy job is `/documents/clear` or `/documents/{doc_id}` (delete). These DROP storages and remove input files; a concurrent enqueue accepted in this window would write to storage being torn down and silently lose the document. Reservation and the enqueue last-line guard reject when this is True.
- **`scanning`**: a `/documents/scan` task is running (whole lifecycle: classification + processing). Used by the `/scan` endpoint to refuse overlapping scans. Does NOT on its own block uploads/inserts.
- **`scanning_exclusive`**: True only during the scan task's classification phase, when `run_scanning_process` is reading `doc_status` to classify files (PROCESSED → archive, FAILED-without-`full_docs` → retry-as-new, etc.) and possibly deleting stale stubs. Reservation and the enqueue last-line guard reject when this is set. Cleared before the scan transitions to its processing phase, allowing concurrent uploads to land while scan-driven processing finishes.
- **`manual_freeze_requested`**: a manual FAILED retry (`/documents/reprocess_failed` or `/documents/scan`) has frozen new ingress while it drains the pipeline to idle and exclusively resets FAILED→PENDING (set in `_begin_manual_drain` together with `manual_phase=DRAIN_TO_IDLE` and `manual_owner`, never a freeze flag without an owner). Reservation and the enqueue last-line guard reject when this is True; the guard lifts it for `from_scan=True`, because the scan drives the manual operation and must not self-block. A reservation taken BEFORE the freeze is deliberately NOT refused — it is allowed to finish, and DRAIN_TO_IDLE waits for `pending_enqueues` to reach zero, which is what makes the reset exclusive.
- **`pending_enqueues`**: count of `/upload`, `/text`, `/texts` requests that have reserved a slot (via `_reserve_enqueue_slot`) and **have not yet finished enqueuing**. It covers admission → the enqueue's last storage write, NOT the bg task's lifetime: every bg task that goes on to drive processing releases the slot in between, via `_release_admission_after_enqueue`. Read by the scan endpoint and by the destructive reservation to refuse starting while an enqueue is mid-flight, and waited on by `DRAIN_TO_IDLE`.
  - **Why the slot stops at the enqueue, not at the bg task's end.** A bg task that keeps its slot while calling `apipeline_process_enqueue_documents` becomes the processing run *holding the very token the drain waits for*: `DRAIN_TO_IDLE` waits for `pending_enqueues == 0`, which only that run can reach, and only by returning, which it cannot do until the wait ends. The core enqueue already releases its own self-minted token at this exact point (`_reserve_ingress_slot`'s exit stack), so the API layer is simply matching it.
  - **Accepted residue.** Between that release and the processing run's `busy` reservation there is a window where a scan or a destructive clear may now slip in, which the wider count used to cover. It is the same window the SDK path (`ainsert`) has always had, and it heals the same way: the documents are already durable `PENDING` rows, and the refused processing call arms the auto-rescan flag, so the next run picks them up rather than leaving them stranded. A clear that wins the race deletes rows that were already committed and visible to it — which is what a clear means, and the same outcome it has for any document enqueued a moment earlier.
  - **Bounded wait.** `DRAIN_TO_IDLE`'s wait on this count is not unbounded: an in-flight set that does not change for `_MANUAL_DRAIN_ENQUEUE_STALL_SECONDS` fences the workspace with `manual_drain_enqueue_stalled`, so `POST /documents/recovery/force_reset` has something to clear (`_fence_stalled_enqueue_drain`). The stall evidence is re-checked in the same critical section that writes the fence (`fence_workspace_for_recovery(..., precondition=...)`): it was read under an earlier lock hold, and a producer that releases in that gap has just proved the drain can advance — fencing a workspace that recovered costs an operator a manual `force_reset` that no amount of waiting undoes. For THAT fence kind — and only that one — `force_reset` also drops the ORDINARY enqueue reservations out of `pending_enqueue_tokens` (recomputing `pending_enqueues` from what is left; a source-conflict repair's `kind="source_repair"` guard is never dropped, because clear/delete, scan classification and the manual reset all race its candidate re-read and demotion span — the response reports it as `retained_enqueue_reservations` and the workspace stays closed until that holder finishes or its process is restarted): the set is the blocker, so clearing the fence alone would keep `/documents/scan` and `/documents/clear` refused and make a re-issued `/documents/reprocess_failed` wait out the window and fence again, leaving a process restart as the only exit the bound exists to remove. The fence itself does NOT void the holders it named — a registered token is exempt from this one fence kind (`_stall_fence_exempts_reserved_token`), so a producer that was only slow still lands its documents as PENDING rows (unprocessable until the fence is cleared, since the processing reservation keeps refusing); every other fence kind still refuses it, because there storage may be half-committed. Accepted residue: an exempted producer that is MID-WRITE when force_reset drops its token loses the `pending_enqueues` count that keeps a destructive job out, so a `/documents/clear` right after may drop storages under it — inside what force_reset already declares, and not closable without a wedged holder reporting progress. And a producer that returns AFTER the force_reset finds its reservation gone, so with admission enabled its re-weight becomes a new reservation and may be refused after the client got 200 — `/upload` is recovered by the next `/documents/scan`, `/documents/text(s)` must be re-sent; with admission disabled the enqueue proceeds and only loses its exclusion against a concurrent destructive job, which `force_reset` already declares.

**Workspace pipeline ingress** (`lightrag/kg/pipeline_ingress.py`, resolved via `get_pipeline_ingress(workspace)`): a three-channel mailbox living beside `pipeline_status` (never inside it — the status dict is serialized into API responses). It is the pipeline's only wake-up channel; `doc_status` stays the source of truth (a dropped notification is recovered by the next run's initial strict scan). Enqueue publishes document messages under `pipeline_status_lock` (one `put_documents` batch RPC); a busy-refused `apipeline_process_enqueue_documents` arms the **auto-rescan** flag inside `acquire_processing_reservation`'s own critical section. At every quiescence point the loop decides, atomically under `pipeline_status_lock`, cancellation first (consumes nothing), then: earliest sticky **manual retry** request (peeked, one per cycle) > **auto-rescan** dirty flag (consumed atomically; the loop is the sole consumer and re-arms it if the follow-up strict query fails) > **document** channel non-empty (peeked via `counts()`; resolved by a bounded drain-then-strict-scan refetch that compacts provably-stale messages) > release `busy` (same critical section).

**FAILED retry semantics**: automatic runs resume only `_AUTO_RESUME_DOC_STATUSES` (PENDING + PROCESSING/PARSING/ANALYZING dead-process orphans). A FAILED document re-enters the pipeline exclusively through a sticky manual retry request published by `/documents/scan` (after its reservation is granted) or `/documents/reprocess_failed` (publish-first; pure storage-driven, no filesystem scan, no custom-chunk rollback). Each request grants at most ONE retry attempt (`_MANUAL_RETRY_DOC_STATUSES`, initial scan only) and is ACKed only after the FAILED→PENDING resets persist — a crash re-executes the request or leaves the docs PENDING for automatic recovery; a doc failing again stays FAILED until the next explicit request. All scheduling-control-plane `doc_status` queries use `get_docs_by_statuses(..., strict=True)` (complete-or-raise), and scheduler `full_docs` reads distinguish confirmed-absent (`None`) from backend errors (raise). Manual-intent endpoints start their work through `start_committed_background_task` (fence recheck + publish in one critical section; a post-commit cancellation never cancels the child).

Mutual-exclusion rules (all checked atomically inside the lock):

| Operation | Refuses if | Writes |
|---|---|---|
| `_reserve_enqueue_slot` (fences: `_INGRESS_FENCES`) | `scanning_exclusive`, `destructive_busy` or `manual_freeze_requested` — new reservations only; re-weighting one taken before the fence is not refused | `pending_enqueues++` |
| `apipeline_enqueue_documents` (last-line guard) | ((`scanning_exclusive` or `manual_freeze_requested`) and not `from_scan`) or `destructive_busy` | — |
| Scan endpoint reservation | `busy or scanning or pending_enqueues > 0` | `scanning = True` |
| `apipeline_process_enqueue_documents` entry | (already busy → arm ingress auto-rescan, return) | `busy = True` (NOT `destructive_busy`) |
| `clear_documents` / `delete_document` (synchronous reservation) | `busy or scanning or pending_enqueues > 0` | `busy = True`, `destructive_busy = True` |
| Admin graph write (`LightRAG._admin_write_gate`, `requires_single_writer` graph storage only) | `busy or scanning` (409, `detail` starts with `Pipeline is busy with another operation`); a peer admin write is WAITED for via the admin lock, 409 only after `ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT` (`detail` starts with `Another knowledge graph edit is in progress`) | `busy = True`, `busy_owner = {kind: "admin"}` (NOT `destructive_busy`) |

**Admin graph writes**: on a graph storage whose class declares `requires_single_writer = True` (`NetworkXStorage` — it reloads the whole graph on a peer commit and has no pending buffer to replay, so an uncommitted mutation is lost; no other storage is exposed), every public admin writer (`acreate_*`, `aedit_*`, `adelete_by_*`, `amerge_entities`, `ainsert_custom_kg`) runs inside `LightRAG._admin_write_gate`, in the fixed order *admin lock → `busy` reservation → per-entity keyed locks*:

- **Admin lock**: keyed lock `{workspace}:GraphAdmin` / `"admin"`, waited for (bounded by `ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT`, default 30 s, `LIGHTRAG_ADMIN_WRITE_LOCK_ACQUIRE_TIMEOUT`; the only bound on that wait, since the keyed lock polls with backoff and has no timeout of its own — a responsiveness knob, not a derivative of the ceiling). Serializes admin writes against each other. Taken first because the reservation refuses without waiting; taken outside the per-entity keys because `amerge_entities` takes several at once. The pipeline never takes it.
- **Reservation**: `acquire_reservation(owner_key="busy_owner", owner_kind="admin", flags={"busy": True}, reject_when=(busy, scanning))`. It does NOT set `destructive_busy` (an admin write drops nothing, so enqueue stays allowed). `kind="admin"` is in `_RERUNNABLE_RESERVATION_KINDS`: a dead admin owner is reclaimed without `recovery_required`, and the `busy_owner` reclaim branch clears the manual-freeze fields — already false, since the freeze is only ever set by a processing run that holds `busy`, which cannot coexist with an admin holder.
- **Hold ceiling**: `ADMIN_WRITE_MAX_HOLD_SECONDS` (`LIGHTRAG_ADMIN_WRITE_MAX_HOLD_SECONDS`, resolved PER INSTANCE as `max(180, 6 × default_embedding_timeout)` = 180 s at the default embedding timeout; derived so the two cannot drift apart, since the embedding round-trip runs inside the hold. An explicit value below the embedding timeout is refused at startup. The ceiling does NOT bound the admin lock: the lock is taken before it starts, released after it ends, and an in-flight commit runs past the expiry). While held, `busy` defers every pipeline start; dead-owner reclaim covers a dead process, not a hung one, so the hold is bounded. On expiry the write fails loud (500) and the `finally` releases both gates.
- **Release-time drive obligation**: a pipeline start during the hold reaches `acquire_processing_reservation`'s `busy` arm and is reduced to `pipeline_ingress.request_auto_rescan()` — sticky in the mailbox, but consumed only by a `busy` holder's quiescence decision, which an admin holder never runs. On release the gate reads `counts()["auto_rescan_pending"]` (non-consuming) and, if set, drives `apipeline_process_enqueue_documents()` once in a background task (strongly referenced, self-logging, skipped when the releasing task is being cancelled so the flag stays armed for the next scan or upload). No new `pipeline_status` field and no change to the fence branches. Under a **synchronous** wrapper (`create_entity`, `edit_relation`, …) the drive is AWAITED inline instead: `run_until_complete` stops the loop as soon as the admin coroutine returns, and a background task there parks after consuming the auto-rescan flag and taking `busy`, wedging the workspace under a live pid that dead-owner reclaim cannot reclaim. Such a call therefore blocks until the queue is drained, and only when a start was actually deferred.
- A **running or scanning pipeline still refuses** the admin write (409), as the router's `check_pipeline_busy_or_raise` snapshot already did; that check is kept as an early refusal before the embedding work. It refuses on `busy` **unless `busy_owner`'s kind is `admin`** (read with `reservation_owner_kind`): an admin-owned `busy` must reach the admin lock and queue there, or the bounded queueing above would apply to SDK callers only. An owner whose kind cannot be read is never exempt.

The contract permits **concurrent enqueue + processing**: a freshly-uploaded doc lands in `doc_status` while the loop is mid-batch, its document message is routed into the running batch by the in-batch feeder (or resolved at the batch boundary by the quiescence decision), and the doc processes without waiting for a new run.

## Managed extraction and graph publication

The private single-writer Neo4j/Milvus worker can enable `merge_workers`
in its batch/revision-pinned `embedding-cache.json`. `queue_capacity` limits
waiting tickets, not the active producers or consumers. Both drain passes
join the merge queue after joining the process queue. The process semaphore
can be released after the durable handoff; **busy** and the batch's in-flight
deduplication fence survive until all publications finish. A full queue
backpressures producers. Active names, aliases and endpoints are scheduling
hints only; the oldest ticket can be passed at most eight times.

With `rolling_ingestion` the managed worker reads up to 50 rows per strict
keyset page, through the same live workers. The cursor advances only after
validation. Multi-page runs use the immutable `(created_at, id)` order for
deduplication; mailbox notifications stay with the supervisor until drain.
Cancellation and a new manual request preempt the next page. During
`DRAIN_TO_IDLE`, the sticky request matching both the current run token and
the manual owner's request ID does not preempt its own rolling sweep.
For rolling ingestion only, owning that request does **not** freeze uploads.
After the last page and both worker joins, the supervisor closes admission
under the reservation lock, waits for prior enqueues and strictly confirms
the AUTO set is empty. If a late upload landed behind the cursor, admission
reopens before processing it. A continuous backlog may defer the retry;
the request stays queued until the exclusive reset succeeds. Retained
notifications are served normally after reset, so they cannot strand work.
Scan classification and non-rolling drains still freeze at entry.
The bounded priority recovery page still drains separately.
A failed page read re-arms
rescan and lets earlier publications finish before surfacing the error.
Stop new extractions and refills only at the queue limit (default 500, maximum 2,000);
resume on the first departure. Concurrent producers still await a bounded
put. Up to 24 merge workers can consume tickets in the same managed writer.
Changing these two scheduling limits does not invalidate extraction checkpoints.
Large documents have two soft slots. Rank by active collisions and recent
contention, then by slot class and age. Queued demand does not count as
active contention. Scheduling hints never grant permission to publish.

`extractions.sqlite3` is a checkpoint, never a second scheduler. Only the
normal doc-status admission (including manual retry for FAILED) can use it.
The signature binds revision, workspace, document generation and contents,
processing options, chunk settings, model and prompt profile. Bump its schema
version for incompatible extraction changes. The payload includes chunk
references, ordered raw extraction, tuple edge keys, governance inputs and
truncations. A matching `pre_graph` checkpoint with identical chunk IDs and no
purge journal can restore chunks directly. All other cases still run normal
resume cleanup, including anchor checks. Neither the payload nor the queue
asserts graph history. Failure leaves a retryable checkpoint; a crash after
PROCESSED can leave an inert row. Delete/clear remove checkpoints.

Each publication still resolves identity again and validates the whole
snapshot under writer locks. A snapshot overlaps four independent reads
(nodes, edges and the two tracking stores), draining siblings on failure.
An intervening writer epoch lets rolling plans check for snapshot drift
first. If locked repair fails, the planner may defer resolution until the
next attempt (`deferred_resolves`). This shortcut can only reject a plan.
After an identity mismatch, the new rows can seed a speculative plan
(`identity_replans`); discard the old snapshot and decisions.
A retry can reuse a reducer only when its
resolved input, graph and tracking rows (including endpoint effects from
earlier reducers in this plan) match. Replay includes vector tombstones,
tracking, graph deltas and truncations. Never replay a partially published
plan. A deferred resolution on attempt one retains the ticket and planning
slot for one retry (`retained_turns`). No writer locks survive. If a node
appeared or disappeared, resolve again and read a new snapshot outside
the locks before replay. After five seconds the ticket lends **all** keys,
retaining queue position only. Reclaim the full, possibly remapped set
before validation.

After two conflicts, take the document's publication turn before
preparation. Rolling retries with a previous mapping resolve after admission
(`turn_replans`). If the target set changes, atomically replace the request
in place, dropping the old grant before waiting. On attempts three and
four following snapshot drift with unchanged targets, keep
the full grant for five seconds from admission to let quick repairs finish.
Then retain only the endpoints whose graph or tracking inputs changed
on earlier attempts, including both endpoints of changed relations. Lend
stable keys until preparation ends. Replace this grant with the full publication
request in the same queue position, relinquishing the subset before waiting
so crossed requests cannot deadlock. Revalidate every row after the handoff.
After identity drift, an empty intersection, or four conflicts, take the
whole document's turn before preparation, never all planning slots.
Grant disjoint sets together;
a blocked ticket lends its free keys for up to eight overlapping grants.
Release on every exit, including cancellation. Turns precede identity
and graph locks and never replace them. `lent_names` counts endpoints
released during slow protected attempts.
Inspect `turn_wait`, `scoped_retries`,
`reused`, `reducers`, `identity_conflicts`, `snapshot_conflicts` and
`Merge dequeued` wait/depth alongside actual PROCESSED transitions.

Rolling planners reserve resolved names for one attempt, atomically joining
the tail for each name. Each ticket waits only on older tickets, never
under a real writer lock. Independent reducers proceed while shared names
wait up to one second per attempt before refreshing affected rows.
A timeout falls back to optimistic validation. The locked conflict snapshot
can seed the next speculative attempt but never replaces its final
validation. `vector_warm` overlaps
`reduction`; only `vector_tail` adds to elapsed preparation. The prefetch
uses the document's pinned cache and drains before the anchor barrier.

On retry, replay exact deltas before scheduling tasks (`unscheduled`).
An unresolved edge blocks early replay for both endpoints and their later
dependents. Only completed, non-truncated responses can be reused. The
prompt, extract callable, model identity and cache must match. Concurrent
requests on the same manager can await the originating document's call
(`summary_shared`). Cancelling a follower leaves the owner running.
Cancellation, failure or truncation by the owner wakes followers to make
a fresh request. The shared entry is removed when the call ends. Completed
results, truncation reporting and evidence writes remain document-local.
Locked repair only consults the document's completed results; it never
joins an in-flight call.

Saturated KEEP names skip the advisory wait. Even an append beyond the
visible cap invalidates the original snapshot. Rolling plans may rebuild
a fresh overlay from the locked snapshot in dependency order, recomputing
up to 32 changed reducers. A new model prompt, unwarmed vector text with
prefetch enabled, changed node membership or expanded identity domain
requires a new attempt outside the locks. Count successful rebuilds as
`snapshot_repairs` and retries as `snapshot_conflicts`; sum both to measure
raw snapshot drift. `changed_nodes`, `changed_edges`, `changed_entity_sources`
and `changed_relation_sources` count differing rows across all attempts.

The managed LLM cache imports flat JSON into `llm_response_cache.sqlite3`
once in a WAL transaction. Its schema version marks a successful import;
old JSON is not a live mirror. Pending writes remain behind the existing
text-chunk reference barrier. Back up both SQLite files with the SQLite
backup API (or after clean shutdown) with the canonical data. For rollback
to a JSON-only binary, export the current `cache` key/value rows while
stopped; never restore only the original JSON over later deletions.

Claim and issue workers lease jobs independently; one discovery worker
also runs backfill. `direct_governance_json` requires a compatible provider
for both extract and writing roles. Set `discovery_base` below
`discovery_workers` to let extra workers yield before taking another lease
when extraction is queued or at least 85% occupied. The base workers keep
running. The direct JSON option
affects structured governance calls
only. The draft retry reserves its larger budget in advance and runs once
on empty truncation. Invalid claims retain the same quote/value checks.

## Post-parse content deduplication

Post-parse duplicate marking takes the workspace `content_hash_dedup` keyed lock
for the content hash, then the existing source-candidate lock. Different source
names therefore cannot commit reciprocal duplicate pointers from stale reads.
The lookup is repeated under both locks. Among unprocessed twins the earliest
`(created_at, id)` remains primary; an already analyzing/processing/processed
holder is retained so existing graph attribution is never discarded.
Ordinary duplicates finish as `SKIPPED`, without graph contributions or automatic
retry. An unresolved filename conflict remains `FAILED` and requires repair.
Legacy duplicate rows are migrated only while the local service is stopped.
Cycles are repaired by restoring one source per group as `PENDING`, preserving
the other rows as skipped aliases. Status/full-doc snapshots are backed up first;
an interrupted recovery can be repeated before the service resumes.

`LIGHTRAG_RECOVERY_DOC_IDS` optionally selects up to 32 restored documents for
a bounded first batch. They are hydrated strictly by id, excluding journaled
and terminal rows. Returning `CURSOR_START` preserves the ordinary immutable
keyset sweep: after the recovery batch is terminal, the normal backlog resumes.
The local recovery tool stores this bounded list beside its backup report.

For the rest — write ordering of `full_docs` vs `doc_status`, the workspace-scoped `enqueue_serialize` lock around dedup-and-upsert, and the `from_scan=True` bypass — see the docstrings on `apipeline_enqueue_documents` and `apipeline_process_enqueue_documents` in `lightrag/pipeline.py`.
