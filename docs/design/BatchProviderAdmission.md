# Shared provider admission

Managed RAG workers and managed distillation children share one provider ledger
at `runtime_root/batch-control/provider-quota.sqlite3`. A pool is identified by
the canonical OpenAI-compatible base endpoint and actual authentication value.
Different roles, model names, batches and workflow processes using that same
endpoint/key share concurrency, request-rate and token admission. Credentials,
prompts and response text are never stored in this ledger.

## Configuration and ownership

The manager deployment YAML owns `provider_limits`, separately from the
workflow recipe. `defaults` supplies `max_concurrent` (32), optional
`requests_per_minute` and `tokens_per_minute`, `default_output_tokens` (8192),
and `queue_timeout_seconds` (900). Endpoint overrides inherit omitted default
fields. Null request/token limits mean no rate cap. Endpoint policies contain
no credential values; different actual keys get separate accounting pools.
Aliases of the same canonical base URL share a policy. Different base URLs are
separate pools even when operated by one company.

`provider_limits.embedding_resources` assigns a physical embedding service a
name, a list of base URLs or embedding routes, and a shared `max_concurrent`
limit. Put aliases that reach the same device in the same list. Both
`/embedding` and `/embeddings` requests reserve only input tokens. A single
ledger grant checks the device capacity and the credential's existing limits.
Each waiting batch takes one turn at a time and its own requests stay in FIFO
order. A batch whose credential is rate-limited yields to another eligible batch.
Different declared devices can serve requests concurrently.

The supplied 9621 deployment limits the FP8 embedding service to one in-flight
request across ordinary workspace requests, managed workers and model-enabled
workflow children using the deployment registry. Restart the manager and
workers on the updated checkout so each process enforces the shared policy.
Existing granted requests and recent token charges survive the registry upgrade.

Configuration validates before startup. The manager applies its declared
policies on startup without deleting counters or interrupting active requests.
Workers read the shared authority on admission; lowering a limit blocks new
grants until capacity is available. A first standalone runtime initializes the
same authority under a configuration lock. Missing/corrupt admission storage
fails closed; worker readiness requires the actual installed HTTP adapter.

## Independent Bailian governance for a managed RAG worker

The 9621 deployment caps DashScope at 200 concurrent calls, 4,000,000
tokens per minute and 400,000 tokens per rolling six seconds per credential.
`tokens_per_6_seconds` counts grants in the last six seconds, substituting
reported usage when available. The minute window still retains live calls
and charges for 60 seconds after completion. Both limits apply to every
attempt, including retries. The HTTPX adapter requests uncompressed responses
for short-window routes so the raw stream can account for usage.

Opt in by setting `bailian_governance` to `true` in the private, batch- and
revision-pinned `embedding-cache.json` and placing the raw API key in a sibling
`bailian.key` file (mode 0600). Only the selected RAG child receives the
credential. Restart the manager to load the policy, then the selected worker.
Removing the flag and restarting that worker restores the deployment defaults.

Standalone claim extraction, discovery, related-source selection, writing
and requested debates share one Qwen3.8-Max pool. Ingestion, query roles,
joint evidence reuse and automatic-debate policy are unchanged. Discovery
workers no longer yield to the unrelated extraction queue. The local cap
starts at 64 and grows by eight per successful window up to 200. A transient
429 halves the cap and pauses new attempts with exponential backoff. The
number of leased jobs is independent of the provider ceiling.

## Two embedding servers for one managed RAG worker

Add these fields to the batch/revision-pinned `embedding-cache.json` described
in [EntityNameMergeContract.md](EntityNameMergeContract.md). Leave `url` empty
to keep the existing single-server behavior.

```json
{
  "embedding_max_async": 8,
  "embedding_replica": {
    "url": "",
    "model": "qwen3-vl-embedding-8b-fp8",
    "max_async": 8,
    "truncate_prompt_tokens": 1024
  }
}
```

Use the full `/embedding` or `/embeddings` URL of a second deployment of the
same model and preprocessing policy. It must accept float output and the
server-side truncation option without the primary's credential or `dimensions`.
The manager compiles the route into provider admission. Load the updated manager
and restart the target worker when enabling or disabling the route. Startup
compares uncached document and query probes (cosine at least 0.999 per row)
before allowing writes. A failed comparison prevents readiness.

For a mixed FP8 / llama.cpp Q4_K_M deployment only, opt in with
`embedding_replica.model` set to `qwen3-vl-embedding-8b` and
`embedding_replica.qwen_gguf_tokenizer` set to the absolute path of the
Qwen3-VL-Embedding-8B `tokenizer.json`. This route applies the Qwen input
template locally, caps the token array at 1024 including the final pooling
token, and requires cosine at least 0.97 on each probe, including short names
and truncated input. The two precisions are approximate, not identical:
similarity rankings and threshold decisions can change. This mode isolates
its shared cache from single-precision entries. Disabling it stops new mixed
writes but does not convert already stored vectors.

The existing priority queue dispatches each unique batch once, across all
embedding uses. With the example limits and 16 texts per request, up to 8
requests per server can run simultaneously, subject to provider admission.
The least occupied server takes the next batch; ties alternate. A transient
connection, timeout or server error that escapes the provider marks that server
unavailable and permits one attempt on the other verified server. After 30
seconds the worker sends uncached document and query probes, even if ingestion
is idle. Only passing both comparisons against the verified replica baseline
restores dispatch. Failed probes wait another 30 seconds. Probe calls go
through provider admission but do not populate caches or count as work. Invalid
responses and quota refusals propagate. `/health` exposes per-server counts
under `embedding_pool` and the combined queue under `embedding_queue_status`.

For startup during a primary outage, an operator may provision a private
`embedding-reference.json` beside `embedding-cache.json`. It must match the
approved `batch`, `revision`, `space` and `embedding_replica` exactly. Its
`vectors` contain the uncached replica probe matrices keyed by `document` and
`query`, captured after independent verification against the existing index.
Workers never create or refresh this trust anchor. Both fresh replica probes
must match it at cosine >= 0.999 per row, including in mixed mode. Only a
transient primary failure permits replica-only startup. Without the reference
the two live routes are required. Remove the reference before changing routes.

## Post-import TokenHub handoff

`post_import_tokenhub` is a private worker activation flag, not a timer. Only
set it after the operator has confirmed that the batch is fully ingested,
no input or checkpoint remains, and the writer is stopped under the batch and
workspace locks. Keep it absent during ingestion. Disable the local and Bailian
routes and their pause flags at handoff. Set `topic_workers` to the existing
TokenHub concurrent request limit, not a new quota. The managed worker verifies
the admitted route and matching extraction model. Claims, discovery and drafts
then share that limit through the governance client and provider admission.
No global profile or other batch changes. Before another import, restore the
previous private settings while stopped.

## Requests, streams and unknown outcomes

Each HTTP attempt gets a durable FIFO request identity. Waiting/cancelled calls
do not count as provider attempts. A grant atomically reserves a concurrent slot
and checks the rolling request and token windows. Request-rate charges start at
grant and last 60 seconds. Token reservations remain charged throughout a live
call and for 60 seconds after it finishes. Usage returned by the provider
reconciles the reservation, including an actual value larger than the estimate.
An absent, invalid or oversized usage response retains the reservation.

The conservative input estimate uses JSON UTF-8 bytes plus framing allowance,
and an explicit output-token limit. When a token-rate cap is configured and a
generation request omits its output limit, the adapter sends the configured
`default_output_tokens` cap. Existing explicit limits are retained. Multimodal
payload estimates include their serialized content and may be substantially
larger than the provider's reported input usage. This is admission accounting,
not a promise to reproduce a provider's private tokenizer or billing window.

Async streaming calls own their slot until their response is closed. The
adapter reads bounded JSON/SSE usage without changing response content. Stream
close joins transport cleanup through cancellation before releasing admission.
The official workflow Serving is synchronous/non-streaming; each original
attempt is admitted before its existing Session executes. Redirects are
accounted as separate attempts without holding the first slot while waiting for
the next one. The existing SDK/Serving owns upstream retry policy. Local
admission rejection never starts an upstream request or adds a paid retry loop.

Elapsed time never proves that an active process/request stopped. Recovery
checks machine/boot identity, PID namespace and Linux process start ticks.
Mounted procfs must also represent the observer's PID namespace. A foreign
procfs refuses a new request owner; unreadable or foreign procfs cannot release
an existing provider slot.
Confirmed owner exit releases local HTTP concurrency; it retains token debt for
the unknown upstream result and never replays the request. A hidden process in
another namespace retains its reservation. A crash after grant but before send
can conservatively charge a call that never reached the provider. That accepted
residue expires through the normal accounting window after confirmed exit.

Queue deadlines reject waiting calls. Cancelling an async wait removes it before
send; terminating an owned workflow child is reconciled from process identity.
Owner checks are deduplicated and throttled per pool, and queue/rate lookups use
indexed records rather than repeatedly checking every historical process.

## Reclamation and retention

The manager runs one bounded reclamation pass at startup and repeats it on a
fixed interval. A lease row elects a single coordinator across processes, and
each category is limited to a page of rows; a durable cursor plus a frozen
sequence upper bound stops continuous arrivals from hiding a previously live
owner. Reclamation never selects `queued`/`granted` rows for deletion, so
elapsed time alone cannot free an active slot or replay a request.

A queued request past its pool's `queue_timeout_seconds` is rejected without
being sent. A confirmed-dead owner is released exactly as described above. Only
terminal detail (`finished`, `cancelled`, `rejected`, `orphaned`) older than the
history retention is compressed into `provider_history` (per pool, endpoint,
batch, task and state, with request and token totals) and then deleted in small
batches. A historical `rejected` row that never received a `finished` stamp is
reclaimed from `created`. Retention is floored at the 60-second rolling window,
and deletion additionally requires the grant to be outside that window, so
request-rate and token charges stay intact while detail is removed.

A stream tracks transport cleanup and the ledger post separately. A confirmed
transport close is never repeated on retry; a failed ledger post never reports
the stream closed and is repaired with backoff. Batch deletion removes only
terminal requests outside the rolling window and keeps active calls, preserving
requests that may still be billed until they settle and reclamation archives
them.

## Integration and progress

The RAG worker installs the adapter before constructing its application, covering
the SDK's actual HTTP attempts. Its health proof includes the installed registry,
batch identity and route set; the supervisor rejects a missing/mismatched proof.
Task context follows async ingestion/retrieval work and workflow subprocesses.

LightRAG's portable launcher installs the synchronous HTTP adapter and invokes
the selected `data_studio` module with the original arguments, selected checkout,
credential env-file and terminal receipt protocol. It imports only its own
portable standard-library admission core plus the selected environment's HTTP
library. No data-work-flow source, operators, configuration schema, batch
composition or retry loop is modified. Workflows without models use the original
launcher directly.

Authenticated `GET /data-batches/{batch}/provider-admission` returns the batch's
pool counts and policies. Optional `task_id` is checked against that same batch.
Task list/status responses attach queued/active model counts to running tasks.
The independent progress module displays shared-capacity waiting separately from
active HTTP requests, and clears the displayed counts on a batch switch.

Local validation uses real independent processes, the actual OpenAI SDK,
streaming test transports and the selected workflow's actual Serving class.
No external model is called by these tests. Real provider/database/browser and
deployment acceptance remain separate gates in `BatchCompletionPlan.md`.
