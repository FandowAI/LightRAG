# Local governance throughput

The local route is bound to `http://127.0.0.1:29733/v1` and the serving
alias `qwen38-flash-next-29733`, not the checkpoint directory. At startup
and on suspected loss of service, one consumer checks the alias and makes
a short non-thinking inference. A failed probe is retried after 300 seconds,
without consuming the job's retry budget. A read timeout with a healthy
`/health` endpoint, or a 429, uses bounded per-request backoff instead.
Other consumers wait during an outage before taking more
leases; in-flight background jobs continue renewing while waiting for
recovery. A late failure from a previous service epoch cannot close a
freshly verified route. No provider credentials or paid backup are used.
The explicit operator flag `local_paused` still disables the workers;
leave it false for automatic recovery.

Only `KNOWLEDGE_LOCAL_GOVERNANCE` enables the local scheduler and stage logs.
The PostgreSQL topic pipeline uses up to twice the configured `topic_workers`
(maximum 160 leases) to overlap retrieval and publication with generation.
For example, a setting of 80 allows 160 drafts. To return to 80 concurrent
drafts with this scheduler set `topic_workers` to 40 at the next managed start.

The HTTP pool starts at 96, adapts between 72 and 128, and never exceeds 96
direct or 64 thinking requests. The external provider quota remains the
cross-process limit. Under contention the next free slot goes to the eligible
lane with the lowest active count divided by its weight (claims 16, discovery
24, writing 88). Supplement and debate calls share the writing lane. Mode
utilization breaks ties, then arrival order. These are shares, not hard
reservations. Active requests run to completion. Retry sleeps hold no slots.

## Reading the measurements

```bash
python scripts/governance_perf.py /path/to/generation-N/worker.log --minutes 15
```

Use `--end UNIX_SECONDS` to compare fixed half-open windows. The timestamp is
the event's end. A stage that is still running will not yet have a duration.
No events in an old worker log means no measurements, not zero traffic.

* `stage_ms` is elapsed wall time, including nested work. `rewrite` includes
  retrieval, supplement and publish; do not add these times together.
  A rewrite can return after rescheduling. `publish` with `result=true`
  records an accepted write; use the publication ledger for actual throughput.
* `calls` counts HTTP attempts, `completions` logical calls including retries.
  `wait_ms` is local slot wait; `http_ms` includes `admission_ms` (shared
  quota) and transport. Unknown usage is not estimated. Tokens belong to
  the innermost stage, including responses rejected by output validation.
* `ledger_wait_ms` and `ledger_work_ms` are per-stage sums of executor queue
  and synchronous ledger time, respectively. They can overlap when tasks fan
  out. For database lock contention compare the `Governance PG` fence and
  work counters. Nested stages have independent ledger counters.
* `active` and `waiting` sample all lanes on admission, not time-weighted
  utilization. High local wait with a saturated pool indicates competition.
  High admission wait indicates a shared provider bottleneck. Low local
  wait with long ledger times argues against increasing HTTP capacity.
* HTTP failures, validation upgrades, failed stages and false results are
  distinct. The same error may propagate through multiple nested stages.
  Only exception class names and numeric status codes are recorded, never
  prompts, responses, reasoning or exception messages.
