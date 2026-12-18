"""Summarize local governance events in a worker log by completion time."""

import argparse
from collections import Counter, defaultdict
import json
import math
import time


def summarize(events):
    stages = defaultdict(list)
    for event in events:
        stages[event["stage"]].append(event)
    report = {}
    for stage, rows in stages.items():
        calls = [r for r in rows if r["kind"] == "call"]
        jobs = [r for r in rows if r["kind"] == "stage"]
        ledger_errors = Counter()
        for job in jobs:
            ledger_errors.update(job.get("ledger_errors", {}))
        summary = report[stage] = dict(
            stages=len(jobs),
            ledger_calls=sum(r.get("ledger_calls", 0) for r in jobs),
            ledger_errors=ledger_errors,
            stage_errors=Counter(r["error"] for r in jobs if r["error"]),
            false_results=sum(r.get("result") is False for r in jobs),
            completions=sum(r["kind"] == "completion" for r in rows),
            calls=len(calls),
            thinking=sum(bool(r.get("thinking")) for r in calls),
            upgrades=Counter(r["reason"] for r in rows if r["kind"] == "upgrade"),
            retries=sum(r["attempt"] > 1 for r in calls),
            call_errors=Counter(r["error"] for r in calls if r["error"]),
            http_errors=Counter(
                r["status"] for r in calls if r.get("status", 0) >= 400
            ),
            prompt_tokens=sum(r.get("prompt_tokens") or 0 for r in calls),
            completion_tokens=sum(r.get("completion_tokens") or 0 for r in calls),
            unknown_usage=sum(r.get("completion_tokens") is None for r in calls),
            saturated=sum(r.get("active", 0) >= r.get("limit", 128) for r in calls),
        )
        for label, source, key in [
            ("stage_ms", jobs, "elapsed_ms"),
            ("ledger_wait_ms", jobs, "ledger_wait_ms"),
            ("ledger_work_ms", jobs, "ledger_work_ms"),
            ("http_ms", calls, "elapsed_ms"),
            ("wait_ms", calls, "wait_ms"),
            ("admission_ms", calls, "admission_ms"),
            ("active", calls, "active"),
            ("waiting", calls, "waiting"),
        ]:
            values = sorted(r[key] for r in source if r.get(key) is not None)
            if values:
                summary[label + "_avg"] = round(sum(values) / len(values), 2)
                summary[label + "_p95"] = values[math.ceil(0.95 * len(values)) - 1]
    return report


def events(log, start, end):
    for line in log:
        _, marker, payload = line.partition("GovernancePerf {")
        if marker and line.endswith("\n"):
            event = json.loads("{" + payload)
            if start <= event["ts"] < end:
                yield event


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r", encoding="utf-8"))
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument(
        "--end", type=float, default=time.time(), help="Exclusive Unix timestamp"
    )
    args = parser.parse_args()
    start = args.end - args.minutes * 60
    print(
        json.dumps(
            dict(
                start=start,
                end=args.end,
                stages=summarize(events(args.log, start, args.end)),
            ),
            indent=2,
        )
    )
