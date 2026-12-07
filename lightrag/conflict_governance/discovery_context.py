"""Bound discovery prompts while retaining identifiable, verbatim evidence."""

import json
import re

from .issue_neighbors import BALLOT_MARKER

MAX_PACKET_ISSUES = 12

_DECISION = re.compile(
    rf"(?:{BALLOT_MARKER.pattern})|撤回|废止|暂缓|撤销|批准|否决|签发|决议|"
    r"\b(?:approved|rescinded|deferred|withdrawn|revoked)\b",
    re.IGNORECASE,
)
_BOUNDARY = re.compile(r"[。！？!?\n]|\.(?=\s|$)")


def _identity_hint(row):
    name = row.get("_canonical_subject")
    return (
        {"canonical_subject": name[:120]} if name and name != row.get("subject") else {}
    )


def discovery_prompt(instruction, rows, candidates, adjacent):
    """Serialize the exact prompt used for both token accounting and completion."""
    included = {c["id"] for c in candidates}
    payload = {
        "new_claims": [
            {
                "id": row["id"],
                "subject": row.get("subject", "")[:80],
                **_identity_hint(row),
                "predicate": row.get("predicate", "")[:80],
                "scope": row.get("scope", "")[:140],
                "quote": row["quote"],
                "file": row.get("file_path", "")[:120],
                **(
                    {
                        "candidate_ids": [
                            i for i in row["candidate_ids"] if i in included
                        ]
                    }
                    if "candidate_ids" in row
                    else {}
                ),
            }
            for row in rows
        ],
        "candidates": [
            {
                **{
                    key: candidate[key]
                    for key in ("id", "title", "status", "members")
                    if key in candidate
                },
                "examples": [
                    {
                        **{
                            key: value
                            for key, value in example.items()
                            if not key.startswith("_")
                            and value not in ("", None)
                            and not (key == "value" and str(value) in example["quote"])
                        },
                        **_identity_hint(example),
                    }
                    for example in candidate["examples"]
                ],
            }
            for candidate in candidates
        ],
        "adjacent": adjacent,
    }
    return instruction + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def compact_adjacent(adjacent):
    """Keep contiguous decision passages, including decisions at a chunk's end."""
    windows = []
    seen = set()
    for window in adjacent:
        chunk = window["chunk_id"]
        text = window["text"]
        for match in _DECISION.finditer(text):
            # Prefer a complete statement, with nearby wording as a fallback for
            # meeting transcripts without punctuation. Skip unrelated introductions.
            left = max(0, match.start() - 120)
            for boundary in _BOUNDARY.finditer(text, left, match.start()):
                left = boundary.end()
            right = min(len(text), match.end() + 180)
            boundary = _BOUNDARY.search(text, match.end(), right)
            end = boundary.end() if boundary else right
            if left and end - left < 32 and match.start() - left < 8:
                # A separate "表决一致通过。" can refer to the motion in
                # the immediately preceding sentence.
                prior = max(0, left - 90)
                for separator in _BOUNDARY.finditer(text, prior, left - 1):
                    prior = separator.end()
                left = prior
            excerpt = text[left:end].strip()
            if excerpt and (chunk, excerpt) not in seen:
                windows.append({"chunk_id": chunk, "text": excerpt})
                seen.add((chunk, excerpt))
    return windows


def _excerpt(text, size, anchor=""):
    """Select a continuous slice containing the decision or stated value."""
    if len(text) <= size:
        return text
    marker = _DECISION.search(text)
    position = marker.start() if marker else text.find(anchor) if anchor else 0
    start = min(len(text) - size, max(0, position - size // 3))
    return text[start : start + size]


def _related(rows, candidates, by_claim):
    ids = {issue for row in rows for issue in by_claim.get(row["id"], ())}
    related = []
    for candidate in candidates:
        issue = candidate["id"]
        if issue not in ids:
            continue
        evidence = candidate.get("_examples_by_claim")
        if evidence:
            allowed = {
                cid
                for row in rows
                if issue in by_claim.get(row["id"], ())
                for cid in evidence.get(row["id"], ())
            }
            if allowed:
                candidate = {
                    **candidate,
                    "examples": [
                        ex for ex in candidate["examples"] if ex["claim_id"] in allowed
                    ],
                }
        related.append(candidate)
    return related


def discovery_packets(
    instruction, rows, candidates, adjacent, by_claim, tokenizer, budget
):
    """Yield comparisons under the input token budget, including all JSON overhead.

    The caller groups locally related claims and supplies supported issue IDs for
    each. Restrict the history to those IDs again after each split. A singleton
    still contains both sides of the comparison when its quotes need shortening.
    """
    if not rows:
        return

    def fits(group, history, windows):
        prompt = discovery_prompt(instruction, group, history, windows)
        encoded = tokenizer.encode(prompt) if tokenizer else prompt.encode("utf-8")
        return len(encoded) <= budget

    def pack(group, history, windows):
        if len(history) <= MAX_PACKET_ISSUES and fits(group, history, windows):
            yield group, history, windows
            return
        # Keep compatible new claims together when a set of adjacent decisions
        # is what made their packet overflow.
        if len(windows) > 1 and (len(group) == 1 or fits(group, history, windows[:1])):
            middle = (len(windows) + 1) // 2
            yield from pack(group, history, windows[:middle])
            yield from pack(group, history, windows[middle:])
            return
        if len(group) > 1:
            # Keep both sides of a within-chunk comparison together whenever
            # there is room. Fill the largest fitting prefix at that boundary.
            links = {
                (row["id"], example["claim_id"])
                for row in group
                for candidate in history
                if candidate["id"] in by_claim.get(row["id"], ())
                for example in candidate["examples"]
                if example.get("claim_id") is not None
            }
            group_ids = {row["id"] for row in group}
            best = None
            middle = 1
            for cut in range(len(group) - 1, 0, -1):
                part = group[:cut]
                items = _related(part, history, by_claim)
                if len(items) > MAX_PACKET_ISSUES or not fits(part, items, windows[:1]):
                    continue
                ids = {row["id"] for row in part}
                crossings = sum(
                    (a in ids) != (b in ids) for a, b in links if b in group_ids
                )
                if best is None or crossings < best:
                    best, middle = crossings, cut
                if not crossings:
                    break
            for part in (group[:middle], group[middle:]):
                yield from pack(part, _related(part, history, by_claim), windows)
            return
        if len(history) > 1:
            middle = (len(history) + 1) // 2
            yield from pack(group, history[:middle], windows)
            yield from pack(group, history[middle:], windows)
            return

        # This is an indivisible comparison. Keep evidence IDs and one original
        # substring on either side. Shrink the longest quote first.
        row = dict(group[0])
        group = [row]
        windows = [dict(window) for window in windows]
        history = [
            {**c, "examples": [dict(ex) for ex in c["examples"]]} for c in history
        ]
        evidence = [
            (row, "quote"),
            *((ex, "quote") for c in history for ex in c["examples"]),
            *((window, "text") for window in windows),
        ]
        while not fits(group, history, windows):
            record, field = max(evidence, key=lambda entry: len(entry[0][entry[1]]))
            length = len(record[field])
            if length <= 24:
                raise ValueError(
                    "Discovery input budget cannot fit an evidence comparison"
                )
            record[field] = _excerpt(
                record[field], max(24, length * 2 // 3), record.get("value", "")
            )
        yield group, history, windows

    rows = [{**row, "candidate_ids": by_claim.get(row["id"], ())} for row in rows]
    yield from pack(rows, _related(rows, candidates, by_claim), list(adjacent))
