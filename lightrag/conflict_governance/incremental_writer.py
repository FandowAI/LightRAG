"""Edit a published topic from bounded pages of new, original evidence."""

# Invalid wire data is reported uniformly as ValueError by the governance queue.
# ruff: noqa: TRY004
import heapq
import re

from . import topic_writer as writer
from .issue_index import issue_terms


class PromptBudgetExceeded(ValueError):
    """Raised before sending a request that exceeds the available input tokens."""


def budgeted_complete(complete, *, tokenizer, input_tokens):
    if input_tokens < 1:
        raise PromptBudgetExceeded("No input budget remains after the output reserve")

    if (
        getattr(complete, "topic_tokenizer", None) is tokenizer
        and getattr(complete, "topic_input_tokens", None) == input_tokens
    ):
        return complete

    async def checked(prompt):
        count = len(tokenizer.encode(prompt))
        if count > input_tokens:
            raise PromptBudgetExceeded(
                f"Topic prompt needs {count} input tokens, budget is {input_tokens}"
            )
        return await complete(prompt)

    checked.repair_incomplete = True
    checked.topic_tokenizer = tokenizer
    checked.topic_input_tokens = input_tokens
    return checked


def fits_topic_report(title, members, *, tokenizer, input_tokens, search=None):
    """Preflight the first request. Later reviews and repairs use the same guard."""
    if not members:
        return False
    packet = {"topic": title.strip(), "members": writer._sources(members)}
    instruction = (
        writer._DRAFT
        if writer.get_env_value("KNOWLEDGE_REWRITE_REVIEW", False, bool)
        else writer._DIRECT
    )
    return len(tokenizer.encode(writer._prompt(instruction, packet))) <= input_tokens


_ALIGN = (
    "你是增量编辑。old_lines 是已发布或已核对稿的局部句子，handle 仅定位句子，"
    "source_ids 仅列这次取到原文的编号。new_lines 是对本次原文的已核对整理。逐条判断放在哪里。"
    "已有句与新句主张、会议归属、范围和条件均相同且无新增事实才用 same。"
    "有新增细节或时间变化用 related，当事方观点不同用 different。"
    "仅同次会议同项议案的决定记载直接抵触才用 disputed。其他用 independent。"
    "除 independent 外必须给出 old、new 两侧原文各自的 id 和逐字引句。"
    "如果摘要措辞不同就核对原句，不足以关联时选 independent。"
    "只输出 links 数组，每个 new_line 只出现一次，序号从 0 开始。"
    "有关联时在 wording 写一条自然连贯的新句。保留两边的会议来源、日期、条件和主张的具体用词。"
    "可将两个来源相同的主张只写一次，如‘甲会和乙会均建议先试行’；"
    "主张变化时，将两边完整的短句按已有原文支持的时间，用中文逗号或分号衔接。"
    '格式 {"links":[{"new_line":0,"kind":"independent"},'
    '{"new_line":1,"kind":"related","handle":0,"old":{"id":1,"quote":"旧原句"},'
    '"new":{"id":2,"quote":"新原句"},"wording":"整合后的完整新句"}]}。不要裁定有效政策。'
)
_KINDS = {"same", "related", "different", "disputed"}


def _block(member):
    return (
        (member.get("doc_id"), member["chunk_id"])
        if member.get("chunk_id")
        else member["id"]
    )


def _anchors(lines, members, limit):
    query = {
        term
        for m in members
        for term in issue_terms(m["quote"], m.get("subject"), m.get("predicate"))
    }

    # In case of no vocabulary overlap, a recent baseline sentence still gives
    # the editor a small, original-backed chance to recognise a paraphrase.
    def relevance(pair):
        index, line = pair
        terms = set(issue_terms(line["text"]))
        return (len(terms & query) / max(1, len(terms)) ** 0.5, index)

    return heapq.nlargest(limit, enumerate(lines), key=relevance)


async def _read_anchors(base, members, limit, read_old):
    anchors = _anchors(base["sentences"], members, max(1, limit))
    selected = [row["evidence_ids"][0] for _, row in anchors]
    if limit >= 2 and any(_AUTHORITY.search(row["quote"]) for row in members):
        selected_set = set(selected)
        for pair in base.get("unverified_pairs", []):
            if selected_set.intersection(pair):
                selected = list(pair) + selected
                break
    ids = list(dict.fromkeys(selected))[:limit]
    if not ids:
        return anchors, []
    found = await read_old(ids)
    found = found.values() if isinstance(found, dict) else found
    sources = writer._sources(
        [
            {
                **row,
                "source_context": row.get("source_context") or row.get("context", ""),
            }
            for row in found
        ]
    )
    if writer._member_ids(sources) != set(ids):
        raise ValueError("Missing or unexpected original evidence for the latest draft")
    return anchors, sources


def _reference(entry, allowed, sources):
    if not isinstance(entry, dict):
        raise ValueError("An alignment needs original evidence on both sides")
    key, quote = entry.get("id"), entry.get("quote")
    if type(key) is not int or key not in allowed or key not in sources:
        raise ValueError("Alignment refers to an unavailable original evidence ID")
    if (
        not isinstance(quote, str)
        or not quote.strip()
        or quote not in sources[key]["quote"]
    ):
        raise ValueError("Alignment quote must be copied from its original evidence")
    return key


def _links(response, old_lines, new_lines, sources):
    rows = response.get("links")
    if (
        set(response) != {"links"}
        or not isinstance(rows, list)
        or len(rows) != len(new_lines)
    ):
        raise ValueError("Expected exactly one alignment for each new sentence")
    aligned = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a sentence alignment")
        index = row.get("new_line")
        if (
            type(index) is not int
            or not 0 <= index < len(new_lines)
            or index in aligned
        ):
            raise ValueError("Unknown or duplicate new sentence")
        kind = row.get("kind")
        if kind == "independent":
            aligned[index] = (kind, None, None, None, None)
            continue
        handle = row.get("handle")
        if (
            not isinstance(kind, str)
            or kind not in _KINDS
            or type(handle) is not int
            or handle not in old_lines
        ):
            raise ValueError("Unknown baseline handle or relationship")
        old = _reference(row.get("old"), old_lines[handle]["source_ids"], sources)
        new = _reference(row.get("new"), new_lines[index]["evidence_ids"], sources)
        wording = row.get("wording")
        if wording is not None and (
            not isinstance(wording, str) or len(wording) > 4096
        ):
            raise ValueError("Invalid proposed editorial wording")
        aligned[index] = kind, handle, old, new, wording
    return aligned


def _same_statement(previous, line, left, right):
    def normal(text):
        return re.sub(r"\s+", "", text).rstrip("。.")

    # A paraphrase may omit an exception or even a negation. When we cannot
    # establish equal meaning conservatively, keep both attributed sentences.
    if any(
        left.get(key, "") != right.get(key, "")
        for key in (
            "scope",
            "subject",
            "source_document_context",
        )
    ):
        return False
    if normal(left["quote"]) != normal(right["quote"]):
        return False
    return normal(previous["text"]) == normal(line["text"])


def _event_precedes(line, previous, new_source, old_source):
    def dates(row, source):
        text = row["text"]
        original = source["quote"] + "\n" + source.get("source_document_context", "")
        if "会" not in text or re.search(r"生效|截止|截至|适用期", text):
            return set()
        return set(writer._DATE.findall(text)) & set(writer._DATE.findall(original))

    left, right = dates(line, new_source), dates(previous, old_source)
    if len(left) == len(right) == 1:
        for a, b in zip(left.pop(), right.pop(), strict=True):
            if not a or not b:
                break
            if int(a) != int(b):
                return int(a) < int(b)

    def meetings(row, source):
        return writer._meeting_ids(row["text"]) & writer._meeting_ids(
            source["quote"] + "\n" + source.get("source_document_context", "")
        )

    left, right = meetings(line, new_source), meetings(previous, old_source)
    if len(left) == len(right) == 1:
        a, b = left.pop(), right.pop()
        return a[:2] == b[:2] and a[2] < b[2]
    return False


def _adopt_wording(wording, first, second, kind):
    """Accept only language that demonstrably preserves both attributed clauses."""
    if not wording:
        return False
    left, right = (s.strip().rstrip("。.!！") for s in (first, second))
    candidate = wording.strip().rstrip("。.!！")
    if not left or not right or not candidate:
        return False
    if any(
        candidate == left + separator + bridge + right
        for separator in ("，", "；", "。", "，而", "；而")
        for bridge in ("", "另外，")
    ):
        return True
    if kind != "same":
        return False
    # Factor out a shared proposition only at an attribution boundary. The
    # source names/meeting dates and the whole predicate survive verbatim.
    for marker in re.finditer(
        r"建议|主张|认为|提出|要求|赞成|反对|决定|记载|支持|指出", left
    ):
        suffix = left[marker.start() :]
        if not right.endswith(suffix):
            continue
        a, b = left[: marker.start()], right[: -len(suffix)]
        if (
            a
            and b
            and any(
                candidate == a + joiner + b + adverb + suffix
                for joiner in ("和", "与", "、")
                for adverb in ("均", "都", "均曾", "")
            )
        ):
            return True
    return False


def _merge(base, fresh, anchors, links, sources):
    old = base["sentences"].copy()
    preceding = {}
    following = {}
    independent = []
    disputes = []
    differing = []
    superseded = set()
    protected = {finding["conclusion"] for finding in base.get("operator_findings", [])}
    pending_ids = {key for pair in base.get("unverified_pairs", []) for key in pair}
    for i, line in enumerate(fresh["sentences"]):
        kind, handle, old_id, new_id, wording = links[i]
        if handle is None:
            independent.append(line)
            continue
        target = anchors[handle][0]
        previous = old[target]
        earlier = _event_precedes(line, previous, sources[new_id], sources[old_id])
        ordered = (line, previous) if earlier else (previous, line)
        adopt = (
            kind != "disputed"
            and previous["text"] not in protected
            and pending_ids.isdisjoint(previous["evidence_ids"])
            and _adopt_wording(wording, ordered[0]["text"], ordered[1]["text"], kind)
        )
        if kind in ("different", "disputed"):
            differing.append((previous, line, old_id, new_id))
        if kind in ("different", "disputed") or re.search(
            r"撤销|废止|取代|停止执行|不再适用|取消原", sources[new_id]["quote"]
        ):
            superseded.update(previous["evidence_ids"])
        if adopt or (
            kind == "same"
            and _same_statement(previous, line, sources[old_id], sources[new_id])
        ):
            old[target] = {
                "text": wording.strip() if adopt else previous["text"],
                "evidence_ids": list(
                    dict.fromkeys([*previous["evidence_ids"], *line["evidence_ids"]])
                ),
            }
            continue
        side = preceding if earlier else following
        side.setdefault(target, []).append(line)
        if kind == "disputed":
            disputes.append(sorted((old_id, new_id)))

    result = dict(base)
    result["sentences"] = [
        row
        for index, line in enumerate(old)
        for row in (*preceding.get(index, ()), line, *following.get(index, ()))
    ] + independent
    # Carry checked facts and historical authorities by reference, never
    # allowing an editor to change an unseen sentence or its citations.
    result["verifications"] = writer._distinct_rows(
        [*base.get("verifications", []), *fresh.get("verifications", [])]
    )
    disputed_new = {new_id for _, _, _, new_id in differing}
    result["current"] = writer._distinct_rows(
        [
            *(
                line
                for line in base.get("current", [])
                if superseded.isdisjoint(line["evidence_ids"])
            ),
            *(
                line
                for line in fresh.get("current", [])
                if disputed_new.isdisjoint(line["evidence_ids"])
            ),
        ]
    )
    for key in ("gaps", "critique"):
        result[key] = list(dict.fromkeys([*base.get(key, []), *fresh.get(key, [])]))
    settled = {
        tuple(sorted(a["id"] for a in v["accounts"])) for v in result["verifications"]
    } | {tuple(sorted((f["lhs"], f["rhs"]))) for f in base.get("operator_findings", [])}
    result["unverified_pairs"] = [
        list(p)
        for p in sorted(
            {
                tuple(sorted(p))
                for p in [
                    *base.get("unverified_pairs", []),
                    *fresh.get("unverified_pairs", []),
                    *disputes,
                ]
            }
            - settled
        )
    ]
    focus = base.get("focus") or fresh["focus"]
    if focus["kind"] not in writer._FOCUS_KINDS[:2]:
        if fresh["focus"]["kind"] in writer._FOCUS_KINDS[:2]:
            focus = fresh["focus"]
        elif differing:
            left, right = differing[0][:2]
            # Never clip a qualification to fit the short focus field.
            if max(len(left["text"]), len(right["text"])) <= 110:
                focus = {
                    "kind": "观点分歧",
                    "question": focus["question"],
                    "positions": [
                        {
                            "label": "一份记录",
                            "text": left["text"],
                            "evidence_ids": left["evidence_ids"],
                        },
                        {
                            "label": "另一份记录",
                            "text": right["text"],
                            "evidence_ids": right["evidence_ids"],
                        },
                    ],
                }
    result["focus"] = focus
    return result


_AUTHORITY = re.compile(
    r"表决|投票|正式签发|正式决议|\b(?:ballot|signed resolution)\b", re.IGNORECASE
)


async def _check_new_authority(title, report, sources, members, complete):
    """Resolve an already known contradiction only against three actual originals."""
    new_ids = {m["id"] for m in members}
    authorities = {
        key for key, row in sources.items() if _AUTHORITY.search(row["quote"])
    }
    pairs = {
        tuple(pair)
        for pair in report["unverified_pairs"]
        if set(pair).issubset(sources)
        and any(
            key not in pair and (key in new_ids or new_ids.intersection(pair))
            for key in authorities
        )
    }
    if not pairs:
        return
    required = authorities | {key for pair in pairs for key in pair}
    originals = [sources[key] for key in sorted(required)]
    packet = {"topic": title, "members": originals, "disputed_accounts": sorted(pairs)}
    instruction = writer._CRITIC
    for attempt in range(2):
        answer = await writer._ask(complete, instruction, packet)
        try:
            checked = writer._verified_accounts(
                answer.get("verifications"), originals, insufficient=[]
            )
            verified_pairs = {
                tuple(sorted(a["id"] for a in v["accounts"])) for v in checked
            }
            if not verified_pairs.issubset(pairs):
                raise ValueError(
                    "Reviewer adjudicated a pair outside this evidence check"
                )
            break
        except ValueError as exc:
            if attempt:
                raise
            instruction = writer._CRITIC + "\n返修要求：" + str(exc)
    report["verifications"] = writer._distinct_rows(report["verifications"] + checked)
    report["unverified_pairs"] = [
        p for p in report["unverified_pairs"] if tuple(p) not in verified_pairs
    ]


async def _align_page(title, base, fresh, members, complete, read_old, limit):
    anchors, old_sources = await _read_anchors(base, members, limit, read_old)
    if not anchors:
        raise ValueError("The latest topic draft has no cited sentences")
    sources = {m["id"]: m for m in [*old_sources, *members]}
    if len(sources) != len(old_sources) + len(members):
        raise ValueError("New topic evidence repeats an original from the baseline")
    # Only the locally checked original IDs leave the process. A single
    # baseline sentence can itself cite ten thousand documents.
    seen = {row["id"] for row in old_sources}
    old_lines = {
        i: {
            "handle": i,
            "text": row["text"],
            "source_ids": [key for key in seen if key in row["evidence_ids"]],
        }
        for i, (_, row) in enumerate(anchors)
    }
    packet = {"topic": title, "new_lines": fresh["sentences"]}
    while True:
        visible = {key for line in old_lines.values() for key in line["source_ids"]}
        visible.update(row["id"] for row in members)
        packet["old_lines"] = list(old_lines.values())
        packet["members"] = [
            {k: row[k] for k in ("id", "quote", "source_document_context") if k in row}
            for row in sources.values()
            if row["id"] in visible
        ]
        if (
            len(complete.topic_tokenizer.encode(writer._prompt(_ALIGN, packet)))
            <= complete.topic_input_tokens
        ):
            break
        if len(old_lines) == 1:
            break  # guard reports the required tokens if this page is indivisible
        old_lines.popitem()
    instruction = _ALIGN
    for attempt in range(2):
        raw = await writer._ask(complete, instruction, packet)
        try:
            links = _links(raw, old_lines, fresh["sentences"], sources)
            break
        except ValueError as exc:
            if attempt:
                raise
            instruction = _ALIGN + "\n返修要求：" + str(exc)
    report = _merge(base, fresh, anchors, links, sources)
    await _check_new_authority(title, report, sources, members, complete)
    return report


async def update_topic_report(
    title,
    base_report,
    members,
    complete,
    *,
    tokenizer,
    input_tokens,
    read_old,
    search=None,
    max_blocks=24,
    max_old=4,
):
    """Consume a page from a fixed snapshot. The caller owns its private checkpoint."""
    if not isinstance(title, str) or not title.strip() or len(title) > 512:
        raise ValueError("Invalid topic title")
    if max_blocks < 1 or max_old < 0:
        raise ValueError("Invalid topic evidence limits")
    writer._member_ids(members)
    if not members:
        if not base_report:
            raise ValueError("No original evidence for topic")
        return base_report
    guarded = budgeted_complete(
        complete, tokenizer=tokenizer, input_tokens=input_tokens
    )
    # A private intermediate result can serve as a baseline in the same page
    # when the actual review or repair prompt grows past its first estimate.
    local = {m["id"]: m for m in members}

    async def originals(ids):
        missing = [key for key in ids if key not in local]
        fetched = await read_old(missing) if missing else []
        fetched = list(fetched.values()) if isinstance(fetched, dict) else list(fetched)
        return [local[key] for key in ids if key in local] + fetched

    async def consume(base, page):
        blocks = len({_block(m) for m in page})
        old_limit = min(max_old, max_blocks - blocks)
        if blocks <= max_blocks and (
            not base or old_limit > 0 or max_blocks == 1 or max_old == 0
        ):
            sources = writer._sources(page)
            try:
                fresh = await writer._write_packet(
                    title,
                    sources,
                    guarded,
                    search,
                    always_review=writer.get_env_value(
                        "KNOWLEDGE_REWRITE_REVIEW", False, bool
                    ),
                )
                if base is None:
                    return fresh
                return await _align_page(
                    title, base, fresh, sources, guarded, originals, old_limit
                )
            except PromptBudgetExceeded:
                if len(page) == 1:
                    raise
        middle = len(page) // 2
        left = await consume(base, page[:middle])
        return await consume(left, page[middle:])

    return await consume(base_report, members)
