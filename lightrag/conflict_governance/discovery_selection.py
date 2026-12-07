"""Select source-grounded comparisons for the issue discovery prompt."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, zip_longest

from .detection import match_key
from .issue_index import issue_terms, valid_cosine

_REFERENCE = re.compile(
    r"(?<![a-z0-9])[a-z]{1,12}[-/]\d[\da-z-]*(?![a-z0-9])|"
    r"(?:议案|决议|提案|动议|motion|resolution)\s*"
    r"(?:编号|第|号|no\.?|[:#-])?\s*([a-z]*-?\d+(?:[-/]\d+)*)",
    re.IGNORECASE,
)
_GENERIC_WORDS = """会议 工作 部门 公司 讨论 进行 需要 提议 意见 观点 主张 事项 方案 决定 建议
    认为 计划 安排 内容 情况 问题 相关 是否 目前 关于 表示 原因 理由 认为 对于 本次
    可能 一个 其中 比较 要求 会议纪要 当前 工作安排 下一步
    会上 提出 确认 准备 必须 同意 介绍 讲话 概述 阐述 进一步 负责 可否 能否 作为 成为 之一
    the of to and a an is are was on in by for as it meeting discussion
    department company opinion proposal status plan suggested"""
_GENERIC = frozenset(_GENERIC_WORDS.split())
_BOILERPLATE = re.compile(
    "|".join(
        sorted(
            (word for word in _GENERIC if not word.isascii()),
            key=lambda word: (-len(word), word),
        )
    )
)
_ORGANIZATION = re.compile(
    r"(?:公司|部门?|中心|团队|委员会|集团|办公室|department|company|committee|team)$"
)
_POLARITY = re.compile(
    r"不批准|不通过|否决|不予|撤回|不能|反对|禁止|\breject\w*\b|\bnot\b", re.IGNORECASE
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_DECISION_STATE = re.compile(
    r"获批|批准|核准|否决|撤回|取消|暂缓|暂停|不予通过|表决通过|恢复执行|"
    r"\b(?:approved|rejected|deferred|suspended|cancelled|withdrawn)\b",
    re.IGNORECASE,
)
_BARE_VOTE = re.compile(
    r"(?:经(?:过)?表决[，,]?|表决[，,]?)?(?:全票|一致)通过|unanimously approved",
    re.IGNORECASE,
)
_RESPONSE_TO_PROPOSAL = re.compile(
    r"不改|保留原|维持原|保持原|沿用|上述(?:提案|方案|议案|建议)|前述(?:提案|方案|议案|建议)|"
    r"改词|改名|改称|替代|取代|撤回提案|\b(?:retain|unchanged|previous proposal|original wording)\b",
    re.IGNORECASE,
)


def _terms(text):
    # A character n-gram spanning two boilerplate words looks distinctive
    # unless the words are separated before n-gram generation.
    text = _BOILERPLATE.sub(" ", text or "")
    return {
        term
        for term in issue_terms(text, limit=256)
        if term not in _GENERIC and not term.isdecimal()
    }


@dataclass
class _Evidence:
    subject: str
    predicate: str
    subject_terms: set
    predicate_terms: set
    quoted_field_terms: set
    scope: str
    scope_terms: set
    text_terms: set
    body_terms: set
    refs: set
    quote: str
    value: str

    @classmethod
    def read(cls, row):
        subject, predicate = match_key(row).split("::", 1)
        original_subject = subject
        if row.get("_canonical_subject"):
            subject = row["_canonical_subject"].casefold()
        quote = row.get("quote", "")
        scope = row.get("scope", "")
        text = unicodedata.normalize(
            "NFKC", f"{subject} {predicate} {quote}"
        ).casefold()
        refs = {m.group(1) or m.group() for m in _REFERENCE.finditer(text)}
        field_terms = _terms(predicate)
        quote_terms = _terms(quote)
        return cls(
            subject,
            predicate,
            _terms(subject),
            field_terms,
            field_terms & quote_terms,
            scope,
            _terms(scope),
            field_terms | quote_terms,
            field_terms
            | _terms(
                quote.casefold().replace(original_subject, " ")
                if original_subject
                else quote
            ),
            refs,
            quote,
            row.get("value", ""),
        )


def _pair_priority(new, old, weights, signal, *, route=None, question_cosine=None):
    """Rank agreement and disagreement alike; a different value is useful evidence."""
    shared_subject = new.subject_terms & old.subject_terms
    # A department or person can appear throughout two unrelated descriptions.
    # Require support for the actual matter beyond the shared name.
    context_terms = shared_subject | (new.scope_terms & old.scope_terms)
    same_subject = bool(
        new.subject == old.subject
        and (
            shared_subject
            or (
                new.subject.isalnum()
                and len(new.subject) <= 2
                and new.subject not in _GENERIC
            )
        )
    )
    left = (new.body_terms if same_subject else new.text_terms) - context_terms
    right = (old.body_terms if same_subject else old.text_terms) - context_terms
    shared = left & right
    field = (new.predicate_terms & old.predicate_terms) - shared_subject
    same_field = bool(field and new.predicate == old.predicate)
    lexical = sum(weights[t] for t in sorted(shared))
    normalization = math.sqrt(max(1, len(left) * len(right)))
    similarity = lexical / normalization
    graph = bool(signal.get("graph"))
    cosine = valid_cosine(signal.get("cosine"))
    corroborated = graph or (cosine is not None and cosine >= 0.65)
    if route and new.refs and old.refs and new.refs.isdisjoint(old.refs):
        return ()
    if new.refs & old.refs:
        tier = 5
    elif (
        (route == "field" and new.predicate and new.predicate not in _GENERIC)
        or (same_subject and same_field)
        or (new.quote == old.quote and len(shared) >= 2)
    ):
        tier = 4
    elif (
        (question_cosine is not None and question_cosine >= 0.8)
        or (same_subject and field)
        or len(field) >= 3
        or (same_field and (shared_subject or len(shared) >= 3))
    ):
        tier = 3
    elif (
        same_subject
        and not _ORGANIZATION.search(new.subject)
        and _DECISION_STATE.search(new.quote)
        and _DECISION_STATE.search(old.quote)
    ) or (len(shared) >= 4 and (similarity >= 0.16 or (field and same_subject))):
        tier = 2
    elif (
        shared
        and (field or same_subject or corroborated)
        and ((len(shared) >= 2 and similarity >= 0.12) or (corroborated and field))
    ):
        tier = 1
    else:
        return ()
    return (
        tier,
        route == "edge",
        question_cosine if question_cosine is not None else -2.0,
        same_subject,
        bool(field & new.quoted_field_terms & old.quoted_field_terms),
        len(field) / max(1, min(len(new.predicate_terms), len(old.predicate_terms))),
        similarity,
        bool(new.scope and new.scope == old.scope),
        bool(new.value and old.value and new.value != old.value),
        graph,
        cosine if cosine is not None else -2.0,
    )


def _prefer_alternative(example, first):
    return (
        bool(_POLARITY.search(example["quote"]))
        != bool(_POLARITY.search(first["quote"])),
        _NUMBER.findall(str(example.get("value") or ""))
        != _NUMBER.findall(str(first.get("value") or "")),
        example.get("file") != first.get("file"),
    )


def scoped_decision_windows(rows, windows, *, unresolved):
    """Attach adjacent decisions to the statements that identify their motion."""
    if not windows:
        return [(rows, [])]
    evidence = {row["id"]: _Evidence.read(row) for row in rows}
    only_matter = (
        not unresolved
        and len({(e.subject, e.predicate) for e in evidence.values()}) == 1
    )
    aliases = defaultdict(set)
    for row in rows:
        aliases[row["_canonical_subject"]].update(
            n.casefold()
            for n in (
                row["subject"],
                row["_canonical_subject"],
                *row.get("_scope_aliases", ()),
            )
            if n
        )
    window_terms = []
    for window in windows:
        text = unicodedata.normalize("NFKC", window["text"]).casefold()
        refs = {m.group(1) or m.group() for m in _REFERENCE.finditer(text)}
        terms = _terms(text)
        bare_vote = bool(_BARE_VOTE.fullmatch(text.strip(" \t\r\n。.!！")))
        objects = {
            entity
            for entity, names in aliases.items()
            if any(name in text for name in names)
        }
        window_terms.append((refs, terms, bare_vote, objects))
    boilerplate = _terms("通过 表决 一致 同意 反对 否决 批准 会议决定")
    groups = defaultdict(list)
    for row in rows:
        fact = evidence[row["id"]]
        names = _terms(
            " ".join([row["subject"], fact.subject, *row.get("_scope_aliases", ())])
        )
        field = fact.predicate_terms - names
        body = fact.body_terms - names - boilerplate
        matched = []
        for i, (refs, terms, bare_vote, objects) in enumerate(window_terms):
            if refs and fact.refs:
                relevant = not refs.isdisjoint(fact.refs)
            elif objects and row["_canonical_subject"] not in objects:
                relevant = False
            else:
                relevant = bool(
                    field & terms
                    or len(body & terms) >= 2
                    or (bare_vote and only_matter)
                )
            if relevant:
                matched.append(i)
        groups[tuple(matched)].append(row)
    return [(group, [windows[i] for i in indices]) for indices, group in groups.items()]


def local_discussion_peers(rows, roles):
    """Direct, source-supported links between a proposal, its objection or decision."""
    peers = {row["id"]: [] for row in rows}
    canonical = {row["id"]: row.get("_canonical_subject") for row in rows}
    discussion = {
        row["id"]: _Evidence.read(dict(row))
        for row in rows
        if canonical[row["id"]]
        or roles.get(row["id"])
        in {"proposal", "objection", "decision", "approval", "withdrawal"}
    }
    weights = dict.fromkeys(
        (
            term
            for evidence in discussion.values()
            for term in evidence.text_terms | evidence.body_terms
        ),
        1,
    )
    for (a, left), (b, right) in combinations(discussion.items(), 2):
        if canonical[a] and canonical[b] and canonical[a] != canonical[b]:
            continue
        scoped = bool(canonical[a] and canonical[a] == canonical[b])
        pair = {roles.get(a), roles.get(b)}
        if not scoped and (
            len(pair) < 2 or not pair.intersection({"proposal", "objection"})
        ):
            continue
        if left.refs and right.refs and left.refs.isdisjoint(right.refs):
            continue
        score = _pair_priority(left, right, weights, {})
        shared = (
            (left.body_terms & right.body_terms)
            - left.subject_terms
            - right.subject_terms
        )
        # A response can address the proposed change using entirely different
        # predicates. Require a concrete common subject and language from both
        # passages beyond that subject before transferring its candidate IDs.
        response = (
            left.subject
            and left.subject == right.subject
            and not _ORGANIZATION.search(left.subject)
            and shared
            and (
                _RESPONSE_TO_PROPOSAL.search(left.quote)
                or _RESPONSE_TO_PROPOSAL.search(right.quote)
            )
        )
        if (
            score and (score[0] >= 3 or (score[0] == 2 and len(shared) >= 4))
        ) or response:
            peers[a].append(b)
            peers[b].append(a)
    return peers


def select_discovery_candidates(rows, candidates, signals, *, limit=4, required_ids=()):
    """Return the capped issue summaries and supported issue IDs per new claim.

    Distinct claims compete on their best match before receiving a second slot.
    A protected candidate may be included by the caller for an original local pair.
    Sources are always passed as their original quotes, including opposing accounts.
    """
    rows = [dict(row) for row in rows]
    by_claim = {row["id"]: [] for row in rows}
    if not rows or not candidates or (limit is not None and limit <= 0):
        return [], by_claim
    required = set(required_ids)
    issues = {}
    evidence = {}
    frequencies = Counter()
    for candidate in candidates:
        if not candidate or candidate["id"] in issues:
            continue
        issue = candidate["id"]
        issues[issue] = candidate
        examples = [
            (ex, _Evidence.read(ex))
            for ex in candidate.get("examples", ())
            if ex.get("quote")
            and (ex.get("claim_id") not in by_claim or issue in required)
        ]
        evidence[issue] = examples
        frequencies.update(
            set().union(*(e.text_terms | e.body_terms for _, e in examples))
        )
    weights = {
        term: 1 + math.log((1 + len(issues)) / (1 + count))
        for term, count in frequencies.items()
    }
    preferences = defaultdict(list)
    example_ranks = defaultdict(dict)
    strongest_examples = defaultdict(list)
    scoped_examples = defaultdict(dict)
    for row in rows:
        claim = row["id"]
        new = _Evidence.read(row)
        for issue, examples in evidence.items():
            issue_scores = {}
            signal = signals.get(issue, {})
            routes = signal.get("scoped_pairs", {}).get(claim, {})
            cosines = signal.get("question_cosines", {}).get(claim, {})
            for idx, (source, old) in enumerate(examples):
                old_id = source.get("claim_id")
                route = routes.get(old_id)
                if row.get("_canonical_subject") and not route:
                    continue
                score = _pair_priority(
                    new,
                    old,
                    weights,
                    signal,
                    route=route,
                    question_cosine=cosines.get(old_id),
                )
                if score:
                    issue_scores[idx] = score
                    ranks = example_ranks[issue]
                    ranks[idx] = max(ranks.get(idx, ()), score)
            if issue_scores:
                best = max(issue_scores.values())
                if routes:
                    priority = sorted(issue_scores, key=issue_scores.get, reverse=True)
                    first = examples[priority[0]][0]
                    alternatives = [
                        i
                        for i in priority[1:]
                        if examples[i][0]["quote"] != first["quote"]
                    ]
                    selected = [first["claim_id"]]
                    if alternatives:
                        second = max(
                            alternatives,
                            key=lambda i, ref=first: (
                                issue_scores[i][0],
                                _prefer_alternative(examples[i][0], ref),
                                issue_scores[i],
                            ),
                        )
                        selected.append(examples[second][0]["claim_id"])
                    scoped_examples[issue][claim] = selected
                strongest_examples[issue].append(
                    {i for i, s in issue_scores.items() if s == best}
                )
                preferences[claim].append((best, issue))
        preferences[claim].sort(key=lambda item: item[0], reverse=True)

    # Preserve retrieval order for a tied score and use original claim order
    # as a final tie breaker between equally strong independent comparisons.
    cap = len(issues) if limit is None else limit
    chosen = [issue for issue in issues if issue in required][:cap]
    for layer in zip_longest(*preferences.values()):
        ranked = sorted(
            (item for item in layer if item is not None),
            key=lambda item: item[0],
            reverse=True,
        )
        for _, issue in ranked:
            if issue not in chosen and len(chosen) < cap:
                chosen.append(issue)
        if len(chosen) >= cap:
            break

    result = []
    for issue in chosen:
        examples = evidence[issue]
        if issue in scoped_examples:
            per_claim = scoped_examples[issue]
            by_id = {ex["claim_id"]: ex for ex, _ in examples}
            ids = dict.fromkeys(i for matches in per_claim.values() for i in matches)
            result.append(
                {
                    **issues[issue],
                    "examples": [by_id[i] for i in ids],
                    "_examples_by_claim": per_claim,
                }
            )
            continue
        order = sorted(
            range(len(examples)),
            key=lambda i: example_ranks[issue].get(i, ()),
            reverse=True,
        )
        if issue not in required:
            order = [i for i in order if i in example_ranks[issue]]
        if not order:
            continue
        first_index, *rest = order
        first = examples[first_index][0]
        picked = [first]
        uncovered = Counter(
            i
            for group in strongest_examples[issue]
            if first_index not in group
            for i in group
        )
        alternatives = [
            (
                uncovered[i],
                example_ranks[issue].get(i, ())[:1],
                _prefer_alternative(examples[i][0], first),
                -n,
                i,
            )
            for n, i in enumerate(rest)
            if examples[i][0]["quote"] != first["quote"]
        ]
        if alternatives:
            picked.append(examples[max(alternatives)[-1]][0])
        result.append({**issues[issue], "examples": picked})
    included = {candidate["id"] for candidate in result}
    for claim, matches in preferences.items():
        by_claim[claim] = [issue for _, issue in matches if issue in included]
    return result, by_claim
