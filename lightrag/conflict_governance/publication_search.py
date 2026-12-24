"""Lexical search of active topic histories inside the caller's ledger snapshot."""

import asyncio
import heapq
import json
import re
import unicodedata
from collections import defaultdict


async def write_vectors(client, collection, parts, embed, dimension=4096):
    import numpy as np

    vectors = np.asarray(
        await embed([p["text"] for p in parts], context="document"), dtype=np.float32
    )
    if (
        vectors.shape != (len(parts), dimension)
        or not np.isfinite(vectors).all()
        or (np.linalg.norm(vectors, axis=1) < 1e-8).any()
    ):
        raise ValueError("Invalid publication embedding batch")
    data = [
        dict(id=p["id"], start=p["start"], end=p["end"], vector=v.tolist())
        for p, v in zip(parts, vectors)
    ]
    result = await asyncio.to_thread(
        client.upsert, collection_name=collection, data=data, timeout=60
    )
    if result["upsert_count"] != len(data):
        raise RuntimeError("Incomplete publication upsert")


def vector_delta(active, indexed):
    """An interrupted multipart upsert must replay the whole version."""
    seen = defaultdict(set)
    obsolete = []
    for key in indexed:
        topic, revision, part, total = map(int, key.split(":"))
        version = topic, revision
        if version not in active:
            obsolete.append(key)
        elif 0 <= part < total:
            seen[version, total].add(part)
    complete = {v for (v, total), parts in seen.items() if len(parts) == total}
    return active - complete, obsolete


def vector_parts(row, tokenizer):
    """Store character spans into the published history, never the current verdict."""
    body = published_paragraph(row)["content"]
    prefix = row["title"][:80] + "\n"

    def offsets(text):
        return tokenizer.encode(text, add_special_tokens=False).offsets

    spans = []
    tokens = offsets(body)
    width = min(800, 895 - len(offsets(prefix)))
    if width < 200 or not tokens:
        raise ValueError("Invalid publication or tokenizer")
    pos = 0
    while pos < len(tokens):
        stop = min(len(tokens), pos + width)
        if stop < len(tokens):
            for i in range(stop, pos + width * 2 // 3, -1):
                if body[tokens[i - 1][1] - 1] in "。！？\n；":
                    stop = i
                    break
        start = tokens[pos][0] if pos else 0
        end = tokens[stop - 1][1] if stop < len(tokens) else len(body)
        spans.append((start, end))
        if stop == len(tokens):
            break
        pos = stop - 80
    for i, (start, end) in enumerate(spans):
        yield dict(
            id=f"{row['topic_id']}:{row['revision']}:{i}:{len(spans)}",
            text=prefix + body[start:end],
            start=start,
            end=end,
        )


def published_paragraph(row):
    topic_id, revision = row["topic_id"], row["revision"]
    sentences = json.loads(row["report"])["sentences"]
    return {
        "id": f"topic-{topic_id}-v{revision}",
        "file_path": f"讨论整理/{row['title']}",
        "content": "".join(line["text"] for line in sentences),
        "topic_id": topic_id,
        "revision": revision,
    }


_CJK = re.compile(r"[\u3400-\u9fff]")
_WORDS = re.compile(r"[\u3400-\u9fff]+|[^\W_]+", re.UNICODE)
_QUESTION_WORDS = re.compile(
    r"请问|请查一下|请介绍一下|关于|提到的|是什么意思|是什么|什么是|什么叫|指什么|有哪些|有何|"
    r"如何理解|如何|怎么|怎样|是多少|多少|是否|能否|能不能|"
    r"规定的|定义的|解释一下|的含义|的意思"
)
_STOP = frozenset(
    "about after before describe does explain from history into please policy says "
    "should that their there these this what when where which with would".split()
)


def _normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _question_terms(question):
    # Keep content words intact: a shared two-character part of an unrelated
    # Chinese word should never inject an entire history into an answer.
    words = _WORDS.findall(_QUESTION_WORDS.sub(" ", question))
    return list(
        dict.fromkeys(
            word
            for word in words
            if len(word) >= (3 if _CJK.search(word) else 4) and word not in _STOP
        )
    )[:32]


def _contains(text, phrase):
    if _CJK.search(phrase):
        return phrase in text
    # Latin words must be whole words; “vesting” is unrelated to “harvesting”.
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text) is not None


def search_publications(db, question, limit):
    """Find exact words/phrases absent from the source index, ordered by relevance.

    Scan only the valid published histories, which are few relative to the
    source corpus. No FTS extension, background index or second read snapshot
    is required. Drafts, reviewer notes and unapproved current policy are not
    searchable.
    """
    if not question or limit <= 0:
        return []
    question = _normalize(question)
    if not question:
        return []
    terms = _question_terms(question)
    total = sum(map(len, terms))
    rows = db.execute(
        """SELECT p.topic_id,p.revision,p.report,t.title FROM history_publications p
        JOIN history_topics t ON t.id=p.topic_id WHERE p.valid=1"""
    )

    def matches():
        for row in rows:
            title = _normalize(row["title"])
            paragraph = published_paragraph(row)
            body = _normalize(paragraph["content"])
            # Exact title works for short names too. For a conversational
            # query only match a full title of at least three characters.
            if question == title:
                score = 4
            elif len(title) >= 3 and _contains(question, title):
                score = 3
            else:
                in_title = sum(len(word) for word in terms if _contains(title, word))
                hits = sum(
                    len(word)
                    for word in terms
                    if _contains(title, word) or _contains(body, word)
                )
                if not hits or hits * 2 < total:
                    continue
                score = (hits + in_title) / total
            yield -score, row["topic_id"], paragraph

    return [
        row[2] for row in heapq.nsmallest(limit, matches(), key=lambda row: row[:2])
    ]
