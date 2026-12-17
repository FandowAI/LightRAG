"""Rerank a bounded set of questions already attached to the same business object."""

import hashlib
import json
import os
import time
from collections import defaultdict
from itertools import zip_longest

import numpy as np

from lightrag.utils import logger

from .detection import match_key
from .lifecycle import LedgerIO

_CACHE = """CREATE TABLE IF NOT EXISTS issue_question_vectors(
    space TEXT NOT NULL, question_hash TEXT NOT NULL, embedding BLOB NOT NULL,
    PRIMARY KEY(space,question_hash)
) WITHOUT ROWID"""
_GENERIC = {
    "主张",
    "事项",
    "内容",
    "意见",
    "提议",
    "方案",
    "理由",
    "观点",
    "看法",
    "是否",
    "能否",
    "关系",
    "讨论",
    "状态",
    "claim",
    "description",
    "opinion",
    "view",
}
_ORDER = {"edge": 0, "terms": 1, "object": 2}


def _question(row):
    question = match_key({"subject": "", "predicate": row["predicate"]}).removeprefix(
        "::"
    )
    # The lookup already fixed the object. Repeating it in both vectors can
    # swamp the distinction between two independent questions about that object.
    subject = row["subject"].strip().casefold()
    if subject and question.startswith(subject):
        question = question[len(subject) :].lstrip(" 的：:，,")
    return question if len(question) > 1 and question not in _GENERIC else ""


def _pairs(rows, recalled, text_budget):
    new_claims = {r["id"]: r for r in rows}
    choices = defaultdict(list)
    for issue in recalled["own"] + recalled["other"]:
        if not issue:
            continue
        issue_id = issue["id"]
        examples = {e["claim_id"]: e for e in issue["examples"]}
        scoped = recalled["signals"].get(issue_id, {}).get("scoped_pairs", {})
        for cid, matches in scoped.items():
            new = new_claims.get(cid)
            if not new or not new.get("_canonical_subject"):
                continue
            left = _question(new)
            if not left:
                continue
            for old_id, reason in matches.items():
                old = examples.get(old_id)
                if (
                    reason not in _ORDER
                    or not old
                    or old.get("_canonical_subject")
                    not in (None, new["_canonical_subject"])
                ):
                    continue
                right = _question(old)
                if right and right != left:
                    choices[cid].append(
                        (_ORDER[reason], issue_id, cid, old_id, left, right)
                    )

    # A dense issue in the first row must leave room for the other questions
    # in this job. Repeated question text costs one vector across all pairs.
    texts, pairs = set(), []
    queues = [sorted(group, key=lambda p: p[0])[:6] for group in choices.values()]
    for layer in zip_longest(*queues):
        for pair in layer:
            if pair is not None:
                needed = {pair[4], pair[5]}
                if len(texts | needed) <= text_budget:
                    texts.update(needed)
                    pairs.append(pair)
    return pairs


class ScopedQuestionSimilarity:
    """Only the post-commit issue worker calls this optional scoring step."""

    def __init__(self, rag, store):
        self.store = store
        self.io = LedgerIO(store)
        self.embed = getattr(rag, "embedding_func", None)
        if self.embed is None:
            self.embed = getattr(
                getattr(rag, "chunks_vdb", None), "embedding_func", None
            )
        self.dimension = getattr(self.embed, "embedding_dim", None)
        model = getattr(self.embed, "model_name", None)
        self.space = None
        asymmetric = getattr(self.embed, "supports_asymmetric", False)
        if isinstance(model, str) and model and isinstance(self.dimension, int):
            space_options = json.dumps(
                [
                    model,
                    self.dimension,
                    "document",
                    asymmetric,
                    os.getenv("EMBEDDING_BINDING"),
                    os.getenv("EMBEDDING_BINDING_HOST"),
                    os.getenv("EMBEDDING_DOCUMENT_PREFIX") if asymmetric else None,
                ],
                ensure_ascii=False,
            )
            self.space = hashlib.sha256(space_options.encode("utf-8")).hexdigest()
        self.batch_size = max(1, min(48, getattr(rag, "embedding_batch_num", 16)))
        self.retry_after = 0.0

    def _cached(self, keys):
        if self.space is None:
            return {}
        out = {}
        with self.store._db() as db:
            if not self.store.postgres:
                db.execute(_CACHE)
            for digest, blob in db.execute(
                """SELECT question_hash, embedding FROM issue_question_vectors WHERE space=?
                   AND question_hash IN (SELECT value FROM json_each(?))""",
                (self.space, json.dumps(list(keys))),
            ):
                if len(blob) == 4 * self.dimension:
                    v = np.frombuffer(blob, dtype="<f4")
                    if np.isfinite(v).all():
                        out[keys[digest]] = v
        return out

    def _save(self, vectors, keys):
        with self.store._db(write=True) as db:
            db.executemany(
                """INSERT OR REPLACE INTO issue_question_vectors
                   (space,question_hash,embedding) VALUES(?,?,?)""",
                (
                    (self.space, digest, vectors[text].tobytes())
                    for digest, text in keys.items()
                    if text in vectors
                ),
            )

    async def attach(self, rows, recalled):
        if not callable(self.embed) or time.monotonic() < self.retry_after:
            return
        pairs = _pairs(rows, recalled, min(48, 2 * self.batch_size))
        if not pairs:
            return
        texts = list(dict.fromkeys(q for pair in pairs for q in pair[4:]))
        keys = {hashlib.sha256(q.encode("utf-8")).hexdigest(): q for q in texts}
        try:
            vectors = await self.io.run(self._cached, keys)
            missing = [q for q in texts if q not in vectors]
            fresh = {}
            for offset in range(0, len(missing), self.batch_size):
                batch = missing[offset : offset + self.batch_size]
                kwargs = (
                    {"context": "document"}
                    if getattr(self.embed, "supports_asymmetric", False)
                    else {}
                )
                data = np.asarray(await self.embed(batch, **kwargs), dtype="<f4")
                if (
                    data.ndim != 2
                    or data.shape[0] != len(batch)
                    or data.shape[1] == 0
                    or (self.dimension is not None and data.shape[1] != self.dimension)
                ):
                    raise ValueError("Unexpected question embedding shape")
                norms = np.linalg.norm(data, axis=1)
                if not np.isfinite(norms).all() or np.any(norms == 0):
                    raise ValueError("Invalid question embedding norm")
                fresh.update(zip(batch, data / norms[:, None], strict=True))
            if fresh and self.space is not None:
                await self.io.write(self._save, fresh, keys)
            vectors.update(fresh)
            for _, issue, new, old, left, right in pairs:
                score = float(np.clip(np.dot(vectors[left], vectors[right]), -1, 1))
                scores = recalled["signals"][issue].setdefault("question_cosines", {})
                scores.setdefault(new, {})[old] = score
        except Exception as exc:  # noqa: BLE001 - the grounded local index remains available
            self.retry_after = time.monotonic() + 60
            logger.warning(
                "Local question embedding unavailable (%s)", type(exc).__name__
            )
