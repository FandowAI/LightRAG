"""Additive history retrieval only for explicitly enabled structured data readers."""

import asyncio
import json
import os
from itertools import zip_longest
from time import perf_counter

from lightrag.utils import logger
from lightrag.query_timing import record


def native_binding(spec):
    startup = spec["startup"]
    env = startup["environment"]
    if startup.get("purpose") != "rag":
        return None
    model = env.get("EMBEDDING_MODEL")
    dim = env.get("EMBEDDING_DIM")
    host = env.get("EMBEDDING_BINDING_HOST")
    if (model, dim, host) in {
        ("qwen3-embedding-0.6b", "1024", "http://10.17.84.16:18081/v1/embedding"),
        ("qwen3-vl-embedding-8b-fp8", "4096", "http://10.17.84.16:18082/v1/embedding"),
    }:
        return spec["config_revision_id"], f"{model}-{dim}"
    if (
        model == "Qwen3-VL-Embedding-8B"
        and dim == "4096"
        and host == "http://127.0.0.1:9622/v1"
    ):
        return spec["config_revision_id"], "qwen3-vl-8b-local-4096"


async def local_bce(**kwargs):
    from lightrag.rerank import cohere_rerank

    async with asyncio.timeout(60):
        return await cohere_rerank(
            **kwargs,
            model="bce-reranker-base_v1",
            base_url="http://127.0.0.1:9623/rerank",
            enable_chunking=True,
            max_tokens_per_doc=192,
        )


def data_options(rag, param):
    store = getattr(rag, "_knowledge_rewrite_store", None)
    if not store or not getattr(store, "path", None):
        return {}
    path = store.path.with_suffix(".additive.json")
    if not path.exists():
        if not (
            param.include_original
            and param.include_rewritten
            and param.enable_evidence_expansion
            and param.rewrite_top_k == 20
        ):
            raise ValueError("Additive retrieval is not enabled")
        return {}
    pin = json.loads(path.read_text())
    schema = store.postgres.schema if store.postgres else "sqlite_" + store.path.stem
    if (
        path.is_symlink()
        or path.stat().st_mode & 0o077
        or (pin["revision"], pin["space"]) != getattr(rag, "_publication_binding", None)
        or pin["schema"] != schema
        or pin["batch"] != os.environ.get("LIGHTRAG_MANAGED_BATCH_ID")
        or pin["chunks"] != rag.chunks_vdb.final_namespace
        or pin["collection"] != f"rewritten_chunks_v1_{schema}_{pin['chunk_id']}"
    ):
        raise ValueError("Invalid publication vector binding")
    options = dict(
        publication_store=store,
        publication_index=PublicationIndex(rag.chunks_vdb, pin),
        publication_text=rag.text_chunks,
    )
    if pin.get("local_bce") is True:
        options["rerank_model_func"] = local_bce
    return options


class PublicationIndex:
    def __init__(self, chunks, pin):
        self.chunks = chunks
        self.pin = pin

    def _search(self, vector, limit):
        client = self.chunks._client
        for name, key in (("chunks", "chunk_id"), ("collection", "collection_id")):
            if (
                client.describe_collection(self.pin[name], timeout=10)["collection_id"]
                != self.pin[key]
            ):
                raise ValueError("Publication collection changed")
        rows = client.search(
            collection_name=self.pin["collection"],
            data=[list(vector)],
            limit=limit * 2,
            output_fields=["start", "end"],
            search_params={"metric_type": "COSINE"},
            timeout=20,
        )[0]
        result = []
        for row in rows:
            if row["distance"] < self.chunks.cosine_better_than_threshold:
                continue
            tid, rev, i, total = map(int, row["id"].split(":"))
            if not 0 <= i < total:
                raise ValueError("Invalid publication part")
            result.append(((tid, rev), row["entity"]["start"], row["entity"]["end"], i))
        return result

    async def search(self, vector, limit):
        return await self.chunks._run_gated(self._search, vector, limit)


def _history(hit, start=0, end=None, part=0):
    body = hit["content"]
    if end is None:
        end = len(body)
    if not 0 <= start < end <= len(body):
        raise ValueError("Publication span no longer matches its revision")
    return dict(
        chunk_id=hit["id"] + (f":{part}" if part else ""),
        publication_id=hit["id"],
        chunk_type="rewritten",
        content=body[start:end],
        span=[start, end],
        file_path=hit["file_path"],
        topic_id=hit["topic_id"],
        revision=hit["revision"],
        source_chunk_ids=hit["source_chunk_ids"],
    )


def _combine_source(row, keys, hits):
    """Keep the raw text intact and append each authorized revision once."""
    paragraphs = [row["content"]]
    for key in keys:
        hit = hits.get(key)
        if not hit or not hit["content"]:
            raise RuntimeError("Incomplete linked publication text")
        paragraphs.append(f"【关联改写 · {hit['id']}】\n{hit['content']}")
    return dict(row, content="\n\n".join(paragraphs))


async def retrieve(config, query, vector, param, chunks, candidates):
    start = perf_counter()
    direct = []
    text = config["publication_text"]
    if param.include_rewritten:
        if vector is None:
            vector = (await text.embedding_func([query], context="query"))[0]
        direct = await config["publication_index"].search(vector, param.rewrite_top_k)
    searched = perf_counter()
    links, hits, blocked = await asyncio.to_thread(
        config["publication_store"].vector_evidence,
        candidates,
        [row[0] for row in direct],
    )
    resolved = perf_counter()
    histories = {}
    found = set()
    reverse = {}
    for key, left, right, part in direct:
        if key not in hits:
            continue
        hit = hits[key]
        item = _history(hit, left, right, part)
        histories[item["chunk_id"]] = item
        found.add(key)
        if param.enable_evidence_expansion and param.include_original:
            for sid in hit["source_chunk_ids"][:3]:
                if sid not in blocked:
                    reverse[sid] = None
        if len(histories) >= param.rewrite_top_k:
            break
    originals = {}
    combine = (
        param.include_original
        and param.include_rewritten
        and param.enable_evidence_expansion
    )
    seeds = candidates[:100]
    if combine:
        for sid in seeds:
            if sid in blocked:
                for key in links.get(sid, ())[:3]:
                    if key in hits:
                        for sibling in hits[key]["source_chunk_ids"][:3]:
                            if sibling not in blocked:
                                reverse[sibling] = None
    if param.include_original:
        originals = {
            c["chunk_id"]: c
            for c in chunks
            if c.get("chunk_id") in seeds and c["chunk_id"] not in blocked
        }
        # A graph-only publication also needs its original before ranking.
        graph = [
            sid for sid in seeds if combine and sid in links and sid not in blocked
        ]
        extra = [
            sid for sid in dict.fromkeys([*reverse, *graph]) if sid not in originals
        ][:100]
        if extra:
            for sid, row in zip(extra, await text.get_by_ids(extra), strict=True):
                if row and row.get("content"):
                    originals[sid] = dict(
                        chunk_id=sid,
                        content=row["content"],
                        file_path=row.get("file_path", "unknown_source"),
                    )
    attached = set()
    for sid, row in originals.items():
        keys = list(dict.fromkeys(links.get(sid, ())))
        related = [f"topic-{t}-v{r}" for t, r in keys]
        if combine and keys:
            row = _combine_source(row, keys, hits)
            attached.update(keys)
        originals[sid] = dict(
            row,
            chunk_type="original",
            has_conflict=bool(related),
            related_rewrites=related,
        )

    expanded = {}
    if param.enable_evidence_expansion and param.include_rewritten:
        for sid in seeds:
            for key in links.get(sid, ())[:3]:
                if key not in attached and key not in found and key in hits:
                    hit = hits[key]
                    expanded[hit["id"]] = _history(hit)
            if len(expanded) >= 100:
                break
    # A direct hit promotes its source, but never competes with that same
    # source as a second document. Keep standalone hits without a usable source.
    promoted = {sid: originals.pop(sid) for sid in reverse if sid in originals}
    standalone = [
        item
        for item in histories.values()
        if (item["topic_id"], item["revision"]) not in attached
    ]
    merged = [
        c
        for group in zip_longest(
            originals.values(), promoted.values(), standalone, expanded.values()
        )
        for c in group
        if c
    ][:100]
    record("rewrite_vector", searched - start)
    record("evidence_links", resolved - searched)
    record("expansion", perf_counter() - resolved)
    logger.info(
        "Publication retrieval vector_ms=%.1f ledger_ms=%.1f expansion_ms=%.1f direct=%d linked=%d originals=%d blocked=%d",
        (searched - start) * 1000,
        (resolved - searched) * 1000,
        (perf_counter() - resolved) * 1000,
        len(histories),
        len(expanded),
        len(originals) + len(promoted),
        len(blocked),
    )
    return merged, set(links) | blocked
