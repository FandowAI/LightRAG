import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from lightrag import operate
from lightrag.batch_control import runtime_worker
from lightrag.entity_merge import EntityMergeManager
from lightrag.utils import EmbeddingFunc

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


class MemoryRedis:
    def __init__(self):
        self.data = {}
        self.down = False

    async def mget(self, keys):
        if self.down:
            raise ConnectionError("offline")
        return [self.data.get(key) for key in keys]

    def pipeline(self, transaction):
        return self

    def set(self, key, value, *, ex):
        self.data[key] = value

    async def execute(self):
        if self.down:
            raise ConnectionError("offline")


def install(provider, store, *, symmetric=True, revision="v1"):
    from lightrag.batch_control.embedding_cache import EmbeddingCache

    embed = EmbeddingFunc(
        2, provider, model_name="model", supports_asymmetric=not symmetric
    )
    manager = EntityMergeManager.__new__(EntityMergeManager)
    rag = SimpleNamespace(
        embedding_func=embed,
        embedding_batch_num=2,
        workspace="one",
        entity_merge=manager,
        embedding_func_max_async=4,
    )
    manager.rag = rag
    for name in ("entities_vdb", "relationships_vdb", "chunks_vdb"):
        setattr(rag, name, SimpleNamespace(embedding_func=embed))
    EmbeddingCache(rag, store, revision).install()
    return manager


async def test_vector_writes_yield_to_queries_but_precede_semantic_chunking():
    priorities = []

    async def provider(texts, _priority=10):
        priorities.append(_priority)
        return np.array([[1, 2]])

    manager = install(provider, MemoryRedis())
    rag = manager.rag
    await rag.entities_vdb.embedding_func(["query"], _priority=5)
    with manager.vector_cache.pin():
        await rag.embedding_func(["canonical"])
    await rag.relationships_vdb.embedding_func(["write"])
    await rag.embedding_func(["chunk"])
    query, held, write, chunk = priorities
    assert query < held < write < chunk


async def test_pinned_batch_configuration_is_not_inherited_by_other_revisions(tmp_path):
    spec = dict(
        attempt_directory=str(tmp_path / "generation-8"),
        data_batch_id="one",
        config_revision_id="a",
        startup={"purpose": "rag"},
    )
    config = dict(
        batch="one",
        revision="a",
        space="fp8-v1",
        socket="/run/vector/redis.sock",
        timeout=120,
    )
    (tmp_path / "embedding-cache.json").write_text(json.dumps(config))
    assert runtime_worker.cache_settings(spec) == config
    assert runtime_worker.cache_settings(dict(spec, config_revision_id="b")) is None
    assert runtime_worker.cache_settings(dict(spec, data_batch_id="two")) is None


async def test_embedding_concurrency_only_changes_for_pinned_ingestion(
    tmp_path, monkeypatch
):
    import os

    spec = dict(
        attempt_directory=str(tmp_path / "generation-8"),
        data_batch_id="one",
        config_revision_id="a",
        startup={"purpose": "rag"},
    )
    monkeypatch.setenv("EMBEDDING_FUNC_MAX_ASYNC", "4")
    monkeypatch.setenv("EMBEDDING_BATCH_NUM", "16")
    path = tmp_path / "embedding-cache.json"
    settings = dict(batch="one", revision="a", embedding_max_async=8)
    path.write_text(json.dumps(settings))
    for other in (
        dict(spec, startup={"purpose": "index_build"}),
        dict(spec, data_batch_id="two"),
        dict(spec, config_revision_id="b"),
    ):
        runtime_worker.configure_embedding_runtime(other)
        assert os.environ["EMBEDDING_FUNC_MAX_ASYNC"] == "4"
    for invalid in (0, -1, True, 2.5):
        path.write_text(json.dumps(dict(settings, embedding_max_async=invalid)))
        with pytest.raises(ValueError):
            runtime_worker.configure_embedding_runtime(spec)
        assert os.environ["EMBEDDING_FUNC_MAX_ASYNC"] == "4"
    path.write_text(json.dumps(settings))
    runtime_worker.configure_embedding_runtime(spec)
    assert os.environ["EMBEDDING_FUNC_MAX_ASYNC"] == "8"
    assert os.environ["EMBEDDING_BATCH_NUM"] == "16"


async def test_partial_hits_order_context_and_revision_isolation():
    store = MemoryRedis()
    calls = []

    async def provider(texts, context):
        calls.append(texts)
        return np.array([[ord(t), int(context == "query")] for t in texts])

    embed = install(provider, store, symmetric=False).rag.embedding_func
    await embed(["A"], context="query")
    other = install(provider, store, symmetric=False).rag.embedding_func
    result = await other(["B", "A", "B"], context="query")
    assert result.tolist() == [[66, 1], [65, 1], [66, 1]]
    assert (await other(["A"], context="document")).tolist() == [[65, 0]]
    await install(provider, store, symmetric=False, revision="v2").rag.embedding_func(
        ["A"], context="query"
    )
    assert calls == [["A"], ["B"], ["A"], ["A"]]


async def test_shared_miss_survives_one_waiter_cancelling():
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def provider(texts):
        calls.append(texts)
        entered.set()
        await release.wait()
        return np.array([[1, 2]])

    embed = install(provider, MemoryRedis()).rag.embedding_func
    first = asyncio.create_task(embed(["A"]))
    await asyncio.wait_for(entered.wait(), 2)
    second = asyncio.create_task(embed(["A"]))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert (await second).tolist() == [[1, 2]]
    assert calls == [["A"]]


async def test_small_concurrent_misses_merge_only_with_matching_context():
    calls = []

    async def provider(texts, context):
        calls.append((context, tuple(texts)))
        return np.array([[ord(t), int(context == "query")] for t in texts])

    embed = install(provider, MemoryRedis(), symmetric=False).rag.embedding_func
    results = await asyncio.gather(
        embed(["A"], context="document"),
        embed(["B"], context="document"),
        embed(["C"], context="query"),
    )
    assert [a.tolist() for a in results] == [[[65, 0]], [[66, 0]], [[67, 1]]]
    assert sorted(calls) == [("document", ("A", "B")), ("query", ("C",))]


async def test_two_batches_run_together_and_fast_replica_takes_next_miss():
    from lightrag.batch_control.embedding_pool import EmbeddingPool
    from lightrag.utils import priority_limit_async_func_call

    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def primary(texts, context):
        calls.append(("A", texts, context))
        entered.set()
        await release.wait()
        return np.array([[ord(t), 1] for t in texts])

    async def replica(texts, context):
        calls.append(("B", texts, context))
        return np.array([[ord(t), 1] for t in texts])

    pool = EmbeddingPool(primary, replica, 1, 1, 2)
    queue = priority_limit_async_func_call(2)(pool.embed)
    rag = install(queue, MemoryRedis(), symmetric=False).rag
    first = asyncio.create_task(rag.embedding_func(["A", "B"], context="document"))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        result = await asyncio.wait_for(
            rag.chunks_vdb.embedding_func(["C", "D", "E", "C"], context="document"), 2
        )
        assert result.tolist() == [[67, 1], [68, 1], [69, 1], [67, 1]]
        assert not first.done()
        release.set()
        assert (await first).tolist() == [[65, 1], [66, 1]]
        await rag.entities_vdb.embedding_func(["A", "E"], context="document")
        assert calls == [
            ("A", ["A", "B"], "document"),
            ("B", ["C", "D"], "document"),
            ("B", ["E"], "document"),
        ]
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        await queue.shutdown()


async def test_replica_limit_and_slot_release_on_cancellation():
    from lightrag.batch_control.embedding_pool import EmbeddingPool

    busy = [0, 0]
    full, release = asyncio.Event(), asyncio.Event()

    def provider(index):
        async def embed(texts, **kwargs):
            busy[index] += 1
            try:
                if sum(busy) == 3:
                    full.set()
                await release.wait()
                return np.array([[1, 2]])
            finally:
                busy[index] -= 1

        return embed

    pool = EmbeddingPool(provider(0), provider(1), 2, 1, 2)
    tasks = [asyncio.create_task(pool.embed([str(i)])) for i in range(4)]
    try:
        await asyncio.wait_for(full.wait(), 2)
        assert busy == [2, 1]
        full.clear()
        tasks[0].cancel()
        await asyncio.wait_for(full.wait(), 2)
        assert busy == [2, 1]
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert busy == [0, 0]


async def test_transient_outage_retries_only_the_failed_batch_and_skips_unhealthy_route():
    from lightrag.batch_control.embedding_pool import EmbeddingPool

    calls = []

    async def primary(texts):
        calls.append(("A", texts))
        raise TimeoutError

    async def replica(texts):
        calls.append(("B", texts))
        return np.array([[1, 2]])

    pool = EmbeddingPool(primary, replica, 1, 1, 2)
    assert (await pool.embed(["a"])).tolist() == [[1, 2]]
    await pool.embed(["b"])
    assert calls == [("A", ["a"]), ("B", ["a"]), ("B", ["b"])]
    assert pool.stats()["primary"]["failures"] == 1
    assert pool.stats()["replica"]["completed"] == 2


async def test_exhausted_openai_502_replays_batch_on_replica_and_cools_primary(
    monkeypatch,
):
    import httpx
    from tenacity import wait_none

    from lightrag.batch_control.embedding_pool import EmbeddingPool
    from lightrag.llm.openai import openai_embed

    async def bad_gateway(client, request):
        return httpx.Response(502, request=request, text="<html>Bad Gateway</html>")

    monkeypatch.setattr(httpx.AsyncClient, "_send_single_request", bad_gateway)
    embed = openai_embed.func.retry_with(wait=wait_none())

    async def primary(texts, **kwargs):
        return await embed(
            texts, api_key="test", base_url="http://primary.test/v1", **kwargs
        )

    async def replica(texts, context):
        return [[ord(t), int(context == "query")] for t in texts]

    pool = EmbeddingPool(primary, replica, 1, 1, 2)
    result = await pool.embed(["B", "A"], context="query")
    assert result.tolist() == [[66, 1], [65, 1]]
    assert pool.stats()["primary"]["cooling_down"]
    await pool.embed(["C"], context="document")
    await pool.embed(["D"], context="document")
    assert pool.stats()["primary"]["failures"] == 1
    assert pool.stats()["replica"]["completed"] == 3


async def test_exhausted_quota_error_does_not_switch_embedding_routes():
    import httpx
    from openai import RateLimitError
    from tenacity import RetryError, retry, stop_after_attempt

    from lightrag.batch_control.embedding_pool import EmbeddingPool

    @retry(stop=stop_after_attempt(1))
    async def limited(texts):
        request = httpx.Request("POST", "http://primary.test/v1/embeddings")
        raise RateLimitError(
            "quota", response=httpx.Response(429, request=request), body=None
        )

    async def replica(texts):
        return [[1, 2]]

    pool = EmbeddingPool(limited, replica, 1, 1, 2)
    with pytest.raises(RetryError) as error:
        await pool.embed(["A"])
    assert isinstance(error.value.last_attempt.exception(), RateLimitError)
    assert not pool.stats()["primary"]["cooling_down"]
    assert pool.stats()["replica"]["completed"] == 0


async def test_both_embedding_routes_exhausted_propagates_second_error():
    from tenacity import RetryError, retry, stop_after_attempt

    from lightrag.batch_control.embedding_pool import EmbeddingPool

    @retry(stop=stop_after_attempt(1))
    async def timeout(texts):
        raise TimeoutError

    pool = EmbeddingPool(timeout, timeout, 1, 1, 2)
    with pytest.raises(RetryError):
        await asyncio.wait_for(pool.embed(["A"]), 2)
    for server in pool.stats().values():
        assert server["failures"] == 1
        assert server["cooling_down"]
        assert server["running"] == 0


async def test_embedding_reference_is_private_and_pinned_to_the_exact_route(tmp_path):
    from lightrag.batch_control.runtime_process import atomic_json
    from lightrag.batch_control.runtime_worker import embedding_reference

    cache = {
        "batch": "a",
        "revision": "r",
        "space": "s",
        "embedding_replica": {"url": "b"},
    }
    spec = {"attempt_directory": str(tmp_path / "generation-2")}
    assert embedding_reference(spec, cache) is None
    path = tmp_path / "embedding-reference.json"
    vectors = {"document": [[1, 2]], "query": [[2, 1]]}
    atomic_json(path, dict(cache, vectors=vectors))
    assert embedding_reference(spec, cache) == vectors
    for key in cache:
        with pytest.raises(ValueError):
            embedding_reference(spec, {**cache, key: "changed"})
    path.chmod(0o644)
    with pytest.raises(ValueError):
        embedding_reference(spec, cache)


async def test_pinned_replica_serves_until_primary_passes_both_live_probes(monkeypatch):
    from lightrag.batch_control import embedding_pool

    state = "down"
    probes = []

    async def primary(texts, context):
        if state == "down":
            raise TimeoutError
        if len(texts) == 1:
            return [[2, 0]]
        probes.append(context)
        if state == "wrong query" and context == "query":
            return [[0, 1]] * len(texts)
        return [[1, 0]] * len(texts)

    async def replica(texts, context):
        return [[1, 0]] * len(texts)

    pool = embedding_pool.EmbeddingPool(primary, replica, 1, 1, 2)
    with pytest.raises(TimeoutError):
        await pool.verify()
    pin = {key: [[1, 0], [1, 0]] for key in ("document", "query")}
    await pool.verify(replica_reference=pin)
    now = embedding_pool.monotonic()
    monkeypatch.setattr(embedding_pool, "monotonic", lambda: now)
    now += 31
    state = "wrong query"
    assert (await pool.embed(["a"], context="document")).tolist() == [[1, 0]]
    await asyncio.gather(pool.recover(), pool.recover())
    assert probes == ["document", "query"]
    assert pool.stats()["primary"]["cooling_down"]
    assert (await pool.embed(["b"], context="query")).tolist() == [[1, 0]]
    state = "healthy"
    now += 31
    await pool.recover()
    assert (await pool.embed(["c"], context="document")).tolist() == [[2, 0]]
    assert pool.stats()["primary"]["completed"] == 1
    assert pool.stats()["replica"]["completed"] == 2


async def test_pinned_replica_quarantines_mismatched_primary_at_boot():
    from lightrag.batch_control.embedding_pool import EmbeddingPool

    async def primary(texts, context):
        return [[0, 1]] * len(texts)

    async def replica(texts, context):
        return [[1, 0]] * len(texts)

    pool = EmbeddingPool(primary, replica, 1, 1, 2)
    with pytest.raises(ValueError, match="vector-space"):
        await pool.verify()
    pin = {key: [[1, 0]] * 2 for key in ("document", "query")}
    await pool.verify(replica_reference=pin)
    assert pool.stats()["primary"]["cooling_down"]
    assert (await pool.embed(["x"], context="query")).tolist() == [[1, 0]]


async def test_degraded_boot_refuses_changed_replica_or_non_transient_primary():
    from lightrag.batch_control.embedding_pool import EmbeddingPool

    async def primary(texts, context):
        raise error

    async def replica(texts, context):
        return [[1, 0]] * len(texts)

    pool = EmbeddingPool(primary, replica, 1, 1, 2, qwen_gguf=True)
    pin = {key: [[1, 0]] * 5 for key in ("document", "query")}
    error = ValueError("quota or bad input")
    with pytest.raises(ValueError, match="quota"):
        await pool.verify(replica_reference=pin)
    error = TimeoutError()
    pin["query"] = [[1, 0.2]] * 5
    with pytest.raises(ValueError, match="vector-space"):
        await pool.verify(replica_reference=pin)


async def test_runtime_outage_rechecks_space_before_rejoining(monkeypatch):
    from lightrag.batch_control import embedding_pool

    state = "healthy"

    async def primary(texts, **kwargs):
        if state == "down":
            raise TimeoutError
        return [[0, 1] if state == "wrong" else [2, 0]] * len(texts)

    async def replica(texts, **kwargs):
        return [[1, 0]] * len(texts)

    pool = embedding_pool.EmbeddingPool(primary, replica, 1, 1, 2)
    await pool.verify()
    state = "down"
    assert (await pool.embed(["a"])).tolist() == [[1, 0]]
    state = "wrong"
    now = embedding_pool.monotonic() + 31
    monkeypatch.setattr(embedding_pool, "monotonic", lambda: now)
    assert (await pool.embed(["b"])).tolist() == [[1, 0]]
    await pool.recover()
    assert (await pool.embed(["c"])).tolist() == [[1, 0]]
    state = "down"
    pool.servers[1].provider = primary
    with pytest.raises(TimeoutError):
        await pool.embed(["d"])
    assert pool.stats()["replica"]["failures"] == 1


@pytest.mark.parametrize("vectors", [[[1]], [[float("nan"), 1]], [[0, 1]]])
async def test_pool_refuses_incompatible_space_even_with_matching_dimensions(vectors):
    from lightrag.batch_control.embedding_pool import EmbeddingPool

    async def primary(texts, **kwargs):
        return np.array([[1, 0]] * len(texts))

    async def replica(texts, **kwargs):
        return np.array(vectors * len(texts))

    pool = EmbeddingPool(primary, replica, 1, 1, 2)
    with pytest.raises(ValueError):
        await pool.verify()


async def test_qwen_gguf_batches_keep_eos_and_only_relax_the_opted_in_probe(
    monkeypatch,
):
    import httpx
    from tokenizers import Tokenizer, models, pre_tokenizers
    from lightrag.batch_control.embedding_pool import create_embedding_pool

    tokenizer = Tokenizer(
        models.WordLevel({"?": 0, "<|endoftext|>": 151643}, unk_token="?")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    prompts = []

    class Encoder:
        def token_to_id(self, text):
            return tokenizer.token_to_id(text)

        def encode(self, text, add_special_tokens):
            prompts.append(text)
            return tokenizer.encode(text, add_special_tokens=add_special_tokens)

    monkeypatch.setattr(Tokenizer, "from_file", lambda path: Encoder())
    sent = []
    drift = 0.2

    async def send(client, request):
        body = json.loads(request.content)
        assert "dimensions" not in body
        sent.append(body["input"])
        return httpx.Response(
            200,
            request=request,
            json=dict(
                model=body["model"],
                data=[
                    dict(index=i, embedding=[1, drift] if i == 0 else [drift, 1])
                    for i in range(len(body["input"]))
                ],
            ),
        )

    async def primary(texts, **kwargs):
        return np.array([[1, 0]] + [[0, 1]] * (len(texts) - 1))

    monkeypatch.setattr(httpx.AsyncClient, "_send_single_request", send)
    args = SimpleNamespace(embedding_timeout=120, embedding_func_max_async=2)
    route = dict(
        url="http://gguf/v1/embeddings",
        model="qwen3-vl-embedding-8b",
        max_async=1,
        truncate_prompt_tokens=1024,
    )
    with pytest.raises(ValueError, match="vector-space"):
        await create_embedding_pool(EmbeddingFunc(2, primary), args, route).verify()
    route["qwen_gguf_tokenizer"] = "/models/tokenizer.json"
    pool = create_embedding_pool(EmbeddingFunc(2, primary), args, route)
    await pool.verify()
    original = ["short", "long " * 2000]
    await pool.embed(original)
    await pool.embed(original)
    assert (
        prompts[-2]
        == "<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\nshort<|im_end|>\n<|im_start|>assistant\n"
    )
    assert len(sent[-1][0]) < 1024 and len(sent[-1][1]) == 1024
    assert all(row[-1] == 151643 for row in sent[-1])
    assert original[1] == "long " * 2000
    drift = 0.5
    with pytest.raises(ValueError, match="vector-space"):
        await pool.verify()


async def test_replica_sends_fp8_contract_without_primary_credentials(monkeypatch):
    import httpx
    from lightrag.batch_control.embedding_pool import create_embedding_pool

    url = "http://replica:8080/v1/embedding"
    sent = []

    async def send(client, request):
        assert str(request.url) == url
        assert "primary-secret" not in str(request.headers.raw)
        body = json.loads(request.content)
        texts = body.pop("input")
        assert body == dict(
            model="model-fp8", encoding_format="float", truncate_prompt_tokens=1024
        )
        sent.append(texts)
        return httpx.Response(
            200,
            request=request,
            json=dict(
                model="model-fp8",
                data=[
                    dict(index=i, embedding=[len(t), 1])
                    for i, t in reversed(list(enumerate(texts)))
                ],
            ),
        )

    async def primary(texts, context="document", embedding_dim=None):
        prefix = "Q:" if context == "query" else "D:"
        return np.array([[len(prefix + t), 1] for t in texts])

    monkeypatch.setenv("EMBEDDING_OPENAI_ENDPOINT", "http://primary/v1/embedding")
    monkeypatch.setattr(httpx.AsyncClient, "_send_single_request", send)
    args = SimpleNamespace(
        embedding_timeout=120,
        embedding_func_max_async=2,
        embedding_document_prefix="D:",
        embedding_query_prefix="Q:",
        embedding_binding_api_key="primary-secret",
    )
    route = dict(url=url, model="model-fp8", max_async=1, truncate_prompt_tokens=1024)
    embed = EmbeddingFunc(
        2, primary, supports_asymmetric=True, send_dimensions=True, model_name="model"
    )
    pool = create_embedding_pool(embed, args, route)
    await pool.verify()
    sent.clear()
    await pool.embed(["one"], context="document", embedding_dim=2)
    result = await pool.embed(["A", "BB"], context="query", embedding_dim=2)
    assert result.tolist() == [[3, 1], [4, 1]]
    assert sent == [["Q:A", "Q:BB"]]


async def test_preparation_compacts_misses_into_full_batches_and_yields_to_cancellation():
    from lightrag.exceptions import PipelineCancelledException

    calls = []

    async def provider(texts, **kwargs):
        calls.append(texts)
        return np.array([[ord(t), 1] for t in texts])

    manager = install(provider, MemoryRedis())
    await manager.rag.embedding_func(["A", "C"])
    await manager.vector_cache.prepare({"A", "B", "C", "D"})
    assert calls == [["A", "C"], ["B", "D"]]
    with pytest.raises(PipelineCancelledException):
        await manager.merge(
            [({"X": []}, {})],
            pipeline_status={"cancellation_requested": True},
            pipeline_status_lock=asyncio.Lock(),
        )
    assert len(calls) == 2


async def test_bad_vectors_and_redis_outage_do_not_poison_retries():
    store = MemoryRedis()
    answers = iter([[[1]], [[1, 2]], [[3, 4]], [[5, 6]]])

    async def provider(texts):
        return np.array(next(answers))

    embed = install(provider, store).rag.embedding_func
    with pytest.raises(ValueError):
        await embed(["A"])
    assert not store.data
    assert (await embed(["A"])).tolist() == [[1, 2]]
    for key in store.data:
        store.data[key] = b"bad"
    assert (await embed(["A"])).tolist() == [[3, 4]]
    store.down = True
    assert (await embed(["A"])).tolist() == [[5, 6]]


async def test_merge_batches_names_before_lock_but_reads_live_state_inside(monkeypatch):
    store = MemoryRedis()
    store.down = True
    lock = asyncio.Lock()
    calls = []

    async def provider(texts, **kwargs):
        assert not lock.locked()
        calls.append(texts)
        return np.array([[ord(t), 1] for t in texts])

    manager = install(provider, store)
    manager.lock = lambda: lock
    embed = manager.rag.embedding_func

    async def resolve(results):
        assert lock.locked()
        assert (await embed(["B"], context="query", _priority=5)).tolist() == [[66, 1]]
        return results, []

    async def publish(results):
        assert lock.locked()
        assert (await embed(["A", "C"], context="document")).tolist() == [
            [65, 1],
            [67, 1],
        ]

    async def merge_graph(**kwargs):
        assert lock.locked()

    manager.resolve = resolve
    manager.sync_candidates = publish
    monkeypatch.setattr(operate, "merge_nodes_and_edges", merge_graph)
    result = await manager.merge([({"A": [], "B": []}, {("A", "C"): []})])
    assert "precompute" in result["timings_seconds"]
    assert sorted(map(len, calls)) == [1, 2]
    assert sorted(t for batch in calls for t in batch) == ["A", "B", "C"]
