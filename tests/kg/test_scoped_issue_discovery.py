"""Scoped issue discovery: identity staging, post-commit recall and isolation.

These tests exercise the real SQLite ledger, the durable discovery job queue and
the topic service with captured prompts. They do not touch product code.
"""

import asyncio
import contextlib
import json
import statistics
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.conflict_governance.discovery_context import (
    discovery_packets,
    discovery_prompt,
)
from lightrag.conflict_governance.issue_index import IssueIndex
from lightrag.conflict_governance.service import ConflictGovernance
from lightrag.conflict_governance.source_inventory import (
    attach_subject_aliases,
    claim_graph_anchor,
)
from lightrag.conflict_governance.store import GovernanceStore
from lightrag.conflict_governance.topic_service import TopicHistoryService

pytestmark = pytest.mark.offline


# --- helpers ---------------------------------------------------------------


def graph(names, edges=()):
    return {"names": dict(names), "edges": [list(edge) for edge in edges]}


def identity(subject, *partners):
    names = {subject: subject, **{partner: partner for partner in partners}}
    return graph(names, [[subject, partner] for partner in partners])


def add_claim(store, doc, text, subject, predicate, value, *, payload=None):
    """Finish one committed chunk and return its leased job, claim row and claim."""
    chunk = {"content": text}
    if payload is not None:
        chunk["_cpt_claim_graph"] = payload
    store.enqueue(doc, doc + ".md", {doc + "-0": chunk})
    job = store.take_job()
    claim = {"subject": subject, "predicate": predicate, "value": value, "quote": text}
    assert store.finish(job, [claim])
    return job, store.claims_for_job(job["id"])[0], claim


def make_service(store, answer=None):
    """Capture every discovery prompt; ``answer`` returns an assignments dict."""
    calls = []

    async def complete(prompt, **kwargs):
        calls.append(prompt)
        payload = answer(prompt) if answer else {"assignments": []}
        return payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)

    rag = SimpleNamespace(
        _role_llm_states={"extract": SimpleNamespace(wrapped=complete)},
        tokenizer=SimpleNamespace(encode=list),
    )
    return TopicHistoryService(rag, store), calls


def assign_first_candidate(prompt):
    packet = json.loads(prompt.splitlines()[-1])
    return {
        "assignments": [
            {
                "claim_ids": [row["id"]],
                "issue_id": row["candidate_ids"][0],
                "role": "assertion",
            }
            for row in packet["new_claims"]
            if row["candidate_ids"]
        ]
    }


def issue_of(store, claim_id):
    with store._db() as db:
        row = db.execute(
            "SELECT issue_id FROM issue_members WHERE claim_id=?", (claim_id,)
        ).fetchone()
        return row[0] if row else None


def scoped_row(index, claim_id):
    (row,) = index.verified_claims([claim_id])
    groups, unresolved = index.scope_groups([dict(row)])
    assert unresolved == [] and len(groups) == 1 and len(groups[0]) == 1
    return groups[0][0]


def packet_of(prompt):
    return json.loads(prompt.splitlines()[-1])


def table(store, sql, args=()):
    with store._db() as db:
        return [tuple(row) for row in db.execute(sql, args)]


async def until(load, timeout=10):
    async def poll():
        while True:
            value = await asyncio.to_thread(load)
            if value:
                return value
            await asyncio.sleep(0.02)

    return await asyncio.wait_for(poll(), timeout)


async def drain(service):
    job = service.issues.take_discovery_job()
    assert job is not None
    await service.process_discovery(job)


def count_statements(store, call):
    """Count SQL statements the store issues for one recall call."""
    counts = {"sql": 0}
    real = store._db

    @contextlib.contextmanager
    def counted(*args, **kwargs):
        with real(*args, **kwargs) as db:
            db.set_trace_callback(
                lambda _statement: counts.__setitem__("sql", counts["sql"] + 1)
            )
            yield db

    store._db = counted
    try:
        call()
    finally:
        store._db = real
    return counts["sql"]


def median_ms(call, repeats=20):
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples)


# --- merge boundary: only canonical objects, edges and source scope -------


def test_merge_records_only_canonical_names_edges_and_source_chunks():
    chunks = {
        "a": {"content": "李总负责华东项目，王五复核。"},
        "b": {"content": "另一份说明。"},
    }
    original = [({"李总": [{"source_id": "a"}]}, {})]
    resolved = [
        (
            {"李明华": [{"source_id": "a"}]},
            {("李明华", "王五"): [{"source_id": "a"}]},
        )
    ]
    decisions = [{"source": "李总", "target": "李明华", "reason": "merged"}]

    attach_subject_aliases(chunks, original, resolved, decisions)

    payload = chunks["a"]["_cpt_claim_graph"]
    assert set(payload) == {"names", "edges"}
    assert payload["names"] == {
        "李明华": "李明华",
        "李总": "李明华",
        "王五": "王五",
    }
    assert payload["edges"] == [("李明华", "王五")]
    assert chunks["a"]["_cpt_subject_aliases"] == {"李总": "李明华"}
    assert "_cpt_claim_graph" not in chunks["b"]

    # The relation partner is attached to a claim only when its own quote or
    # value names that endpoint, so unrelated edges never leak into a claim.
    quote_only = {
        "subject": "李总",
        "value": "",
        "quote": "李总负责华东项目。",
    }
    full = {
        "subject": "李总",
        "value": "王五",
        "quote": "李总负责华东项目，王五复核。",
    }
    assert claim_graph_anchor(payload, quote_only) == ("李明华", ())
    assert claim_graph_anchor(payload, full) == ("李明华", ("王五",))


@pytest.mark.asyncio
async def test_stage_resolved_round_trips_graph_payload_into_queued_job(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    governance = ConflictGovernance(SimpleNamespace(), store)
    chunks = {
        "a": {"content": "华东试点本月启动。"},
        "b": {"content": "另有说明。"},
    }
    original = [({"华东试点": [{"source_id": "a"}]}, {})]
    decisions = [
        {"source": "华东试点", "target": "华东门店试点", "reason": "merged"}
    ]

    await governance.stage_resolved("doc", "doc.md", chunks, original, [], decisions)
    # Staging is invisible to the claim worker until the document commits.
    assert store.take_job() is None
    await governance.record("doc", "doc.md", chunks)

    reopened = GovernanceStore(tmp_path / "ledger.sqlite3")
    persisted = {
        row[0]: (row[1], row[2])
        for row in table(
            reopened,
            """SELECT j.chunk_id,g.payload,a.aliases FROM jobs j
               LEFT JOIN cpt_claim_graph g ON g.job_id=j.id
               LEFT JOIN cpt_subject_aliases a ON a.job_id=j.id
               ORDER BY j.id""",
        )
    }
    assert json.loads(persisted["a"][0]) == {
        "names": {"华东试点": "华东门店试点"},
        "edges": [],
    }
    assert json.loads(persisted["a"][1]) == {"华东试点": "华东门店试点"}
    assert persisted["b"] == (None, None)


# --- the committed document is compared against history in the background


@pytest.mark.asyncio
async def test_background_worker_finds_the_historical_original_quote(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    old_quote = "曙光电站负责人为甲。"
    old_job, old_row, old_claim = add_claim(
        store,
        "dawn",
        old_quote,
        "曙光电站",
        "负责人",
        "甲",
        payload=identity("曙光电站", "甲"),
    )
    index.index_claims([dict(old_row)])
    old_issue = issue_of(store, old_row["id"])
    # The old document settles its own discovery before the new one arrives.
    old_service, _ = make_service(store)
    await old_service.observe_job(old_job, [old_claim], [])
    await drain(old_service)
    assert issue_of(store, old_row["id"]) == old_issue

    new_job, new_row, new_claim = add_claim(
        store,
        "new",
        "曙光电站负责人由甲改派乙。",
        "曙光电站",
        "负责人",
        "乙",
        payload=identity("曙光电站", "乙"),
    )
    service, calls = make_service(store, assign_first_candidate)
    await service.observe_job(new_job, [new_claim], [])

    def discovery_finished():
        with store._db() as db:
            return db.execute(
                "SELECT 1 FROM issue_jobs WHERE job_id=? AND state='done'",
                (new_job["id"],),
            ).fetchone()

    worker = asyncio.create_task(service.run_discovery())
    try:
        await until(discovery_finished)
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)

    assert issue_of(store, new_row["id"]) == old_issue
    packets = [packet_of(call) for call in calls]
    (packet,) = [
        item
        for item in packets
        if any(row["id"] == new_row["id"] for row in item["new_claims"])
    ]
    assert [row["candidate_ids"] for row in packet["new_claims"]] == [[old_issue]]
    shown = [
        example["quote"] for candidate in packet["candidates"]
        for example in candidate["examples"]
    ]
    assert old_quote in shown
    (topic,) = store.topics()
    assert topic["member_count"] == 2
    assert topic["generation_status"] == "queued"


# --- trusted object plus an existing relation comes first -----------------


@pytest.mark.asyncio
async def test_object_relation_route_prefers_the_related_old_source(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    relation_quote = "曙光电站负责人为甲，负责并网验收。"
    _, relation_row, _ = add_claim(
        store,
        "dawn",
        relation_quote,
        "曙光电站",
        "负责人",
        "甲",
        payload=identity("曙光电站", "甲"),
    )
    _, other_row, _ = add_claim(
        store,
        "capacity",
        "曙光电站并网容量为一百兆瓦。",
        "曙光电站",
        "并网容量",
        "一百兆瓦",
        payload=identity("曙光电站"),
    )
    index.index_claims([dict(relation_row), dict(other_row)])
    relation_issue = issue_of(store, relation_row["id"])

    new_job, new_row, new_claim = add_claim(
        store,
        "new",
        "曙光电站负责人仍由甲负责并网验收。",
        "曙光电站",
        "负责人",
        "甲",
        payload=identity("曙光电站", "甲"),
    )
    await make_service(store)[0].observe_job(new_job, [new_claim], [])

    row = scoped_row(index, new_row["id"])
    recalled = index.recall([row], {}, 24, discovery_evidence=True, scoped=True)
    routes = recalled["signals"][relation_issue]["scoped_pairs"][new_row["id"]]
    assert routes[relation_row["id"]] == "field"
    assert recalled["other"][0]["id"] == relation_issue
    assert recalled["other"][0]["examples"][0]["quote"] == relation_quote
    # The same object without the evidenced relation is still a fallback.
    other_issue = issue_of(store, other_row["id"])
    assert recalled["signals"][other_issue]["scoped_pairs"][new_row["id"]] == {
        other_row["id"]: "object"
    }


# --- an old object with a new relation edge still finds the old sentence --


@pytest.mark.asyncio
async def test_old_object_new_relation_edge_still_finds_the_old_quote(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    old_quote = "曙光电站负责人为甲。"
    _, old_row, _ = add_claim(
        store,
        "dawn",
        old_quote,
        "曙光电站",
        "负责人",
        "甲",
        payload=identity("曙光电站", "甲"),
    )
    index.index_claims([dict(old_row)])
    old_issue = issue_of(store, old_row["id"])

    new_job, new_row, new_claim = add_claim(
        store,
        "new",
        "曙光电站负责人由甲改派乙。",
        "曙光电站",
        "负责人",
        "乙",
        payload=identity("曙光电站", "乙"),
    )
    await make_service(store, assign_first_candidate)[0].observe_job(
        new_job, [new_claim], []
    )

    old_partner = table(
        store, "SELECT partner FROM issue_claim_edges WHERE claim_id=?", (old_row["id"],)
    )
    new_partner = table(
        store, "SELECT partner FROM issue_claim_edges WHERE claim_id=?", (new_row["id"],)
    )
    assert old_partner == [("甲",)] and new_partner == [("乙",)]

    row = scoped_row(index, new_row["id"])
    recalled = index.recall([row], {}, 24, discovery_evidence=True, scoped=True)
    assert recalled["signals"][old_issue]["scoped_pairs"][new_row["id"]] == {
        old_row["id"]: "field"
    }
    assert recalled["other"][0]["examples"][0]["quote"] == old_quote

    service, calls = make_service(store, assign_first_candidate)
    await drain(service)
    assert issue_of(store, new_row["id"]) == old_issue
    assert any(old_quote in call for call in calls)


# --- a genuinely new object never reaches broad retrieval or the model ----


@pytest.mark.asyncio
async def test_new_object_skips_vector_and_graph_recall_and_the_model(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    add_claim(
        store,
        "dawn",
        "曙光电站负责人为甲。",
        "曙光电站",
        "负责人",
        "甲",
        payload=identity("曙光电站", "甲"),
    )
    index.index_claims(index.pending_claims())

    text = "晨光电站负责人由甲改为乙。"
    claim = {
        "subject": "晨光电站",
        "predicate": "负责人",
        "value": "乙",
        "quote": text,
    }
    store.enqueue(
        "new",
        "new.md",
        {
            "new-0": {
                "content": text,
                "_cpt_joint_claims": json.dumps([claim], ensure_ascii=False),
                "_cpt_claim_graph": identity("晨光电站", "乙"),
            }
        },
    )
    job = store.take_job()
    chunks_vdb = SimpleNamespace(query=AsyncMock(return_value=[]))
    rag = SimpleNamespace(
        chunks_vdb=chunks_vdb,
        _role_llm_states={"extract": SimpleNamespace(wrapped=AsyncMock())},
    )
    service = ConflictGovernance(rag, store)
    service.topic_history.auto_discover = True

    claims = await service._detect(job)

    assert [row["subject"] for row in claims] == ["晨光电站"]
    assert job["_local_issue_recall"] is True
    chunks_vdb.query.assert_not_awaited()
    rag._role_llm_states["extract"].wrapped.assert_not_awaited()
    assert store.finish(job, claims)

    service.topic_history.auto_discover = True
    await service.topic_history.observe_job(job, claims, [])
    worker, calls = make_service(store)
    await worker.process_discovery(worker.issues.take_discovery_job())
    assert calls == []
    assert worker.issues.discovery_counts() == {"done": 1}


# --- ambiguity and legacy data fall back, never silently scoped -----------


@pytest.mark.asyncio
async def test_ambiguous_identity_falls_back_to_unscoped_recall(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    text = "朝阳电站负责人由甲改为乙。"
    claim = {
        "subject": "朝阳电站",
        "predicate": "负责人",
        "value": "乙",
        "quote": text,
    }
    store.enqueue(
        "new",
        "new.md",
        {
            "new-0": {
                "content": text,
                "_cpt_joint_claims": json.dumps([claim], ensure_ascii=False),
                "_cpt_claim_graph": {"names": {"朝阳电站": None, "乙": "乙"}, "edges": []},
            }
        },
    )
    job = store.take_job()
    chunks_vdb = SimpleNamespace(query=AsyncMock(return_value=[]))
    rag = SimpleNamespace(
        chunks_vdb=chunks_vdb,
        _role_llm_states={"extract": SimpleNamespace(wrapped=AsyncMock())},
    )
    service = ConflictGovernance(rag, store)
    service.topic_history.auto_discover = True

    claims = await service._detect(job)

    assert job["_local_issue_recall"] is False
    chunks_vdb.query.assert_awaited_once_with(text, top_k=12)
    assert index.can_scope_subjects(job["id"], claims) is False
    assert store.finish(job, claims)
    claim_id = store.claims_for_job(job["id"])[0]["id"]
    groups, unresolved = index.scope_groups(
        [dict(index.verified_claims([claim_id])[0])]
    )
    assert groups == [] and len(unresolved) == 1


@pytest.mark.asyncio
async def test_legacy_claim_is_still_found_by_its_original_subject(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    # This claim predates graph payloads: only its original subject survives.
    _old_job, old_row, _ = add_claim(
        store, "legacy", "曙光电站负责人为甲。", "曙光电站", "负责人", "甲"
    )
    index.index_claims([dict(old_row)])
    assert table(
        store,
        "SELECT object_id,confirmed FROM issue_claim_objects WHERE claim_id=?",
        (old_row["id"],),
    ) == [("曙光电站", 0)]

    new_job, new_row, new_claim = add_claim(
        store,
        "new",
        "曙光电站负责人由甲改派乙。",
        "曙光电站",
        "负责人",
        "乙",
        payload=identity("曙光电站", "乙"),
    )
    service, calls = make_service(store, assign_first_candidate)
    await service.observe_job(new_job, [new_claim], [])

    row = scoped_row(index, new_row["id"])
    recalled = index.recall([row], {}, 24, discovery_evidence=True, scoped=True)
    (candidate,) = recalled["other"]
    assert candidate["examples"][0]["quote"] == "曙光电站负责人为甲。"
    assert recalled["signals"][candidate["id"]]["scoped_pairs"][new_row["id"]] == {
        old_row["id"]: "field"
    }
    await drain(service)
    assert issue_of(store, new_row["id"]) == issue_of(store, old_row["id"])
    assert len(calls) == 1


def test_scoping_waits_for_the_legacy_watermark_backfill(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    # A pre-existing claim leaves the schema watermark behind the claim range.
    add_claim(store, "legacy", "老电站负责人为丁。", "老电站", "负责人", "丁")
    index = IssueIndex(store)
    new_job, _, new_claim = add_claim(
        store,
        "new",
        "新电站负责人为乙。",
        "新电站",
        "负责人",
        "乙",
        payload=identity("新电站", "乙"),
    )
    assert index.can_scope_subjects(new_job["id"], [new_claim]) is False

    assert index.backfill_scopes() == 1

    assert index.can_scope_subjects(new_job["id"], [new_claim]) is True


# --- one chunk, several objects: per-claim isolation -----------------------


@pytest.mark.asyncio
async def test_several_objects_in_one_chunk_keep_their_own_comparisons(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    dawn_quote = "曙光电站负责人为甲。"
    rail_quote = "铁路项目负责人为乙。"
    _, dawn_row, _ = add_claim(
        store,
        "dawn",
        dawn_quote,
        "曙光电站",
        "负责人",
        "甲",
        payload=identity("曙光电站", "甲"),
    )
    _, rail_row, _ = add_claim(
        store,
        "rail",
        rail_quote,
        "铁路项目",
        "负责人",
        "乙",
        payload=identity("铁路项目", "乙"),
    )
    index.index_claims([dict(dawn_row), dict(rail_row)])
    dawn_issue, rail_issue = (
        issue_of(store, dawn_row["id"]),
        issue_of(store, rail_row["id"]),
    )

    text = "曙光电站负责人由甲改派乙。铁路项目负责人由乙改为丙。"
    claims = [
        {
            "subject": "曙光电站",
            "predicate": "负责人",
            "value": "乙",
            "quote": "曙光电站负责人由甲改派乙。",
        },
        {
            "subject": "铁路项目",
            "predicate": "负责人",
            "value": "丙",
            "quote": "铁路项目负责人由乙改为丙。",
        },
    ]
    payload = graph(
        {"曙光电站": "曙光电站", "乙": "乙", "铁路项目": "铁路项目", "丙": "丙"},
        [["曙光电站", "乙"], ["铁路项目", "丙"]],
    )
    store.enqueue("batch", "batch.md", {"batch-0": {"content": text, "_cpt_claim_graph": payload}})
    job = store.take_job()
    assert store.finish(job, claims)
    new_rows = store.claims_for_job(job["id"])

    service, calls = make_service(store, assign_first_candidate)
    await service.observe_job(job, claims, [])
    await drain(service)

    packet = packet_of(calls[0])
    expected = {
        new_rows[0]["id"]: [dawn_issue],
        new_rows[1]["id"]: [rail_issue],
    }
    assert {
        row["id"]: row["candidate_ids"] for row in packet["new_claims"]
    } == expected
    assert issue_of(store, new_rows[0]["id"]) == dawn_issue
    assert issue_of(store, new_rows[1]["id"]) == rail_issue


# --- batch and concurrent ingestion keep every comparison ------------------


@pytest.mark.asyncio
async def test_batch_and_concurrent_workers_do_not_lose_comparisons(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    dawn_quote = "曙光电站负责人为甲。"
    rail_quote = "铁路项目负责人为乙。"
    _, dawn_row, _ = add_claim(
        store,
        "dawn",
        dawn_quote,
        "曙光电站",
        "负责人",
        "甲",
        payload=identity("曙光电站", "甲"),
    )
    _, rail_row, _ = add_claim(
        store,
        "rail",
        rail_quote,
        "铁路项目",
        "负责人",
        "乙",
        payload=identity("铁路项目", "乙"),
    )
    index.index_claims([dict(dawn_row), dict(rail_row)])
    dawn_issue, rail_issue = (
        issue_of(store, dawn_row["id"]),
        issue_of(store, rail_row["id"]),
    )

    chunks = {
        "nw-0": {
            "content": "曙光电站负责人由甲改派乙。",
            "_cpt_claim_graph": identity("曙光电站", "乙"),
        },
        "nr-0": {
            "content": "铁路项目负责人由乙改为丙。",
            "_cpt_claim_graph": identity("铁路项目", "丙"),
        },
    }
    store.enqueue("batch", "batch.md", chunks)
    jobs = [job for job in (store.take_job(), store.take_job()) if job]
    assert len(jobs) == 2
    claim_by_chunk = {
        "nw-0": {
            "subject": "曙光电站",
            "predicate": "负责人",
            "value": "乙",
            "quote": "曙光电站负责人由甲改派乙。",
        },
        "nr-0": {
            "subject": "铁路项目",
            "predicate": "负责人",
            "value": "丙",
            "quote": "铁路项目负责人由乙改为丙。",
        },
    }
    for job in jobs:
        assert store.finish(job, [claim_by_chunk[job["chunk_id"]]])

    service, calls = make_service(store, assign_first_candidate)
    for job in jobs:
        await service.observe_job(job, [claim_by_chunk[job["chunk_id"]]], [])

    claimed = []
    while True:
        job = index.take_discovery_job()
        if job is None:
            break
        claimed.append(job)
    assert len(claimed) == 2
    await asyncio.gather(*(service.process_discovery(job) for job in claimed))

    assert index.discovery_counts() == {"done": 2}
    merged = {
        claim_id: issue
        for claim_id, issue in table(
            store,
            "SELECT claim_id,issue_id FROM issue_members ORDER BY claim_id",
        )
    }
    assert merged[dawn_row["id"]] == dawn_issue
    assert merged[rail_row["id"]] == rail_issue
    new_claims = [
        row for job in jobs for row in store.claims_for_job(job["id"])
    ]
    assert {merged[row["id"]] for row in new_claims} == {dawn_issue, rail_issue}
    assert len(calls) == 2


# --- agreement and opposition both land in one topic for rewriting --------


@pytest.mark.asyncio
async def test_agreement_and_opposition_merge_into_one_topic_for_rewrite(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    support_quote = "差旅住宿标准维持500元。"
    oppose_quote = "差旅住宿标准应下调到400元。"
    _, support_row, _ = add_claim(
        store,
        "support",
        support_quote,
        "差旅住宿标准",
        "金额",
        "500元",
        payload=identity("差旅住宿标准"),
    )
    _, oppose_row, _ = add_claim(
        store,
        "oppose",
        oppose_quote,
        "差旅住宿标准",
        "金额",
        "400元",
        payload=identity("差旅住宿标准"),
    )
    index.index_claims([dict(support_row), dict(oppose_row)])
    target = issue_of(store, support_row["id"])
    index.apply_discovery(
        [{"claim_ids": [oppose_row["id"]], "issue_id": target, "role": "assertion"}]
    )

    text = "差旅住宿标准维持500元。差旅住宿标准调整为650元。"
    claims = [
        {
            "subject": "差旅住宿标准",
            "predicate": "金额",
            "value": "500元",
            "quote": "差旅住宿标准维持500元。",
        },
        {
            "subject": "差旅住宿标准",
            "predicate": "金额",
            "value": "650元",
            "quote": "差旅住宿标准调整为650元。",
        },
    ]
    store.enqueue(
        "new",
        "new.md",
        {
            "new-0": {
                "content": text,
                "_cpt_claim_graph": identity("差旅住宿标准"),
            }
        },
    )
    job = store.take_job()
    assert store.finish(job, claims)
    service, calls = make_service(store, assign_first_candidate)
    await service.observe_job(job, claims, [])
    await drain(service)

    (packet,) = [packet_of(call) for call in calls]
    # Both the agreeing and the opposing statement see the historical issue,
    # and that issue shows one source from each side.
    assert all(
        target in row["candidate_ids"] for row in packet["new_claims"]
    )
    candidate = next(c for c in packet["candidates"] if c["id"] == target)
    assert {example["quote"] for example in candidate["examples"]} == {
        support_quote,
        oppose_quote,
    }
    (topic,) = store.topics()
    assert topic["member_count"] == 4
    assert topic["generation_status"] == "queued"


# --- the same relation with a different matter is not merged automatically


@pytest.mark.asyncio
async def test_same_relation_different_matters_reach_review_not_merge(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)
    payload = identity("销售部")
    _, cable_row, _ = add_claim(
        store,
        "cable",
        "销售部在会上讨论采购部货梯钢索更换。",
        "销售部",
        "讨论意见",
        "更换钢索",
        payload=payload,
    )
    _, uniform_row, _ = add_claim(
        store,
        "uniform",
        "销售部在会上讨论采购部冬装订购。",
        "销售部",
        "讨论意见",
        "订购冬装",
        payload=payload,
    )
    index.index_claims([dict(cable_row), dict(uniform_row)])
    cable_issue = issue_of(store, cable_row["id"])
    uniform_issue = issue_of(store, uniform_row["id"])
    assert cable_issue != uniform_issue

    new_job, new_row, new_claim = add_claim(
        store,
        "new",
        "销售部在会上讨论档案归档安排。",
        "销售部",
        "讨论意见",
        "归档",
        payload=payload,
    )
    # A refusal to merge is recorded as reviewable uncertainty, never a move.
    service, calls = make_service(store)
    await service.observe_job(new_job, [new_claim], [])
    await drain(service)

    assert len(calls) == 1
    assert issue_of(store, cable_row["id"]) == cable_issue
    assert issue_of(store, uniform_row["id"]) == uniform_issue
    assert issue_of(store, new_row["id"]) not in {cable_issue, uniform_issue}
    reviews = index.membership_reviews(10, 0)
    assert reviews[0]["id"] == new_row["id"]
    assert {candidate["id"] for candidate in reviews[0]["candidates"]} == {
        cable_issue,
        uniform_issue,
    }


# --- context budget --------------------------------------------------------


def test_packets_respect_the_prompt_budget_and_keep_every_comparison():
    detail = "承运人填写交接单并登记样品编号与冷藏箱温度。" * 20
    rows = [
        {
            "id": index,
            "subject": "仓库",
            "predicate": "冷链采样程序",
            "scope": "",
            "quote": f"议案 GW-22 在第{index}号仓库执行，每车留样。{detail}",
            "file_path": "new.md",
        }
        for index in range(1, 7)
    ]
    candidates = [
        {
            "id": 100 + index,
            "title": f"抽检议题{index}",
            "status": "open",
            "members": 1,
            "examples": [
                {
                    "claim_id": 200 + index,
                    "subject": "仓库",
                    "predicate": "冷链采样程序",
                    "quote": f"议案 GW-22 要求第{index}号仓库逐车抽检。{detail}",
                    "file": "old.md",
                }
            ],
        }
        for index in range(1, 4)
    ]
    by_claim = {row["id"]: [candidate["id"] for candidate in candidates] for row in rows}
    adjacent = [
        {"chunk_id": "vote", "text": "现场核对资料。" * 40 + "表决一致通过 GW-22 逐车留样。"}
    ]
    tokenizer = SimpleNamespace(encode=list)
    budget = 1400

    packets = list(
        discovery_packets(
            "I:", rows, candidates, adjacent, by_claim, tokenizer, budget
        )
    )
    assert packets
    for page, items, windows in packets:
        assert len(tokenizer.encode(discovery_prompt("I:", page, items, windows))) <= budget
        assert {row["id"] for row in page} <= set(by_claim)
        for candidate in items:
            assert candidate["id"] in by_claim[page[0]["id"]]

    covered = {row["id"] for page, _, _ in packets for row in page}
    assert covered == {row["id"] for row in rows}
    assert any("表决一致通过" in window["text"] for _, _, ws in packets for window in ws)
    # Shrinking keeps an original substring of every quote.
    originals = {row["id"]: row["quote"] for row in rows}
    for page, _, _ in packets:
        for row in page:
            assert row["quote"] in originals[row["id"]]


# --- small-scale cost and isolation measurement ----------------------------


def test_scoped_recall_issues_fewer_queries_and_skips_other_objects(tmp_path):
    store = GovernanceStore(tmp_path / "ledger.sqlite3")
    index = IssueIndex(store)

    for number in range(60):
        text = f"第{number}份材料记载主题{number}号事项。"
        subject = f"主题{number}"
        add_claim(
            store,
            f"doc{number}",
            text,
            subject,
            "事项",
            str(number),
            payload=graph({subject: subject}),
        )
    relation_quote = "曙光电站负责人为甲。"
    distractor_quote = "晨光电站负责人为乙，光伏并网容量一百兆瓦。"
    _, relation_row, _ = add_claim(
        store,
        "relation",
        relation_quote,
        "曙光电站",
        "负责人",
        "甲",
        payload=identity("曙光电站", "甲"),
    )
    _, distractor_row, _ = add_claim(
        store,
        "distractor",
        distractor_quote,
        "晨光电站",
        "负责人",
        "乙",
        payload=identity("晨光电站", "乙"),
    )
    index.index_claims(index.pending_claims(200))
    relation_issue = issue_of(store, relation_row["id"])
    distractor_issue = issue_of(store, distractor_row["id"])

    text = "曙光电站负责人由甲改为乙，光伏并网容量不变。"
    new_job, new_row, _new_claim = add_claim(
        store,
        "new",
        text,
        "曙光电站",
        "负责人",
        "乙",
        payload=identity("曙光电站", "乙"),
    )
    index.observe_job(new_job["id"], "new", "new-0", [dict(new_row)], {}, [], None)
    row = dict(new_row) | {"_canonical_subject": "曙光电站", "_scope_aliases": []}
    rows = [row]

    scoped = index.recall(rows, {}, 24, discovery_evidence=True, scoped=True)
    unscoped = index.recall(rows, {}, 24, discovery_evidence=True, scoped=False)
    scoped_statements = count_statements(
        store, lambda: index.recall(rows, {}, 24, discovery_evidence=True, scoped=True)
    )
    unscoped_statements = count_statements(
        store, lambda: index.recall(rows, {}, 24, discovery_evidence=True, scoped=False)
    )
    scoped_ms = median_ms(
        lambda: index.recall(rows, {}, 24, discovery_evidence=True, scoped=True)
    )
    unscoped_ms = median_ms(
        lambda: index.recall(rows, {}, 24, discovery_evidence=True, scoped=False)
    )
    print(
        f"scoped: {scoped_statements} SQL/repeat, {scoped_ms:.2f} ms; "
        f"unscoped: {unscoped_statements} SQL/repeat, {unscoped_ms:.2f} ms"
    )

    # Measured on 63 indexed documents with one new claim and no vector
    # neighbours: the entity-scoped path runs a bounded number of lookups,
    # while the broad lexical path scans one posting list per query term.
    assert scoped_statements < unscoped_statements
    assert {candidate["id"] for candidate in scoped["other"]} == {relation_issue}
    assert distractor_issue not in {
        candidate["id"] for candidate in scoped["other"]
    }
    assert distractor_issue in {
        candidate["id"] for candidate in unscoped["other"]
    }
    assert scoped["signals"][relation_issue]["scoped_pairs"][new_row["id"]] == {
        relation_row["id"]: "field"
    }
