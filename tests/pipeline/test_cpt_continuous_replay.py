"""Replay the missed 0542 ballot and a late arrival using an isolated SQLite ledger.

The three quoted passages are transcribed from 0542, chunks 000 and 001.
Only model/embedding responses are fixtures. Discovery, quote validation,
membership, generation, publication, source projection and export run normally.
"""

import json
from types import SimpleNamespace

import pytest

from lightrag.conflict_governance.cpt_export import cpt_status, export_cpt
from lightrag.conflict_governance.service import ConflictGovernance
from lightrag.conflict_governance.store import GovernanceStore

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

PRO = "奋进是过程，以奋斗者为本是结果导向，以结果为导向能更好管理。"
CON = "改词的力量不大，重点在于宣传和对应体制的变化；价值观在于宣导，如果强调结果，不改会更好。"
BALLOT = "选择“奋进”还是“以奋斗者为本”作为核心价值观：全票通过“奋进”。"
ISSUE = "核心价值观选“奋进”还是“以奋斗者为本”？"
EXTRACTED = {
    PRO: ("词义选择", "以结果为导向能更好管理", "proposal"),
    CON: ("宣导方式", "不改会更好", "objection"),
    BALLOT: ("核心价值观表决", "全票通过“奋进”", "decision"),
}
NARRATION = {
    PRO: "一种意见认为，以奋斗者为本更能体现结果导向。",
    CON: "另一种意见强调价值观的宣传和相应体制，主张保留原词。",
    BALLOT: "会议表决全票选择“奋进”。",
}


class EmptyVectorIndex:
    async def get_vectors_by_ids(self, ids):
        return {}

    async def query(self, *args, **kwargs):
        # The test deliberately supplies no hints about related documents.
        return []


class FixtureModel:
    def __init__(self):
        self.candidate_counts = []
        self.historical_packets = []
        self.decisions_seen_by_writer = []
        self.skip_initial_ballot = False
        self.additional_ballots = []

    async def __call__(self, prompt, **kwargs):
        if "You extract factual claims" in prompt:
            passage = prompt.split("\n<<<\n")[1].split("\n>>>")[0]
            result = [
                {
                    "subject": "凡岛核心价值观",
                    "predicate": field,
                    "value": value,
                    "scope": "",
                    "quote": quote,
                    "role": role,
                }
                for quote, (field, value, role) in EXTRACTED.items()
                if quote in passage
                and not (quote == BALLOT and self.skip_initial_ballot)
            ]
        else:
            packet = json.loads(prompt.splitlines()[-1])
            if "new_claims" in packet:
                result = self.discover(packet)
            else:
                result = self.write(packet, prompt)
        return json.dumps(result, ensure_ascii=False)

    def discover(self, packet):
        new = {r["id"] for r in packet["new_claims"]}
        self.candidate_counts.append(len(packet["candidates"]))
        relevant = [
            c
            for c in packet["candidates"]
            if any(
                e["quote"] in EXTRACTED and e["claim_id"] not in new
                for e in c["examples"]
            )
        ]
        if relevant:
            self.historical_packets.append((new, packet["candidates"]))
        decision = {"claim_ids": sorted(new), "role": "assertion", "reason": ""}
        if relevant:
            target = max(
                relevant, key=lambda c: (c["status"] == "promoted", c["members"])
            )
            decision["issue_id"] = target["id"]
        else:
            decision["title"] = ISSUE
        decision["decisive"] = [
            {"chunk_id": row["chunk_id"], "quote": BALLOT}
            for row in packet["adjacent"]
            if BALLOT in row["text"]
        ]
        for row in packet["adjacent"]:
            if BALLOT in row["text"]:
                decision["decisive"].extend(
                    {"chunk_id": row["chunk_id"], "quote": quote}
                    for quote in self.additional_ballots
                )
        return {"assignments": [decision]}

    def write(self, packet, prompt):
        members = {r["quote"]: r["id"] for r in packet["members"]}
        if "你是证据质询员" in prompt:
            return {
                "critique": ["依据已登记原句核对观点与票决。"],
                "search_queries": [],
                "current_basis": [],
            }
        # Every sentence is generated solely from a registered source in the
        # model's input. A missing ballot cannot be supplied by the fixture.
        lines = [
            {"text": text, "evidence_ids": [members[quote]]}
            for quote, text in NARRATION.items()
            if quote in members
        ]
        result = {
            "sentences": lines,
            "current": [],
            "gaps": [],
            "unverified_pairs": [],
            "review_needed": False,
        }
        if "你是讨论整理员" not in prompt:
            self.decisions_seen_by_writer.append(BALLOT in members)
            result["focus"] = {
                "question": ISSUE,
                "kind": "互补说明",
                "positions": [{"label": "原文", **lines[0]}],
            }
        return result


def service(path):
    store, model = GovernanceStore(path), FixtureModel()
    rag = SimpleNamespace(
        _role_llm_states={"extract": SimpleNamespace(wrapped=model)},
        chunks_vdb=EmptyVectorIndex(),
    )
    return ConflictGovernance(rag, store), model


async def process(service):
    while job := service.store.take_job():
        await service._process_job(job)
    issues = service.topic_history.issues
    while job := issues.take_discovery_job():
        await service.topic_history.process_discovery(job)
    assert not set(issues.discovery_counts()) - {"done"}
    while item := service.store.take_topic_generation():
        await service.topic_history._generate(*item)


def rewrites(result):
    return [p for p in result["paragraphs"] if p["kind"] == "rewrite"]


async def test_0542_uses_adjacent_ballot_as_a_cited_source(tmp_path):
    gov, model = service(tmp_path / "real-example.sqlite3")
    gov.store.enqueue(
        "0542",
        "0542_凡岛网络第66次管理研讨会精彩言论--核心价值观.md",
        {
            "0542-chunk-000": PRO + CON,
            "0542-chunk-001": BALLOT,
        },
        expected_chunks=2,
    )
    while job := gov.store.take_job():
        await gov._process_job(job)
    while job := gov.topic_history.issues.take_discovery_job():
        await gov.topic_history.process_discovery(job)
    # The real promotion already selected the members. Before the first
    # writer commits, the initial, settled sources still cover both chunks.
    transitional = export_cpt(gov.store)
    assert [p["text"] for p in transitional["paragraphs"]] == [PRO + CON, BALLOT]
    assert transitional["summary"]["pending_topics"] == 1
    assert transitional["summary"]["withheld_documents"] == 0
    await process(gov)
    result = export_cpt(gov.store)
    (para,) = rewrites(result)
    assert para["text"] == "".join(NARRATION.values())
    assert {s["chunk_id"] for s in para["sources"]} == {
        "0542-chunk-000",
        "0542-chunk-001",
    }
    with gov.store._db() as db:
        evidence = db.execute(
            "SELECT claim_id FROM issue_evidence WHERE chunk_id=? AND quote=?",
            ("0542-chunk-001", BALLOT),
        ).fetchone()
    assert evidence and evidence[0] in {s["claim_id"] for s in para["sources"]}
    assert model.decisions_seen_by_writer[-1]
    assert result == export_cpt(gov.store)


async def test_raw_ballot_missed_by_extractor_registers_only_the_verifiable_agenda(
    tmp_path,
):
    gov, model = service(tmp_path / "raw-ballot.sqlite3")
    model.skip_initial_ballot = True
    different_agenda = "管理平台升级议案全票通过。"
    # One other agenda verbatim, one fabricated result and one generic
    # substring are presented to the validator alongside the real ballot.
    model.additional_ballots = [different_agenda, "全票通过“改名”。", "全票通过"]
    gov.store.enqueue(
        "0542",
        "0542.md",
        {
            "0542-chunk-000": PRO + CON,
            "0542-chunk-001": BALLOT + different_agenda,
        },
        expected_chunks=2,
    )
    await process(gov)
    result = export_cpt(gov.store)
    (paragraph,) = rewrites(result)
    assert paragraph["text"] == "".join(NARRATION.values())
    assert [p["text"] for p in result["paragraphs"] if p["kind"] == "residual"] == [
        different_agenda
    ]
    with gov.store._db() as db:
        recovered = db.execute(
            """SELECT c.id,c.quote,c.start_offset FROM claims c JOIN jobs j ON c.job_id=j.id
               WHERE j.chunk_id='0542-chunk-001' ORDER BY c.id"""
        ).fetchall()
        links = db.execute("SELECT claim_id,quote FROM issue_evidence").fetchall()
    assert len(recovered) == 1 and (
        recovered[0]["quote"],
        recovered[0]["start_offset"],
    ) == (BALLOT, 0)
    assert [tuple(r) for r in links] == [(recovered[0]["id"], BALLOT)]
    assert recovered[0]["id"] in {s["claim_id"] for s in paragraph["sources"]}


async def test_rejected_issue_membership_cannot_seed_an_adjacent_ballot(tmp_path):
    gov, _ = service(tmp_path / "rejected.sqlite3")
    store, index = gov.store, gov.topic_history.issues
    for doc, quote in (("one", PRO), ("two", CON), ("ballot", BALLOT)):
        store.enqueue(doc, doc + ".md", {doc: quote})
        job = store.take_job()
        claims = (
            []
            if quote == BALLOT
            else [dict(subject="核心价值观", predicate=doc, value=quote, quote=quote)]
        )
        assert store.finish(job, claims)
        await gov.topic_history.observe_job(job, claims, [])
    with store._db() as db:
        seeds = list(
            db.execute("SELECT claim_id,issue_id FROM issue_members ORDER BY claim_id")
        )
    first, other = seeds
    topic = store.create_topic(ISSUE)
    store.set_topic_members(topic["id"], [other["claim_id"]])
    index.mark_promoted(other["issue_id"], topic["id"])
    # A previously promoted claim cannot be moved out from under its active
    # issue by a fresh model assignment. No ballot may be written on its behalf.
    touched = index.apply_discovery(
        [
            {
                "claim_ids": [other["claim_id"]],
                "issue_id": first["issue_id"],
                "decisive": [{"chunk_id": "ballot", "quote": BALLOT}],
            }
        ]
    )
    assert touched == []
    with store._db() as db:
        assert db.execute("SELECT count(*) FROM issue_evidence").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM claims").fetchone()[0] == 2


async def test_late_unextracted_ballot_reopens_its_neighbor_once(tmp_path):
    gov, model = service(tmp_path / "delayed-ballot.sqlite3")
    model.skip_initial_ballot = True
    store, index = gov.store, gov.topic_history.issues
    store.enqueue("0542", "0542.md", {"0542-chunk-000": PRO + CON}, expected_chunks=2)
    await process(gov)
    padding = "本次会议一般性情况介绍。" * 200
    store.enqueue(
        "0542", "0542.md", {"0542-chunk-001": padding + BALLOT}, expected_chunks=2
    )
    await gov._process_job(store.take_job())
    ballot = index.take_discovery_job()
    assert ballot["chunk_id"] == "0542-chunk-001"
    await gov.topic_history.process_discovery(ballot)
    assert cpt_status(store)["pending_discovery_documents"] == 1
    with store._db() as db:
        assert [
            r[0] for r in db.execute("SELECT checked FROM issue_ballot_revisits")
        ] == [0]
    await process(gov)
    final = export_cpt(store)
    (para,) = rewrites(final)
    assert para["text"] == "".join(NARRATION.values())
    assert any(
        s["chunk_id"] == ballot["chunk_id"] and s["start"] == len(padding)
        for s in para["sources"]
    )
    assert [p["text"] for p in final["paragraphs"] if p["kind"] == "residual"] == [
        padding
    ]
    with store._db() as db:
        assert [
            r[0] for r in db.execute("SELECT checked FROM issue_ballot_revisits")
        ] == [1]
    assert index.take_discovery_job() is None
    assert cpt_status(store)["pending_discovery_documents"] == 0
    assert export_cpt(store) == final


async def test_every_claim_in_a_large_chunk_is_submitted_to_discovery(tmp_path):
    gov, _ = service(tmp_path / "long-chunk.sqlite3")
    store, history = gov.store, gov.topic_history
    quotes = [f"议案{i}主张继续执行方案{i}。" for i in range(26)]
    store.enqueue(
        "meeting",
        "meeting.md",
        {"meeting-chunk-000": "".join(quotes), "meeting-chunk-001": BALLOT},
    )
    job = store.take_job()
    claims = [
        dict(subject=f"事项{i}", predicate=f"方案{i}", value=q, quote=q)
        for i, q in enumerate(quotes)
    ]
    assert store.finish(job, claims)
    await history.observe_job(job, claims, [])
    await gov._process_job(store.take_job())
    packet_ids = []

    async def record_packets(prompt, **kwargs):
        packet = json.loads(prompt.splitlines()[-1])
        packet_ids.append([c["id"] for c in packet["new_claims"]])
        return '{"assignments":[]}'

    history.complete = record_packets
    discussion = history.issues.take_discovery_job()
    assert discussion["job_id"] == job["id"]
    await history.discover_job(discussion)
    assert list(map(len, packet_ids)) == [24, 2]
    assert [cid for page in packet_ids for cid in page] == [
        c["id"] for c in store.claims_for_job(job["id"])
    ]


async def test_ballot_arriving_during_older_discussion_lease_needs_a_fresh_pass(
    tmp_path,
):
    gov, model = service(tmp_path / "leased-discussion.sqlite3")
    model.skip_initial_ballot = True
    store, history = gov.store, gov.topic_history
    store.enqueue("0542", "0542.md", {"0542-chunk-000": PRO + CON}, expected_chunks=2)
    await gov._process_job(store.take_job())
    old_discussion = history.issues.take_discovery_job()
    store.enqueue("0542", "0542.md", {"0542-chunk-001": BALLOT}, expected_chunks=2)
    await gov._process_job(store.take_job())
    late_ballot = history.issues.take_discovery_job()
    await history.process_discovery(late_ballot)
    history.issues.settle_discovery_job(old_discussion, "done")
    assert cpt_status(store)["pending_discovery_documents"] == 1
    new_discussion = history.issues.take_discovery_job()
    assert old_discussion["job_id"] == new_discussion["job_id"]
    assert old_discussion["token"] != new_discussion["token"]
    await history.process_discovery(new_discussion)
    await process(gov)
    (para,) = rewrites(export_cpt(store))
    assert para["text"] == "".join(NARRATION.values())
    assert history.issues.take_discovery_job() is None


def completed_unrelated_docs(store, issues, n):
    """Bulk seed the completed history, index every claim using the real indexer."""
    with store._db(write=True) as db:
        for i in range(n):
            name = f"fixture-{i:04d}"
            text = f"归档位置为独立货架{i:04d}。"
            job_id = db.execute(
                "INSERT INTO jobs(doc_id,chunk_id,file_path,text,state) VALUES(?,?,?,?,'done')",
                (name, name, name + ".md", text),
            ).lastrowid
            db.execute(
                """INSERT INTO claims(job_id,topic,subject,predicate,value,scope,quote,start_offset)
                   VALUES(?,?,?,?,?,'',?,0)""",
                (job_id, name, name, "存放位置", text, text),
            )
            db.execute(
                """INSERT INTO issue_jobs(job_id,doc_id,chunk_id,state,created_at)
                   VALUES(?,?,?,'done',0)""",
                (job_id, name, name),
            )
    while rows := issues.pending_claims():
        issues.index_claims(rows)


async def test_same_issue_after_one_thousand_independent_documents_and_reverse_order(
    tmp_path,
):
    bodies = []
    for reverse in (False, True):
        gov, model = service(tmp_path / f"late-{reverse}.sqlite3")
        source = [("0542-discussion", PRO), ("0542-ballot", BALLOT)]
        if reverse:
            source.reverse()
        for i, (doc, quote) in enumerate(source):
            gov.store.enqueue(
                doc, doc + ".md", {doc + "-chunk-000": quote}, expected_chunks=1
            )
            await process(gov)
            if i == 0:
                first = export_cpt(gov.store)
                assert [p["text"] for p in first["paragraphs"]] == [quote]
                completed_unrelated_docs(gov.store, gov.topic_history.issues, 1000)
        result = export_cpt(gov.store)
        (para,) = rewrites(result)
        assert model.decisions_seen_by_writer[-1]
        assert {s["doc_id"] for s in para["sources"]} == {doc for doc, _ in source}
        assert 0 < max(model.candidate_counts) < 20
        assert model.historical_packets
        for new_ids, candidates in model.historical_packets:
            assert not any(
                c["members"] == 1
                and c["status"] == "open"
                and c["examples"][0]["claim_id"] in new_ids
                for c in candidates
            )
        assert result["summary"]["original"] == 1000
        assert result["summary"]["pending_documents"] == 0
        assert export_cpt(gov.store) == result
        bodies.append(para["text"])
    assert bodies == [NARRATION[PRO] + NARRATION[BALLOT]] * 2
