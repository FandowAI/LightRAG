"""Concrete-issue index: seeding, decisive evidence, excluded scope, leases, backfill."""

import pytest

from lightrag.conflict_governance.issue_index import IssueIndex
from lightrag.conflict_governance.store import GovernanceStore

pytestmark = pytest.mark.offline


def add(store, doc, chunk, text, subject, predicate, value):
    store.enqueue(doc, doc + ".md", {chunk: text})
    job = store.take_job()
    assert store.finish(
        job,
        [{"subject": subject, "predicate": predicate, "value": value, "quote": text}],
    )
    return job, store.claims_for_job(job["id"])[0]


def issue_of(store, claim_id):
    with store._db() as db:
        return db.execute(
            "SELECT issue_id FROM issue_members WHERE claim_id=?", (claim_id,)
        ).fetchone()[0]


def test_model_cannot_merge_explicit_department_pilot_into_company_rule(tmp_path):
    store = GovernanceStore(tmp_path / "scope.sqlite")
    index = IssueIndex(store)
    for scope, value in [("全体员工", "公司安排"), ("销售一部；本期", "员工自选")]:
        text = f"{scope}的激励期限由{value}。"
        store.enqueue(text, "会议.md", {text: text})
        store.finish(
            store.take_job(),
            [
                dict(
                    subject="激励期限",
                    predicate="决定权",
                    value=value,
                    quote=text,
                    scope=scope,
                )
            ],
        )
    a, b = index.pending_claims()
    index.index_claims([a, b])
    target = issue_of(store, a["id"])
    index.apply_discovery([{"claim_ids": [b["id"]], "issue_id": target}])
    assert issue_of(store, b["id"]) != target
    assert index.membership_reviews(10, 0)[0]["claim"]["id"] == b["id"]


def test_single_pilot_sentence_with_two_facts_stays_original(tmp_path):
    store = GovernanceStore(tmp_path / "one.sqlite")
    index = IssueIndex(store)
    quotes = ["销售一部试点领券", "由前台登记人数"]
    text = "，".join(quotes) + "。"
    store.enqueue("a", "a.md", {"a0": text})
    store.finish(
        store.take_job(),
        [dict(subject="领券试点", predicate="执行", value=q, quote=q) for q in quotes],
    )
    a, b = index.pending_claims()
    index.index_claims([a, b])
    target = issue_of(store, a["id"])
    index.apply_discovery(
        [{"claim_ids": [a["id"], b["id"]], "issue_id": target, "role": "decision"}]
    )
    assert index.promotion_view(target)["ready"] is False


def members(store, issue_id):
    with store._db() as db:
        return [
            r[0]
            for r in db.execute(
                "SELECT claim_id FROM issue_members WHERE issue_id=? ORDER BY claim_id",
                (issue_id,),
            )
        ]


def test_each_claim_seeds_its_own_candidate_instead_of_one_group_per_subject(tmp_path):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    index = IssueIndex(store)
    _, a = add(store, "a", "a-0", "员工可自选激励期限。", "员工", "激励期限", "自选")
    _, b = add(store, "b", "b-0", "员工应统一激励期限。", "员工", "激励期限", "统一")
    index.index_claims([a, b])
    assert issue_of(store, a["id"]) != issue_of(store, b["id"])
    assert index.stats()["candidates"] == {"open": 2}
    index.index_claims([a, b])
    assert index.stats()["indexed_claims"] == 2


def test_decisive_vote_in_adjacent_chunk_is_found_and_verified(tmp_path):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    index = IssueIndex(store)
    store.enqueue(
        "m",
        "m.md",
        {
            "m-0": "会议讨论刊物名称，有人提议叫奋进。",
            "m-1": "表决结果：全票通过，刊物定名奋进。",
        },
    )
    first, second = store.take_job(), store.take_job()
    store.finish(
        first,
        [
            {
                "subject": "刊物",
                "predicate": "名称",
                "value": "奋进",
                "quote": "有人提议叫奋进。",
            }
        ],
    )
    store.finish(
        second,
        [
            {
                "subject": "表决",
                "predicate": "结果",
                "value": "全票通过",
                "quote": "全票通过，刊物定名奋进。",
            }
        ],
    )
    rows = index.pending_claims()
    index.index_claims(rows)
    proposal, vote = rows[0]["id"], rows[1]["id"]
    decision = {
        "claim_ids": [proposal],
        "issue_id": None,
        "title": "刊物叫什么名字",
        "kind": "",
        "role": "proposal",
        "reason": "",
        "decisive": [
            {"chunk_id": "m-1", "quote": "全票通过，刊物定名奋进。"},
            {"chunk_id": "m-1", "quote": "从未出现的表决记录"},
        ],
    }
    (target,) = index.apply_discovery([decision])
    assert members(store, target) == [proposal, vote]
    assert index.member_roles([vote])[vote] == "decision"
    assert index.promotion_view(target)["ready"] is True
    with store._db() as db:
        assert db.execute("SELECT count(*) FROM issue_evidence").fetchone()[0] == 1


def test_cluster_with_a_reviewer_excluded_claim_is_not_merged_into_a_published_topic(
    tmp_path,
):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    index = IssueIndex(store)
    _, a = add(store, "a", "a-0", "员工可自选激励期限。", "员工", "激励期限", "自选")
    _, b = add(store, "b", "b-0", "销售部试点长奖短奖。", "销售部", "试点", "长奖短奖")
    index.index_claims([a, b])
    issue_a, issue_b = issue_of(store, a["id"]), issue_of(store, b["id"])
    topic = store.create_topic("激励期限由谁选")
    with store._db(write=True) as db:
        db.execute(
            "INSERT INTO history_members(topic_id,claim_id,selected,anchor) VALUES(?,?,0,0)",
            (topic["id"], b["id"]),
        )
    index.mark_promoted(issue_a, topic["id"])
    index.apply_discovery(
        [
            {
                "claim_ids": [b["id"]],
                "issue_id": issue_a,
                "role": "assertion",
                "reason": "",
                "decisive": [],
            }
        ]
    )
    assert members(store, issue_a) == [a["id"]]
    assert issue_of(store, b["id"]) == issue_b


def test_expired_lease_is_retaken_and_a_stale_token_cannot_settle(tmp_path):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    index = IssueIndex(store)
    job, _ = add(store, "a", "a-0", "员工可自选激励期限。", "员工", "激励期限", "自选")
    index.observe_job(
        job["id"], "a", "a-0", store.claims_for_job(job["id"]), {}, [], None
    )
    first = index.take_discovery_job()
    assert first and index.take_discovery_job() is None
    with store._db(write=True) as db:
        db.execute("UPDATE issue_jobs SET deadline=1")
    second = index.take_discovery_job()
    assert second["token"] != first["token"]
    index.settle_discovery_job(first, "done")
    assert index.discovery_counts() == {"running": 1}
    index.settle_discovery_job(second, "done")
    assert index.discovery_counts() == {"done": 1}


def test_backfill_indexes_old_claims_and_queues_their_jobs_once(tmp_path):
    store = GovernanceStore(tmp_path / "w.sqlite3")
    index = IssueIndex(store)
    add(store, "a", "a-0", "员工可自选激励期限。", "员工", "激励期限", "自选")
    add(store, "b", "b-0", "员工应统一激励期限。", "员工", "激励期限", "统一")
    rows = index.pending_claims()
    assert len(rows) == 2
    index.index_claims(rows)
    assert index.pending_claims() == []
    assert index.queue_unobserved_jobs() == 2
    assert index.queue_unobserved_jobs() == 0


def test_vector_neighbor_rank_survives_dense_irrelevant_chunks(tmp_path):
    store = GovernanceStore(tmp_path / "ranked.sqlite3")
    index = IssueIndex(store)
    # The lexicographically first chunk has enough unrelated issues to fill the budget.
    store.enqueue(
        "noise", "noise.md", {"aaa": " ".join(f"noise{i}" for i in range(12))}
    )
    job = store.take_job()
    store.finish(
        job,
        [
            dict(
                subject=f"noise{i}",
                predicate="filler",
                value=f"noise{i}",
                quote=f"noise{i}",
            )
            for i in range(12)
        ],
    )
    _, truth = add(
        store,
        "old",
        "zzz",
        "Term length set centrally",
        "board",
        "authority",
        "centrally",
    )
    _, query = add(
        store, "new", "current", "发放长奖短奖由职工自选", "激励", "选择权", "自选"
    )
    index.index_claims(index.pending_claims())
    assert index.recall([query])["other"] == []
    candidates = index.recall([query], ["zzz", "aaa"], limit=2)["other"]
    assert len(candidates) == 2
    assert candidates[0]["id"] == issue_of(store, truth["id"])


def test_long_first_claims_leave_recall_budget_for_later_subjects(tmp_path):
    store = GovernanceStore(tmp_path / "terms.sqlite3")
    index = IssueIndex(store)
    _, truth = add(
        store, "old", "seed", "policy on stipend", "stipend", "scale", "daily"
    )
    rows = []
    for prefix in ("aaa", "bbb"):
        text = " ".join(f"{prefix}{i}" for i in range(80))
        _, row = add(store, prefix, prefix, text, prefix, prefix, text)
        rows.append(row)
    _, later = add(
        store, "last", "target", "stipend abolished", "stipend", "funding", "abolished"
    )
    rows.append(later)
    index.index_claims(index.pending_claims())
    recalled = index.recall(rows)
    assert recalled["truncated"]
    assert issue_of(store, truth["id"]) in {c["id"] for c in recalled["other"]}
