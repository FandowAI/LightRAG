"""A case number is local to the batch, including its evidence and published prose."""

from types import SimpleNamespace

import pytest

from lightrag.conflict_governance.lifecycle import ledger_path
from lightrag.conflict_governance.store import GovernanceStore
from tests.api.routes.test_cpt_routes import HEADERS, client_for
from tests.kg.test_cpt_export import publish

pytestmark = pytest.mark.offline


def test_same_case_number_keeps_its_batch_evidence_rewrite_and_ruling(
    tmp_path, monkeypatch
):
    case_path = "/knowledge-conflicts/cases/1"
    export_path = "/knowledge-conflicts/cpt/export?layout=documents"

    def batch_client(batch, workspace, values, rewrite):
        monkeypatch.setenv("LIGHTRAG_MANAGED_BATCH_ID", batch)
        store = GovernanceStore(ledger_path(str(tmp_path), workspace))
        claim_ids = []
        for source, value in zip(("first", "second"), values, strict=True):
            quote = f"Travel allowance: {value}."
            store.enqueue(source, f"{source}.md", {f"{source}-0": quote})
            job = store.take_job()
            assert store.finish(
                job,
                [
                    {
                        "subject": "Employees",
                        "predicate": "allowance",
                        "value": value,
                        "quote": quote,
                    }
                ],
            )
            claim_ids.append(store.claims_for_job(job["id"])[0]["id"])
        publish(store, "Travel allowance", claim_ids, rewrite)
        return client_for(SimpleNamespace(store=store), workspace)

    def get(client, path):
        response = client.get(path, headers=HEADERS)
        assert response.is_success, response.text
        return response.json()

    def read_batch(client):
        case = get(client, case_path)
        topics = get(client, f"{case_path}/topics")
        documents = get(client, export_path)["documents"]
        return case, topics, documents

    raised = "The first record specifies 500 and the second specifies 650."
    lowered = "The first record specifies 650 and the second specifies 500."
    with (
        batch_client("batch-a", "ws_a", ("500", "650"), raised) as a,
        batch_client("batch-b", "ws_b", ("650", "500"), lowered) as b,
    ):
        before = read_batch(b)
        for snapshot, values, summary in [
            (read_batch(a), ("500", "650"), raised),
            (before, ("650", "500"), lowered),
        ]:
            case, topics, documents = snapshot
            assert case["status"] == "open"
            for side, source, value in zip(
                ("left", "right"), ("first", "second"), values, strict=True
            ):
                assert (
                    case[side]["doc_id"],
                    case[side]["chunk_id"],
                    case[side]["value"],
                ) == (
                    source,
                    f"{source}-0",
                    value,
                )
            assert [(row["id"], row["summary_text"]) for row in topics] == [
                (1, summary)
            ]
            assert [doc["text"] for doc in documents] == [summary]

        decision = a.post(
            f"{case_path}/decision",
            headers=HEADERS,
            json={
                "actor": "A reviewer",
                "action": "choose_right",
                "rationale": "Confirmed 650.",
            },
        )
        assert decision.is_success, decision.text
        assert get(a, case_path)["decision"]["action"] == "choose_right"
        assert read_batch(b) == before
