"""Regression tests for the optional knowledge-conflict HTTP surface."""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

with patch.object(sys, "argv", [sys.argv[0]]):
    from lightrag.api.routers.knowledge_conflict_routes import (
        create_knowledge_conflict_routes,
    )

pytestmark = pytest.mark.offline

_HEADERS = {"X-API-Key": "test-key"}
_DECISION = {
    "action": "merge",
    "rationale": "Both sources describe the same current policy.",
    "actor": "declared-reviewer",
    "merged_text": "The merged policy statement.",
}


class _Store:
    def __init__(self):
        self.calls = []
        self.error = None

    def _call(self, name, result, **kwargs):
        self.calls.append((name, kwargs))
        if self.error is not None:
            raise self.error
        return result

    def status(self):
        return self._call(
            "status", {"enabled": True, "open_cases": 2}, no_arguments=True
        )

    def cases(self, status, limit, offset):
        return self._call(
            "cases",
            {"cases": [{"case_id": "case-1"}], "limit": limit, "offset": offset},
            status=status,
            limit=limit,
            offset=offset,
        )

    def get_case(self, case_id):
        return self._call(
            "get_case",
            {"case_id": case_id, "status": "open"},
            case_id=case_id,
        )

    def resolve(self, case_id, action, rationale, actor, merged_text):
        return self._call(
            "resolve",
            {"case_id": case_id, "status": action, "actor": actor},
            case_id=case_id,
            action=action,
            rationale=rationale,
            actor=actor,
            merged_text=merged_text,
        )

    def effective_claims(self, limit, offset):
        return self._call(
            "effective_claims",
            {"claims": [{"claim_id": "claim-1"}], "limit": limit, "offset": offset},
            limit=limit,
            offset=offset,
        )

    def retry_failed(self):
        return self._call("retry_failed", {"retried": 3}, no_arguments=True)

    def withdrawal_reviews(self, limit, offset):
        return self._call(
            "withdrawal_reviews",
            [{"id": 7, "claim": {"value": "former policy"}}],
            limit=limit,
            offset=offset,
        )

    def confirm_survivor(self, review_id, actor, rationale):
        return self._call(
            "confirm_survivor",
            {"id": review_id, "actor": actor, "rationale": rationale},
            review_id=review_id,
            actor=actor,
            rationale=rationale,
        )


def _client(store=None, api_key="test-key"):
    service = None if store is None else SimpleNamespace(store=store)
    app = FastAPI()
    app.include_router(
        create_knowledge_conflict_routes(
            SimpleNamespace(conflict_governance=service), api_key=api_key
        )
    )
    return TestClient(app)


def _read_calls(store):
    return [call for call in store.calls if call[0] != "status"]


def test_debate_is_authenticated_and_separate_from_decisions():
    store = _Store()
    service = SimpleNamespace(
        store=store,
        request_debate=AsyncMock(return_value={"status": "running", "result": None}),
        get_debate=AsyncMock(side_effect=KeyError(7)),
    )
    app = FastAPI()
    app.include_router(
        create_knowledge_conflict_routes(
            SimpleNamespace(conflict_governance=service), api_key="test-key"
        )
    )
    client = TestClient(app)
    url = "/knowledge-conflicts/cases/7/debate"
    assert client.post(url).status_code in {401, 403}
    assert client.post(url, headers=_HEADERS).json()["status"] == "running"
    assert client.get(url, headers=_HEADERS).status_code == 404
    service.request_debate.assert_awaited_once_with(7)
    assert not store.calls


def test_status_returns_the_store_projection():
    store = _Store()
    response = _client(store).get("/knowledge-conflicts/status", headers=_HEADERS)

    assert response.status_code == 200
    assert response.json() == {"enabled": True, "open_cases": 2}
    assert store.calls == [("status", {"no_arguments": True})]


def test_case_list_forwards_filter_and_pagination():
    store = _Store()
    response = _client(store).get(
        "/knowledge-conflicts/cases",
        params={"status": "open", "limit": 25, "offset": 50},
        headers=_HEADERS,
    )

    assert response.status_code == 200
    assert store.calls[-1] == (
        "cases",
        {"status": "open", "limit": 25, "offset": 50},
    )


def test_case_list_uses_default_pagination_without_a_filter():
    store = _Store()
    response = _client(store).get("/knowledge-conflicts/cases", headers=_HEADERS)

    assert response.status_code == 200
    assert store.calls[-1] == (
        "cases",
        {"status": None, "limit": 50, "offset": 0},
    )


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 201}, {"offset": -1}])
@pytest.mark.parametrize("endpoint", ["cases", "effective-claims"])
def test_pagination_is_bounded_before_store_access(endpoint, params):
    store = _Store()
    response = _client(store).get(
        f"/knowledge-conflicts/{endpoint}", params=params, headers=_HEADERS
    )

    assert response.status_code == 422
    assert _read_calls(store) == []


def test_case_detail_forwards_the_path_id():
    store = _Store()
    response = _client(store).get(
        "/knowledge-conflicts/cases/case-42", headers=_HEADERS
    )

    assert response.status_code == 200
    assert response.json()["case_id"] == "case-42"
    assert store.calls[-1] == ("get_case", {"case_id": "case-42"})


def test_decision_forwards_all_actions_and_declared_actor_not_auth_identity():
    store = _Store()
    response = _client(store).post(
        "/knowledge-conflicts/cases/case-42/decision",
        headers=_HEADERS,
        json=_DECISION,
    )

    assert response.status_code == 200
    assert response.json()["actor"] == "declared-reviewer"
    assert store.calls[-1] == (
        "resolve",
        {
            "case_id": "case-42",
            "action": "merge",
            "rationale": _DECISION["rationale"],
            "actor": "declared-reviewer",
            "merged_text": _DECISION["merged_text"],
        },
    )
    assert store.calls[-1][1]["actor"] != _HEADERS["X-API-Key"]


@pytest.mark.parametrize(
    "action", ["choose_left", "choose_right", "keep_both", "merge", "defer"]
)
def test_every_supported_decision_action_reaches_the_store(action):
    store = _Store()
    body = {**_DECISION, "action": action, "merged_text": None}

    response = _client(store).post(
        "/knowledge-conflicts/cases/case-42/decision",
        headers=_HEADERS,
        json=body,
    )

    assert response.status_code == 200
    assert store.calls[-1][1]["action"] == action


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"action": "discard", "rationale": "reason", "actor": "reviewer"},
        {"action": "defer", "rationale": " ", "actor": "reviewer"},
        {"action": "defer", "rationale": "reason", "actor": ""},
    ],
)
def test_invalid_decisions_do_not_reach_the_store(body):
    store = _Store()
    response = _client(store).post(
        "/knowledge-conflicts/cases/case-42/decision",
        headers=_HEADERS,
        json=body,
    )

    assert response.status_code == 422
    assert _read_calls(store) == []


def test_effective_claims_forwards_pagination():
    store = _Store()
    response = _client(store).get(
        "/knowledge-conflicts/effective-claims",
        params={"limit": 10, "offset": 20},
        headers=_HEADERS,
    )

    assert response.status_code == 200
    assert store.calls[-1] == ("effective_claims", {"limit": 10, "offset": 20})


def test_retry_invokes_the_store_and_returns_its_result():
    store = _Store()
    response = _client(store).post("/knowledge-conflicts/retry", headers=_HEADERS)

    assert response.status_code == 200
    assert response.json() == {"retried": 3}
    assert store.calls[-1] == ("retry_failed", {"no_arguments": True})


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("GET", "/knowledge-conflicts/status", None),
        ("GET", "/knowledge-conflicts/cases", None),
        ("GET", "/knowledge-conflicts/cases/case-1", None),
        ("POST", "/knowledge-conflicts/cases/case-1/decision", _DECISION),
        ("GET", "/knowledge-conflicts/effective-claims", None),
        ("POST", "/knowledge-conflicts/retry", None),
        ("GET", "/knowledge-conflicts/withdrawal-reviews", None),
        (
            "POST",
            "/knowledge-conflicts/withdrawal-reviews/7/confirm",
            {"actor": "reviewer", "rationale": "Verified replacement source"},
        ),
    ],
)
def test_disabled_governance_is_a_controlled_service_response(method, path, body):
    client = _client(store=None)

    response = client.request(method, path, headers=_HEADERS, json=body)

    assert response.status_code == 503
    assert response.json()["detail"] == "Knowledge conflict governance is disabled."


def test_missing_case_is_a_not_found_response():
    store = _Store()
    store.error = KeyError("case-42")

    response = _client(store).get(
        "/knowledge-conflicts/cases/case-42", headers=_HEADERS
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Knowledge conflict case not found."


def test_store_validation_failure_is_a_controlled_bad_request():
    store = _Store()
    store.error = ValueError("A merge requires merged text.")

    response = _client(store).post(
        "/knowledge-conflicts/cases/case-42/decision",
        headers=_HEADERS,
        json=_DECISION,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "A merge requires merged text."


def test_none_from_a_point_lookup_is_a_not_found_response():
    store = _Store()
    store.get_case = lambda case_id: None

    response = _client(store).get(
        "/knowledge-conflicts/cases/case-42", headers=_HEADERS
    )

    assert response.status_code == 404


def test_unexpected_store_failure_is_not_exposed():
    store = _Store()
    store.error = RuntimeError("database password and SQL must stay private")

    response = _client(store).get("/knowledge-conflicts/cases", headers=_HEADERS)

    assert response.status_code == 500
    assert "database" not in response.text
    assert "password" not in response.text
    assert response.json()["detail"].startswith("Internal server error (error_id: ")


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("GET", "/knowledge-conflicts/status", None),
        ("GET", "/knowledge-conflicts/cases", None),
        ("GET", "/knowledge-conflicts/cases/case-1", None),
        ("POST", "/knowledge-conflicts/cases/case-1/decision", _DECISION),
        ("GET", "/knowledge-conflicts/effective-claims", None),
        ("POST", "/knowledge-conflicts/retry", None),
        ("GET", "/knowledge-conflicts/withdrawal-reviews", None),
        (
            "POST",
            "/knowledge-conflicts/withdrawal-reviews/7/confirm",
            {"actor": "reviewer", "rationale": "Verified replacement source"},
        ),
    ],
)
def test_every_endpoint_requires_authentication(method, path, body):
    store = _Store()

    response = _client(store).request(method, path, json=body)

    # The shared dependency selects 401 or 403 based on server configuration.
    assert response.status_code in (401, 403)
    assert store.calls == []


@pytest.mark.parametrize(
    "method_name,args,kwargs",
    [
        ("status", (), {}),
        ("cases", (), {"status": None, "limit": 50, "offset": 0}),
        ("get_case", ("case-1",), {}),
        ("effective_claims", (), {"limit": 50, "offset": 0}),
        ("retry_failed", (), {}),
        ("withdrawal_reviews", (50, 0), {}),
        (
            "confirm_survivor",
            (7,),
            {
                "request": __import__(
                    "lightrag.api.routers.knowledge_conflict_routes",
                    fromlist=["WithdrawalConfirmation"],
                ).WithdrawalConfirmation(
                    actor="reviewer", rationale="Verified replacement source"
                )
            },
        ),
    ],
)
@pytest.mark.asyncio
async def test_every_synchronous_store_call_is_offloaded(method_name, args, kwargs):
    store = _Store()
    threads = []

    async def fake_to_thread(func, *args, **kwargs):
        threads.append(func.__name__)
        return func(*args, **kwargs)

    router = create_knowledge_conflict_routes(
        SimpleNamespace(conflict_governance=SimpleNamespace(store=store))
    )
    route = next(
        route
        for route in router.routes
        if route.name
        == (
            "get_case"
            if method_name == "get_case"
            else "effective_claims"
            if method_name == "effective_claims"
            else "retry_failed"
            if method_name == "retry_failed"
            else method_name
        )
    )
    with patch(
        "lightrag.api.routers.knowledge_conflict_routes.asyncio.to_thread",
        fake_to_thread,
    ):
        await route.endpoint(*args, **kwargs)

    assert threads == [method_name]


def test_rag_may_omit_the_optional_governance_attribute():
    app = FastAPI()
    app.include_router(create_knowledge_conflict_routes(SimpleNamespace()))

    response = TestClient(app).get("/knowledge-conflicts/status")

    assert response.status_code == 503


def test_withdrawal_review_extension_forwards_pagination_and_declared_actor():
    store = _Store()
    client = _client(store)

    listing = client.get(
        "/knowledge-conflicts/withdrawal-reviews",
        params={"limit": 5, "offset": 10},
        headers=_HEADERS,
    )
    confirmation = client.post(
        "/knowledge-conflicts/withdrawal-reviews/7/confirm",
        headers=_HEADERS,
        json={"actor": "reviewer", "rationale": "Verified replacement source"},
    )

    assert listing.status_code == 200
    assert confirmation.status_code == 200
    assert store.calls[-2] == ("withdrawal_reviews", {"limit": 5, "offset": 10})
    assert store.calls[-1] == (
        "confirm_survivor",
        {
            "review_id": 7,
            "actor": "reviewer",
            "rationale": "Verified replacement source",
        },
    )


def test_status_includes_service_backfill_state_when_available():
    store = _Store()
    app = FastAPI()
    app.include_router(
        create_knowledge_conflict_routes(
            SimpleNamespace(
                conflict_governance=SimpleNamespace(
                    store=store, backfill_state="complete"
                )
            )
        )
    )

    response = TestClient(app).get("/knowledge-conflicts/status")

    assert response.status_code == 200
    assert response.json()["backfill"] == "complete"


def test_real_governance_store_round_trip(tmp_path):
    """Exercise real store signatures, return shapes, and thread dispatch."""
    from lightrag.conflict_governance.store import GovernanceStore

    store = GovernanceStore(tmp_path / "governance.sqlite3")

    def add_claim(doc_id, value):
        quote = f"Employees receive a {value} allowance."
        store.enqueue(doc_id, f"{doc_id}.md", {f"{doc_id}-chunk": quote})
        assert store.finish(
            store.take_job(),
            [
                {
                    "subject": "Employees",
                    "predicate": "allowance",
                    "value": value,
                    "scope": "",
                    "quote": quote,
                }
            ],
        )

    add_claim("left", "500")
    add_claim("right", "650")
    app = FastAPI()
    app.include_router(
        create_knowledge_conflict_routes(
            SimpleNamespace(
                conflict_governance=SimpleNamespace(
                    store=store, backfill_state="complete"
                )
            ),
            api_key="test-key",
        )
    )
    client = TestClient(app)

    status = client.get("/knowledge-conflicts/status", headers=_HEADERS)
    cases = client.get(
        "/knowledge-conflicts/cases",
        params={"status": "open", "limit": 10, "offset": 0},
        headers=_HEADERS,
    )
    assert status.status_code == cases.status_code == 200
    assert status.json()["backfill"] == "complete"
    assert len(cases.json()) == 1
    case_id = cases.json()[0]["id"]

    detail = client.get(f"/knowledge-conflicts/cases/{case_id}", headers=_HEADERS)
    decision = client.post(
        f"/knowledge-conflicts/cases/{case_id}/decision",
        headers=_HEADERS,
        json=_DECISION,
    )
    effective = client.get(
        "/knowledge-conflicts/effective-claims",
        params={"limit": 10, "offset": 0},
        headers=_HEADERS,
    )
    retry = client.post("/knowledge-conflicts/retry", headers=_HEADERS)

    assert detail.status_code == 200
    assert detail.json()["id"] == case_id
    assert decision.status_code == 200, decision.text
    assert decision.json()["decision"]["actor"] == "declared-reviewer"
    assert effective.status_code == 200
    assert [claim["value"] for claim in effective.json()] == [_DECISION["merged_text"]]
    assert retry.status_code == 200
    assert retry.json() == 0
