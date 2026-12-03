import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.mark.offline
def test_governed_query_has_no_raw_fallback(monkeypatch):
    with monkeypatch.context() as settings:
        settings.setattr(sys, "argv", [sys.argv[0]])
        from lightrag.api.routers import query_routes

    monkeypatch.setattr(
        query_routes, "get_combined_auth_dependency", lambda _: lambda: None
    )
    rag = SimpleNamespace(conflict_governance=None, aquery_data=AsyncMock())
    app = FastAPI()
    app.include_router(query_routes.create_query_routes(rag))
    url = "/query/governed-data"
    with TestClient(app) as client:
        assert client.post(url, json={"question": "住宿标准？"}).status_code == 503
        rag.conflict_governance = SimpleNamespace(
            retrieve=AsyncMock(return_value=[]), backfill_state="complete"
        )
        response = client.post(url, json={"question": " 住宿标准？ "})
        assert response.status_code == 200
        assert response.json()["claims"] == []
        rag.conflict_governance.retrieve.assert_awaited_once_with("住宿标准？", 10)
        assert client.post(url, json={"question": " "}).status_code == 422
        assert (
            client.post(url, json={"question": "住宿标准？", "limit": 0}).status_code
            == 422
        )
        rag.aquery_data.assert_not_awaited()
