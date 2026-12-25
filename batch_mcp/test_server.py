"""Exercise Streamable HTTP with an isolated batch API and no model or storage."""

import asyncio
import subprocess
import sys

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.testclient import TestClient


def test_mcp_stops_with_rag():
    from supervisor import watch

    async def exercise():
        rag = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
        )
        try:
            ready = asyncio.Event()
            task = asyncio.create_task(watch(rag.pid, "127.0.0.1", 9621, 0, ready))
            await asyncio.wait_for(ready.wait(), 10)
            assert not task.done()
            rag.stdin.close()
            await asyncio.wait_for(task, 10)
        finally:
            rag.kill()
            rag.wait()

    asyncio.run(exercise())


def test_reject_browser_origins_and_untrusted_hosts(client):
    client.headers["Origin"] = "https://other.invalid"
    assert rpc(client, "tools/list").status_code == 403
    del client.headers["Origin"]
    client.headers["Host"] = "other.invalid"
    assert rpc(client, "tools/list").status_code == 421


@pytest.fixture
def client():
    from server import create_app

    app = FastAPI()

    async def principal(request: Request):
        if request.headers.get("X-API-Key") != "test":
            raise HTTPException(401)
        return "api-key"

    @app.get("/data-batches")
    async def batches(request: Request):
        await principal(request)
        return {"items": [{"id": "batch-one"}]}

    @app.post("/data-batches")
    async def create(request: Request):
        return await request.json()

    @app.post("/data-batches/{batch}/api/documents/upload")
    async def upload(batch: str, file: UploadFile):
        return {
            "batch": batch,
            "filename": file.filename,
            "size": len(await file.read()),
        }

    @app.post("/data-batches/{batch}/api/{path:path}")
    async def query(batch: str, path: str, request: Request):
        await principal(request)
        if batch == "private":
            raise HTTPException(403, "not for this caller")
        return {"batch": batch, "path": path, "body": await request.json()}

    gateway = create_app(
        "http://127.0.0.1:9621", ["localhost:9629"], httpx.ASGITransport(app=app)
    )
    with TestClient(gateway, base_url="http://localhost:9629") as http:
        http.headers.update(
            {"accept": "application/json, text/event-stream", "X-API-Key": "test"}
        )
        yield http


def rpc(client, method, **params):
    return client.post(
        "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    )


def call(client, tool, **arguments):
    return rpc(client, "tools/call", name=tool, arguments=arguments).json()["result"]


def test_authenticated_tool_discovery(client):
    tools = rpc(client, "tools/list").json()["result"]["tools"]
    assert {t["name"] for t in tools} == {
        "create_batch",
        "list_batches",
        "upload_document",
        "query",
        "query_data",
    }
    del client.headers["X-API-Key"]
    assert rpc(client, "tools/list").status_code == 401
    client.headers["X-API-Key"] = "invalid"
    assert rpc(client, "tools/list").status_code == 401


def test_batch_management(client):
    assert call(client, "list_batches")["structuredContent"]["items"] == [
        {"id": "batch-one"}
    ]
    result = call(client, "create_batch", name="知识库", request_id="request-1")
    assert result["structuredContent"] == {"name": "知识库", "request_id": "request-1"}


def test_upload_content_not_server_paths(client):
    args = dict(batch_id="batch-one", filename="资料.md", content_base64="YWJj")
    assert call(client, "upload_document", **args)["structuredContent"] == {
        "batch": "batch-one",
        "filename": "资料.md",
        "size": 3,
    }
    for change in (
        {"filename": "../x"},
        {"content_base64": "?"},
        {"batch_id": "../other"},
    ):
        assert call(client, "upload_document", **(args | change))["isError"]


@pytest.mark.parametrize(
    "tool,path", [("query", "query"), ("query_data", "query/data")]
)
def test_queries_stay_in_selected_batch(client, tool, path):
    args = dict(batch_id="batch-two", query="研发流程", mode="hybrid", top_k=4)
    result = call(client, tool, **args)["structuredContent"]
    assert (result["batch"], result["path"]) == ("batch-two", path)
    assert result["body"]["query"] == "研发流程"
    assert result["body"]["top_k"] == 4
    assert result["body"]["mode"] == "hybrid"
    assert call(client, tool, **(args | {"batch_id": "private"}))["isError"]
