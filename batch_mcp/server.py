"""Stateless MCP server for the authenticated batch gateway."""

import base64
import binascii
import asyncio
import sys
from typing import Annotated, Any, Literal
from uuid import uuid4

import httpx
import uvicorn
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from starlette.datastructures import Headers
from starlette.responses import Response

Name = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
]
Mode = Literal["mix", "hybrid", "local", "global", "naive", "graph"]


def create_app(base_url, hosts, transport=None):
    """Forward only the current caller's credentials to a fixed local gateway."""
    server = FastMCP(
        "LightRAG batches",
        stateless_http=True,
        json_response=True,
        max_request_body_size=22 << 20,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=hosts,
            allowed_origins=[],
        ),
    )

    def client(headers):
        return httpx.AsyncClient(
            transport=transport,
            base_url=base_url,
            trust_env=False,
            headers={
                k: headers[k] for k in ("authorization", "x-api-key") if k in headers
            },
            timeout=httpx.Timeout(600, connect=5),
        )

    async def request(ctx: Context, method, path, **kwargs):
        try:
            async with client(ctx.request_context.request.headers) as http:
                response = await http.request(method, path, **kwargs)
        except httpx.HTTPError:
            raise ValueError(
                "LightRAG unavailable; check batch state before retrying"
            ) from None
        if not response.is_success:
            raise ValueError(f"LightRAG {method} {path}: HTTP {response.status_code}")
        return response.json()

    @server.tool()
    async def list_batches(ctx: Context) -> dict[str, Any]:
        """List visible batches. Use the id from items as batch_id for other tools."""
        return await request(ctx, "GET", "/data-batches")

    @server.tool()
    async def create_batch(
        ctx: Context, name: str, request_id: Name | None = None
    ) -> dict[str, Any]:
        """Create a batch with deployment defaults. Reuse request_id for safe retries."""
        return await request(
            ctx,
            "POST",
            "/data-batches",
            json={"name": name, "request_id": request_id or uuid4().hex},
        )

    @server.tool()
    async def upload_document(
        ctx: Context, batch_id: Name, filename: str, content_base64: str
    ) -> dict[str, Any]:
        """Upload one document using its basename and standard Base64 file content.
        The batch gateway's request size limit applies. A track_id means accepted,
        not indexed. Wait for indexing before querying.
        """
        if (
            not filename.strip()
            or filename in {".", ".."}
            or any(c in filename for c in "/\\:\0\r\n")
        ):
            raise ValueError("Expected a filename without a directory")
        try:
            content = base64.b64decode(content_base64, validate=True)
        except (ValueError, binascii.Error):
            raise ValueError("Invalid base64 document") from None
        if not 0 < len(content) <= 16 << 20:
            raise ValueError("Expected a non-empty document up to 16 MiB")
        return await request(
            ctx,
            "POST",
            f"/data-batches/{batch_id}/api/documents/upload",
            files={"file": (filename, content)},
        )

    async def retrieve(ctx, batch_id, path, query, mode, top_k, chunk_top_k):
        body = {"query": query, "mode": mode, "stream": False}
        if top_k is not None:
            body["top_k"] = top_k
        if chunk_top_k is not None:
            body["chunk_top_k"] = chunk_top_k
        return await request(
            ctx, "POST", f"/data-batches/{batch_id}/api/{path}", json=body
        )

    @server.tool()
    async def query(
        ctx: Context,
        batch_id: Name,
        query: str,
        mode: Mode = "mix",
        top_k: int | None = None,
        chunk_top_k: int | None = None,
    ) -> dict[str, Any]:
        """Generate a non-streaming answer with references from the selected batch."""
        return await retrieve(ctx, batch_id, "query", query, mode, top_k, chunk_top_k)

    @server.tool()
    async def query_data(
        ctx: Context,
        batch_id: Name,
        query: str,
        mode: Mode = "mix",
        top_k: int | None = None,
        chunk_top_k: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve entities, relations, chunks and metadata without generating an answer."""
        return await retrieve(
            ctx, batch_id, "query/data", query, mode, top_k, chunk_top_k
        )

    mcp_app = server.streamable_http_app()

    async def authenticated(scope, receive, send):
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            if "origin" in headers:
                return await Response(status_code=403)(scope, receive, send)
            if not (headers.get("authorization") or headers.get("x-api-key")):
                return await Response(status_code=401)(scope, receive, send)
            try:
                async with client(headers) as http:
                    check = await http.get("/data-batches", timeout=10)
            except httpx.HTTPError:
                return await Response(status_code=503)(scope, receive, send)
            if check.status_code != 200:
                status = check.status_code if check.status_code in (401, 403) else 503
                return await Response(status_code=status)(scope, receive, send)
        await mcp_app(scope, receive, send)

    return authenticated


class ManagedServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            print("ready", flush=True)


async def main():
    bind, port, upstream, hosts = sys.argv[1:]
    app = create_app(upstream, hosts.split(","))
    server = ManagedServer(
        uvicorn.Config(
            app,
            host=bind,
            port=int(port),
            access_log=False,
            timeout_graceful_shutdown=10,
        )
    )
    # Only the parent owns the write end. EOF also covers a killed parent.
    loop = asyncio.get_running_loop()

    def parent_gone():
        loop.remove_reader(sys.stdin)
        server.should_exit = True

    loop.add_reader(sys.stdin, parent_gone)
    await server.serve()


if __name__ == "__main__":
    asyncio.run(main())
