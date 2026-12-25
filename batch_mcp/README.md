# LightRAG 批次 MCP

入口：`http://10.10.115.253:9629/mcp`（Streamable HTTP，无状态）。只允许可信内网后端接入。HTTP 明文传输，跨网络使用时请通过安全隧道。不要把凭据写入工具参数、前端、日志或 Git。

## 启动与停止

在 LightRAG 仓库根目录执行 `./scripts/start_source_9621.sh`。同一脚本会启动批次管理服务和独立的 MCP 进程。若同一目录的 LightRAG 已在监听，脚本只补启动 MCP，重复运行不会创建多个实例。`./scripts/restart_lightrag.sh` 也使用这个入口，重启前确认没有任务在运行。

Linux 部署需要 `uv`、`lsof` 和 `flock`。首次启动自动按 `batch_mcp/uv.lock` 创建独立环境，不改变主服务依赖。MCP 跟随 9621 主进程退出，工作进程意外退出时会自动重启。日志与主服务共用 `LIGHTRAG_LOG_FILE`。默认端口 `9629`，可通过 `LIGHTRAG_BATCH_MCP_PORT` 更改。默认允许 Host 为本机 `127.0.0.1`、`localhost` 或 `10.10.115.253` 加所选端口。其他内网地址使用 `LIGHTRAG_BATCH_MCP_HOSTS` 指定逗号分隔的 `host:port` 列表。

## TrainHub 调用

调用方每次请求携带 LightRAG 的 `X-API-Key` 或 `Authorization: Bearer …`，不要传 TrainHub 的 UAC 令牌。每次调用沿用当前 LightRAG 凭据的权限。共用管理员 API Key 时，TrainHub 必须自行限制用户允许操作的批次。后端调用不要传浏览器的 `Origin`。使用 MCP 客户端完成 `initialize` 后通过 `tools/list` 获取以下五个工具：

| 工具 | 参数 | 结果 |
| --- | --- | --- |
| `create_batch` | `name`、可选 `request_id` | 新批次记录；重试应复用同一请求编号 |
| `list_batches` | 无 | `items` 中为当前身份可见的批次，使用 `id` 而非名称 |
| `upload_document` | `batch_id`、`filename`、`content_base64` | 指定批次的上传结果，包括受理后的 `track_id` |
| `query` | `batch_id`、`query` | 回答、引用及接口返回的其他字段 |
| `query_data` | `batch_id`、`query` | `status`、`message`、`data` 和 `metadata` |

两个查询均可传 `mode`（默认 `mix`，另有 `hybrid`、`local`、`global`、`naive`、`graph`）、`top_k`、`chunk_top_k`。读取 `structuredContent`，先检查 `isError`。批次不存在、未授权或配置冲突时不会改查其他批次。

上传使用原文件名及文件字节的标准 Base64，不带 `data:` 前缀。由客户端读取并编码，禁止服务器路径。MCP 单文件上限 16 MiB，实际还受批次网关的请求体限制（默认 1 MiB 含 multipart 开销）及文档类型限制。上传受理不等于完成索引；可在 LightRAG 页面查看进度，或用同一身份访问 `GET /data-batches/{batch_id}/api/documents/track_status/{track_id}`。请求超时后先核对批次与文件状态，避免重复写入。

```python
import asyncio
import os

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def main():
    headers = {"X-API-Key": os.environ["LIGHTRAG_API_KEY"]}
    async with httpx.AsyncClient(headers=headers, trust_env=False, timeout=600) as http:
        async with streamable_http_client(
            "http://10.10.115.253:9629/mcp", http_client=http
        ) as (reader, writer, _):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                result = await session.call_tool("list_batches", {})
                if result.isError:
                    raise RuntimeError("LightRAG batch list failed")
                print(len(result.structuredContent["items"]))


asyncio.run(main())
```

在 `batch_mcp` 目录运行 `uv run --locked python -m pytest -q`，使用隔离的模拟批次 API，测试不会写入生产知识库。
