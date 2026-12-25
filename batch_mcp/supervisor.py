"""Couple the isolated MCP worker to one Linux LightRAG process, including PID reuse."""

import asyncio
import logging
import os
from pathlib import Path
import sys


def identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except ProcessLookupError:
        return None
    except FileNotFoundError:
        return None
    return None if fields[0] == "Z" else fields[19]


async def watch(pid: int, host: str, rag_port: int, port: int, ready: asyncio.Event):
    started = identity(pid)
    upstream = "127.0.0.1" if host == "0.0.0.0" else host
    hosts = os.getenv(
        "LIGHTRAG_BATCH_MCP_HOSTS",
        f"localhost:{port},127.0.0.1:{port},10.10.115.253:{port}",
    )
    while started and identity(pid) == started:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            str(Path(__file__).with_name("server.py")),
            host,
            str(port),
            f"http://{upstream}:{rag_port}",
            hosts,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env={"PATH": os.defpath},
        )
        try:
            if await asyncio.wait_for(process.stdout.readline(), 20) == b"ready\n":
                ready.set()
                while identity(pid) == started and process.returncode is None:
                    await asyncio.sleep(0.5)
        finally:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 15)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
        if identity(pid) == started:
            logging.error(
                "MCP exited (%s); restarting in 3 seconds", process.returncode
            )
            await asyncio.sleep(3)


if __name__ == "__main__":
    pid, host, rag_port, port = sys.argv[1:]
    asyncio.run(watch(int(pid), host, int(rag_port), int(port), asyncio.Event()))
