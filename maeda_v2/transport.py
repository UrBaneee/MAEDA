"""One MCP tool call, one attempt. Retrying is the caller's decision, never the
transport's (handoff 4.7: `clean_data` with transport retry off; appendix JJ.1
line 12).
"""
from __future__ import annotations

import asyncio
import json


class TransportError(Exception):
    """No usable reply: the request may or may not have run."""


class ToolCallError(Exception):
    """The tool raised; `text` is what the server sent."""

    def __init__(self, text: str):
        super().__init__(text)
        self.text = text


class McpTransport:
    """Streamable HTTP at `url`, or a server started over stdio from `command`."""

    def __init__(self, url: str | None = None, *, command: list[str] | None = None,
                 env: dict | None = None, cwd: str | None = None, errlog=None):
        if (url is None) == (command is None):
            raise ValueError("give exactly one of url and command")
        self.url, self.command, self.env, self.cwd = url, command, env, cwd
        self.errlog = errlog

    def call(self, tool: str, arguments: dict, timeout_s: float) -> dict:
        try:
            result = asyncio.run(asyncio.wait_for(self._call(tool, arguments, timeout_s),
                                                  timeout_s))
        except Exception as exc:  # noqa: BLE001 - whatever it was, the outcome is unknown
            raise TransportError(f"{type(exc).__name__}: {exc}"[:300]) from exc
        if result.isError:
            raise ToolCallError(result.content[0].text if result.content else "")
        if result.structuredContent is not None:
            return result.structuredContent
        for block in result.content:
            if getattr(block, "type", None) == "text":
                try:
                    return json.loads(block.text)
                except ValueError:
                    break
        raise TransportError("the reply is not an object")

    async def _call(self, tool: str, arguments: dict, timeout_s: float):
        from mcp import ClientSession

        if self.url:
            import httpx
            from mcp.client.streamable_http import streamable_http_client

            async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as http, \
                    streamable_http_client(self.url.rstrip("/") + "/mcp",
                                           http_client=http) as (read, write, _), \
                    ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool(tool, arguments)
        import sys

        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        server = StdioServerParameters(command=self.command[0], args=self.command[1:],
                                       env=self.env, cwd=self.cwd)
        async with stdio_client(server, errlog=self.errlog or sys.__stderr__) as (read, write), \
                ClientSession(read, write) as session:
            await session.initialize()
            return await session.call_tool(tool, arguments)
