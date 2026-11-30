"""选择性移植的标准 MCP 客户端、服务端和 Agent 白名单回归。"""
import asyncio
import json
import pathlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from app.agents.agent_orchestrator import BillingAgent, GeneralAgent, Request
from app.tooling.mcp_client import MCPServerConfig, StandardMCPClient
from app.tooling.tool_manager import MCPToolManager
from app.tooling import mcp_server


def test_stdio_discovery_call_and_agent_scope():
    async def run():
        manager = MCPToolManager(api_key="test")
        config = MCPServerConfig(
            name="fixture", transport="stdio",
            allowed_tools=["read_document", "dangerous_write"],
            agents=["general", "technical"],
            command=sys.executable,
            args=[str(pathlib.Path(__file__).with_name("mcp_fixture_server.py"))],
        )
        client = StandardMCPClient(manager, [config])
        try:
            await client.start()
            assert client.summary()["servers"][0]["state"] == "connected"
            alias = "mcp_fixture_read_document"
            assert client.owns_tool(alias)
            assert not client.owns_tool("mcp_fixture_dangerous_write")
            remote = await manager.call(alias, {"query": "hello"})
            assert remote.success and remote.data["structured"]["text"] == "HELLO"
            llm = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=[
                SimpleNamespace(content=[SimpleNamespace(
                    type="tool_use", id="t1", name=alias, input={"query": "proof"})]),
                SimpleNamespace(content=[SimpleNamespace(type="text", text="读取完成")]),
            ])))
            general = GeneralAgent(llm, "test-model")
            billing = BillingAgent(llm, "test-model")
            general.set_shared_tools(client.agent_tools())
            billing.set_shared_tools(client.agent_tools())
            assert alias in general.get_tools()
            assert alias not in billing.get_tools()
            result = await general._call_llm(Request(
                message="读取资料", user_id="u", conv_id="c"))
            assert result.content == "读取完成"
            assert result.tool_traces[0]["source"] == "external_mcp"
            assert result.tool_traces[0]["mcp_server"] == "fixture"
        finally:
            await client.close()
            await manager._client.close()
    asyncio.run(run())


def test_local_mcp_http_tool_and_resource():
    async def run():
        kb = SimpleNamespace(
            search_async=AsyncMock(return_value=[{"title": "政策", "content": "退款规则"}]),
            doc_count_async=AsyncMock(return_value=8),
        )
        mcp_server.configure(kb)
        try:
            async with mcp_server.server.session_manager.run():
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=mcp_server.http_app)
                ) as http:
                    async with streamable_http_client(
                        "http://localhost/", http_client=http
                    ) as (read, write, _):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            tools = await session.list_tools()
                            assert [item.name for item in tools.tools] == [
                                "search_local_knowledge"
                            ]
                            result = await session.call_tool(
                                "search_local_knowledge", {"query": "退款", "top_k": 2})
                            assert not result.isError
                            assert result.structuredContent["results"][0]["title"] == "政策"
                            stats = await session.read_resource("shopmind://knowledge/stats")
                            assert json.loads(stats.contents[0].text)["total_chunks"] == 8
        finally:
            mcp_server.configure(None)
    asyncio.run(run())
