import asyncio
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock


if "anthropic" not in sys.modules:
    try:
        import anthropic  # noqa: F401
    except ModuleNotFoundError:
        anthropic_stub = types.ModuleType("anthropic")
        anthropic_stub.AsyncAnthropic = object
        sys.modules["anthropic"] = anthropic_stub

from app.tooling.tool_manager import MCPToolManager, ToolResult


def test_rewrite_query_keeps_original_and_limits_rewrites():
    async def run():
        create = AsyncMock(return_value=SimpleNamespace(
            content=[SimpleNamespace(
                type="text",
                text='["改写一", "改写一", "改写二", "多余改写"]',
            )],
        ))
        manager = MCPToolManager.__new__(MCPToolManager)
        manager._client = SimpleNamespace(messages=SimpleNamespace(create=create))
        manager._model = "test-model"

        queries = await manager.rewrite_query("原始问题", n=2)

        assert queries == ["原始问题", "改写一", "改写二"]

    asyncio.run(run())


def test_search_with_rewrite_fuses_vector_and_bm25_lists_by_chunk_id():
    async def run():
        manager = MCPToolManager.__new__(MCPToolManager)
        manager.rewrite_query = AsyncMock(return_value=["原始问题", "改写问题"])
        manager.call = AsyncMock(side_effect=[
            ToolResult(
                success=True,
                tool_name="knowledge_search",
                data=[
                    {"chunk_id": "same", "content": "相同片段", "score": 0.9},
                    {"chunk_id": "other", "content": "另一个片段", "score": 0.7},
                ],
            ),
            ToolResult(
                success=True,
                tool_name="knowledge_search",
                data=[
                    {"chunk_id": "exact", "content": "精确编码片段", "score": 8.0},
                    {"chunk_id": "same", "content": "相同片段", "score": 4.0},
                ],
            ),
            ToolResult(
                success=True,
                tool_name="knowledge_search",
                data=[
                    {"chunk_id": "same", "content": "相同片段", "score": 0.6},
                ],
            ),
            ToolResult(
                success=True,
                tool_name="knowledge_search",
                data=[
                    {"chunk_id": "exact", "content": "精确编码片段", "score": 7.0},
                ],
            ),
        ])
        captured = []

        async def fake_rerank(query, items, top_k):
            captured.extend(items)
            return items[:top_k]

        manager._rerank = fake_rerank
        result = await manager.search_with_rewrite(
            "knowledge_search",
            "原始问题",
            top_k=5,
        )

        assert result.success
        manager.rewrite_query.assert_awaited_once_with("原始问题", n=2)
        assert [item["chunk_id"] for item in captured] == ["same", "exact", "other"]
        assert captured[0]["retrieval_sources"] == ["bm25", "vector"]
        assert captured[1]["retrieval_sources"] == ["bm25"]
        assert manager.call.await_count == 4
        assert [
            call.args[1]["retrieval"]
            for call in manager.call.await_args_list
        ] == ["vector", "bm25", "vector", "bm25"]

    asyncio.run(run())


def test_rrf_fuses_all_lists_once_and_uses_rank_not_raw_score():
    lists = [
        [
            {"chunk_id": "a", "score": 0.99, "_retrieval_source": "vector"},
            {"chunk_id": "b", "score": 0.80, "_retrieval_source": "vector"},
        ],
        [
            {"chunk_id": "b", "score": 100.0, "_retrieval_source": "bm25"},
            {"chunk_id": "a", "score": 1.0, "_retrieval_source": "bm25"},
        ],
        [
            {"chunk_id": "b", "score": 0.10, "_retrieval_source": "vector"},
        ],
    ]

    fused = MCPToolManager._rrf_fuse(lists, limit=2, rrf_k=60)

    assert [item["chunk_id"] for item in fused] == ["b", "a"]
    assert fused[0]["retrieval_sources"] == ["bm25", "vector"]
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]


def test_rerank_prompt_uses_content_prefix_without_internal_fields():
    async def run():
        create = AsyncMock(return_value=SimpleNamespace(
            content=[SimpleNamespace(type="text", text='["0", "0", 99]')],
        ))
        manager = MCPToolManager.__new__(MCPToolManager)
        manager._client = SimpleNamespace(messages=SimpleNamespace(create=create))
        manager._model = "test-model"
        items = [
            {
                "chunk_id": "secret-chunk-id",
                "title": "退款规则",
                "section": "到账时间",
                "content": "甲" * 200 + "不该出现",
                "score": 0.8765,
            },
            {
                "chunk_id": "second-id",
                "title": "物流规则",
                "section": "配送时效",
                "content": "标准配送需要三到五个工作日",
                "score": 0.5,
            },
            {
                "chunk_id": "third-id",
                "title": "账户规则",
                "section": "密码重置",
                "content": "可以通过绑定手机号重置密码",
                "score": 0.4,
            },
        ]

        reranked = await manager._rerank("退款多久到账", items, top_k=2)
        prompt = create.await_args.kwargs["messages"][0]["content"]

        assert [item["chunk_id"] for item in reranked] == ["secret-chunk-id", "second-id"]
        assert "退款规则" in prompt
        assert "到账时间" in prompt
        assert "甲" * 200 in prompt
        assert "不该出现" not in prompt
        assert "secret-chunk-id" not in prompt
        assert "0.8765" not in prompt

    asyncio.run(run())


def test_rerank_prompt_centers_excerpt_on_exact_code():
    async def run():
        create = AsyncMock(return_value=SimpleNamespace(
            content=[SimpleNamespace(type="text", text="[0]")],
        ))
        manager = MCPToolManager.__new__(MCPToolManager)
        manager._client = SimpleNamespace(messages=SimpleNamespace(create=create))
        manager._model = "test-model"
        marker = "PAY-CAP-31表示分期额度被临时占用"
        content = "无关前文" * 80 + marker + "后续处理" * 80
        items = [
            {
                "chunk_id": "code-index",
                "title": "状态码索引",
                "section": "支付编码",
                "content": content,
            },
            {
                "chunk_id": "other",
                "title": "其他",
                "section": "其他",
                "content": "其他内容",
            },
        ]

        await manager._rerank("PAY-CAP-31是什么意思", items, top_k=1)
        prompt = create.await_args.kwargs["messages"][0]["content"]

        assert marker in prompt
        assert "无关前文" * 30 not in prompt
        assert "code-index" not in prompt

    asyncio.run(run())
