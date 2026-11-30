import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.core.embedding_config import embedding_config
from app.core.intent_embedding import IntentEmbedding
from app.core.llm_utils import response_options
from app.tooling.reranker import TextReranker
from app.tooling.tool_manager import MCPToolManager


def test_knowledge_stats_reports_embedding_and_reranking(monkeypatch):
    from fastapi.testclient import TestClient
    from app.api import main

    kb = SimpleNamespace(
        doc_count_async=AsyncMock(return_value=2), collection_name='unit',
        corpus_name='unit.json', embedding_status={'model': 'embedding-model'},
        bm25_doc_count=2,
    )
    tool = SimpleNamespace(handler=SimpleNamespace(__self__=kb))
    manager = SimpleNamespace(
        _tools={'knowledge_search': tool},
        _reranker=SimpleNamespace(enabled=True, model='qwen3.7-text-rerank'),
        _model='chat-model', RRF_K=60, RRF_CANDIDATE_COUNT=10,
    )
    monkeypatch.setattr(main, '_tool_manager', manager)
    response = TestClient(main.app).get('/knowledge/stats')
    assert response.status_code == 200
    assert response.json()['reranking'] == {'mode': 'dedicated', 'model': 'qwen3.7-text-rerank'}


def test_qwen_embedding_configuration_and_source(monkeypatch):
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'unit-key')
    monkeypatch.setenv('INTENT_EMBEDDING_PROVIDER', 'dashscope')
    monkeypatch.setenv('RAG_EMBEDDING_PROVIDER', 'dashscope')
    config = embedding_config('RAG', 'chroma')
    assert config['model'] == 'qwen3.7-text-embedding-flash'
    assert config['batch_size'] == 10
    assert config['url'].endswith('/compatible-mode/v1/embeddings')
    provider = IntentEmbedding()
    provider._request = AsyncMock(return_value=[[1.0, 0.0]])
    _, _, source = asyncio.run(provider.vectors('test', {'a': ['template']}, lambda text: [0, 1]))
    assert source == 'dashscope/qwen3.7-text-embedding-flash'


def test_qwen_uses_bounded_non_thinking_output():
    assert response_options('qwen3.7-flash')['extra_body']['thinking']['type'] == 'disabled'
    assert response_options('other-model') == {}


def test_reranker_receives_query_aware_200_character_excerpt():
    async def run():
        manager = MCPToolManager.__new__(MCPToolManager)
        manager._reranker = SimpleNamespace(enabled=True, rank=AsyncMock(return_value=[1]))
        content = 'a' * 300 + 'LAMP-Q7 important policy' + 'b' * 300
        items = [{'content': content}, {'content': 'second'}]
        assert await manager._rerank('LAMP-Q7', items, 1) == [items[1]]
        documents = manager._reranker.rank.call_args.args[1]
        excerpt = documents[0].split('\n', 2)[2]
        assert len(excerpt) == 200
        assert 'LAMP-Q7 important policy' in excerpt
        assert excerpt != content[:200]
        assert documents[1].split('\n', 2)[2] == 'second'
        await manager._rerank('unknown identifier', items, 1)
        assert manager._reranker.rank.call_args.args[1][0].split('\n', 2)[2] == content[:200]
        manager._reranker.rank.side_effect = ValueError('invalid response')
        assert await manager._rerank('test', items, 1) == items[:1]
    asyncio.run(run())


@pytest.mark.parametrize('indices', [[1, 0], [0, 0], [3, 0]])
def test_rerank_response_indices_are_validated(monkeypatch, indices):
    async def run():
        def handler(request):
            payload = json.loads(request.content)
            assert payload['input']['documents'] == ['a', 'b']
            return httpx.Response(200, json={'output': {'results': [
                {'index': index, 'relevance_score': 1 - position * 0.1}
                for position, index in enumerate(indices)
            ]}})
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr('app.tooling.reranker.httpx.AsyncClient', lambda **kwargs: client)
        reranker = TextReranker()
        if indices == [1, 0]:
            assert await reranker.rank('q', ['a', 'b'], 2) == indices
        else:
            with pytest.raises(ValueError):
                await reranker.rank('q', ['a', 'b'], 2)
    asyncio.run(run())
