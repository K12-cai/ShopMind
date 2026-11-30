"""Dedicated text reranking via the DashScope native HTTP API."""
import math
import os

import httpx


class TextReranker:
    def __init__(self):
        self.api_key = os.getenv('DASHSCOPE_API_KEY', '').strip()
        self.model = os.getenv('RERANK_MODEL', '').strip()
        self.url = os.getenv('RERANK_URL', 'https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank')
        self.enabled = bool(self.model and self.api_key)

    async def rank(self, query: str, documents: list[str], top_k: int) -> list[int]:
        count = min(top_k, len(documents))
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            response = await client.post(
                self.url,
                headers={'Authorization': 'Bearer ' + self.api_key},
                json={
                    'model': self.model,
                    'input': {'query': query, 'documents': documents},
                    'parameters': {'top_n': count, 'return_documents': False},
                },
            )
            response.raise_for_status()
        rows = response.json().get('output', {}).get('results')
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError('Invalid rerank result count')
        seen = set()
        for row in rows:
            index, score = row.get('index'), row.get('relevance_score')
            if type(index) is not int or not 0 <= index < len(documents) or index in seen:
                raise ValueError('Invalid rerank result index')
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError('Invalid rerank score')
            seen.add(index)
        return [row['index'] for row in sorted(rows, key=lambda row: row['relevance_score'], reverse=True)]
