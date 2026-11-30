"""RAG 专用 Embedding 客户端，确保文档与查询始终处于同一向量空间。"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Sequence

import httpx
from app.core.embedding_config import embedding_config


class RAGEmbedding:
    """使用配置的在线向量模型，未配置时使用 Chroma 默认向量。"""

    DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
    DEFAULT_MODEL = "BAAI/bge-m3"

    def __init__(self) -> None:
        config = embedding_config('RAG', 'chroma')
        self.provider = config['provider']
        self.api_key = config['api_key']
        self.enabled = config['enabled']
        self.model = config['model']
        self.url = config['url']
        self.batch_size = max(
            1,
            min(config['batch_size'], int(os.getenv("RAG_EMBEDDING_BATCH_SIZE", str(config['batch_size'])))),
        )
        timeout_s = float(os.getenv("RAG_EMBEDDING_TIMEOUT_S", "30"))
        self._client = (
            httpx.Client(timeout=timeout_s, follow_redirects=False)
            if self.enabled
            else None
        )

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        """批量生成并校验归一化向量；失败时不切换向量模型。"""
        clean_texts = [str(text).strip() for text in texts]
        if not clean_texts or any(not text for text in clean_texts):
            raise ValueError("Embedding 输入不能为空")
        if not self.enabled or self._client is None:
            raise RuntimeError("RAG 在线 Embedding 未启用")

        vectors: List[List[float]] = []
        for start in range(0, len(clean_texts), self.batch_size):
            batch = clean_texts[start:start + self.batch_size]
            vectors.extend(self._request(batch))
        return vectors

    def _request(self, texts: Sequence[str]) -> List[List[float]]:
        assert self._client is not None
        try:
            response = self._client.post(
                self.url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "input": list(texts),
                    "encoding_format": "float",
                },
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as ex:
            raise RuntimeError(
                f"RAG Embedding 服务返回 HTTP {ex.response.status_code}"
            ) from None
        except httpx.HTTPError as ex:
            raise RuntimeError(
                f"RAG Embedding 请求失败: {type(ex).__name__}"
            ) from None

        rows = response.json().get("data")
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise ValueError("RAG Embedding 返回数量不正确")

        result: List[Any] = [None] * len(texts)
        dimension = None
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("RAG Embedding 返回行格式错误")
            index = row.get("index")
            vector = row.get("embedding")
            if (
                type(index) is not int
                or not 0 <= index < len(texts)
                or result[index] is not None
            ):
                raise ValueError("RAG Embedding 返回索引错误")
            if (
                not isinstance(vector, list)
                or not vector
                or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in vector
                )
            ):
                raise ValueError("RAG Embedding 返回向量错误")

            dimension = dimension or len(vector)
            norm = math.sqrt(sum(value * value for value in vector))
            if len(vector) != dimension or not math.isfinite(norm) or norm == 0:
                raise ValueError("RAG Embedding 向量维度或范数错误")
            result[index] = [float(value) / norm for value in vector]

        return result

    def status(self) -> Dict[str, Any]:
        if self.enabled:
            return {
                "provider": self.provider,
                "model": self.model,
                "online_configured": True,
            }
        return {
            "provider": "chroma-default",
            "model": "all-MiniLM-L6-v2",
            "online_configured": False,
        }

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
