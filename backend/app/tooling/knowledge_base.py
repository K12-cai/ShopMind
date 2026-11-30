"""知识库文档切分、ChromaDB 向量检索与 BM25 召回。"""
import asyncio
import hashlib
import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb

from app.tooling.rag_embedding import RAGEmbedding

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """
    基于 ChromaDB 与内存 BM25 的 RAG 知识库。

    在线配置可用时由配置的模型生成文档与查询向量，ChromaDB 负责向量存储和检索；
    同一批 Chunk 同时建立 BM25 索引，用于补充状态码、型号和精确业务词召回。
    """

    COLLECTION_NAME = "knowledge_base_rag_v4_minilm_long"
    BGE_COLLECTION_NAME = "knowledge_base_rag_v4_bge_m3_long"
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 80
    DEFAULT_CORPUS_PATH = (
        Path(__file__).resolve().parents[2]
        / "knowledge"
        / "ecommerce_knowledge_long.json"
    )

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        chroma_path: str = "./data/chroma",
        collection_name: Optional[str] = None,
        corpus_path: Optional[str] = None,
    ):
        self._embedding = RAGEmbedding()
        self._bm25_items: List[Dict[str, Any]] = []
        self._bm25_tokens: List[List[str]] = []
        self._bm25_doc_freq: Dict[str, int] = {}
        self._bm25_avg_doc_len = 0.0
        default_collection = self.COLLECTION_NAME
        if self._embedding.enabled:
            if self._embedding.provider == 'siliconflow' and self._embedding.model == 'BAAI/bge-m3':
                default_collection = self.BGE_COLLECTION_NAME
            else:
                identity = f'{self._embedding.url}|{self._embedding.model}'
                suffix = hashlib.sha256(identity.encode()).hexdigest()[:12]
                default_collection = f'knowledge_base_online_{suffix}'
        self.collection_name = collection_name or default_collection
        self._corpus_path = Path(corpus_path) if corpus_path else self.DEFAULT_CORPUS_PATH

        # 优先连接独立 ChromaDB 服务，连接失败时使用本地存储。
        self._use_server = False
        try:
            # HttpClient 默认也会初始化 ChromaDB telemetry；显式关闭避免 posthog 兼容性错误日志。
            self._client = chromadb.HttpClient(
                host=chroma_host,
                port=chroma_port,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
            self._client.heartbeat()
            self._use_server = True
            logger.info(f"知识库 ChromaDB 已连接: {chroma_host}:{chroma_port}")
        except Exception:
            logger.info(f"知识库 ChromaDB 服务不可用，使用本地模式: {chroma_path}")
            self._client = chromadb.PersistentClient(
                path=chroma_path,
                settings=chromadb.Settings(anonymized_telemetry=False),
            )

        # 在线模式显式传入向量；未配置在线模型时使用客户端默认 Embedding。
        collection_metadata = {
            "description": "ShopMind RAG 知识库",
            "embedding_model": self.embedding_status["model"],
        }
        if self._embedding.enabled:
            collection_metadata["hnsw:space"] = "cosine"
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata=collection_metadata,
        )

        # 如果知识库为空，导入默认文档
        if self._collection.count() == 0:
            self._load_default_docs()
        else:
            self._rebuild_bm25_index()

    # ── 文档管理 ──────────────────────────────────────────────────────────────

    def add_documents(self, documents: List[Dict[str, str]]) -> int:
        """
        批量导入文档到知识库。

        documents 格式: [{"title": "...", "section": "...", "content": "..."}, ...]
        section 可省略，仅用于标记来源，不参与检索。
        优先按 Markdown 标题拆成章节；单个章节过长时，再按句子切成不超过 500 字的片段，
        相邻片段默认保留 80 字重叠内容。Overlap 只发生在同一章节内部。
        """
        ids, docs, metas = [], [], []

        for doc in documents:
            title   = doc.get("title", "").strip()
            section = doc.get("section", "").strip()
            content = doc.get("content", "").strip()
            if not title or not content:
                raise ValueError("知识库文档的 title 和 content 不能为空")
            chunks = self._chunk_document(
                content,
                default_section=section,
                chunk_size=self.CHUNK_SIZE,
                chunk_overlap=self.CHUNK_OVERLAP,
            )

            for i, chunk_info in enumerate(chunks):
                chunk = chunk_info["content"]
                doc_id = hashlib.md5(f"{title}_{i}_{chunk[:50]}".encode()).hexdigest()
                ids.append(doc_id)
                docs.append(chunk)
                metas.append({
                    "title": title,
                    "section": chunk_info["section"],
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                })

        if ids:
            # ID 由文档内容稳定生成；upsert 使重复导入幂等，同时允许同 ID 内容更新。
            upsert_kwargs: Dict[str, Any] = {
                "ids": ids,
                "documents": docs,
                "metadatas": metas,
            }
            if getattr(self, "_embedding", None) is not None and self._embedding.enabled:
                upsert_kwargs["embeddings"] = self._embedding.embed(docs)
            self._collection.upsert(**upsert_kwargs)
            self._rebuild_bm25_index()
            logger.info(f"知识库写入 {len(ids)} 个文档片段")

        return len(ids)

    async def add_documents_async(self, documents: List[Dict[str, str]]) -> int:
        """异步导入文档；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.add_documents, documents)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        向量检索：根据 query 返回语义最相关的文档片段。

        在线配置可用时显式传入查询向量；否则使用 ChromaDB 默认向量模型。
        """
        query_kwargs: Dict[str, Any] = {"n_results": top_k}
        if getattr(self, "_embedding", None) is not None and self._embedding.enabled:
            query_kwargs["query_embeddings"] = self._embedding.embed([query])
        else:
            query_kwargs["query_texts"] = [query]
        results = self._collection.query(**query_kwargs)

        items = []
        if results["documents"] and results["documents"][0]:
            for chunk_id, doc, meta, dist in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                items.append({
                    "chunk_id":   chunk_id,
                    "title":      meta.get("title", ""),
                    "section":    meta.get("section", ""),
                    "content":    doc,
                    "score":      round(1.0 - dist, 4),  # ChromaDB 返回距离，转为相似度
                    "chunk_index": meta.get("chunk_index", 0),
                })

        return items

    async def search_async(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """异步检索；ChromaDB 客户端为同步实现，因此放入线程池执行。"""
        return await asyncio.to_thread(self.search, query, top_k)

    def search_bm25(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """BM25 关键词检索，重点补充状态码、型号和精确业务词召回。"""
        query_tokens = set(self._bm25_tokenize(query))
        if not query_tokens or not self._bm25_items:
            return []

        document_count = len(self._bm25_items)
        average_length = self._bm25_avg_doc_len or 1.0
        k1, b = 1.5, 0.75
        ranked: List[tuple[float, int]] = []

        for index, tokens in enumerate(self._bm25_tokens):
            frequencies = Counter(tokens)
            document_length = len(tokens) or 1
            score = 0.0
            for token in query_tokens:
                term_frequency = frequencies.get(token, 0)
                if term_frequency == 0:
                    continue
                document_frequency = self._bm25_doc_freq.get(token, 0)
                inverse_document_frequency = math.log(
                    1.0
                    + (document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = term_frequency + k1 * (
                    1.0 - b + b * document_length / average_length
                )
                score += inverse_document_frequency * (
                    term_frequency * (k1 + 1.0) / denominator
                )
            if score > 0:
                ranked.append((score, index))

        ranked.sort(key=lambda row: (-row[0], row[1]))
        results: List[Dict[str, Any]] = []
        for score, index in ranked[:top_k]:
            item = dict(self._bm25_items[index])
            item["score"] = round(score, 4)
            results.append(item)
        return results

    async def search_bm25_async(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """异步执行本地 BM25 检索，避免占用 FastAPI 事件循环。"""
        return await asyncio.to_thread(self.search_bm25, query, top_k)

    @property
    def doc_count(self) -> int:
        return self._collection.count()

    async def doc_count_async(self) -> int:
        """异步获取文档片段数量。"""
        return await asyncio.to_thread(self._collection.count)

    @property
    def embedding_status(self) -> Dict[str, Any]:
        embedding = getattr(self, "_embedding", None)
        if embedding is None:
            return {
                "provider": "chroma-default",
                "model": "all-MiniLM-L6-v2",
                "online_configured": False,
            }
        return embedding.status()

    @property
    def corpus_name(self) -> str:
        return self._corpus_path.name

    @property
    def bm25_doc_count(self) -> int:
        return len(self._bm25_items)

    def close(self) -> None:
        embedding = getattr(self, "_embedding", None)
        if embedding is not None:
            embedding.close()

    # ── MCP 工具 handler ─────────────────────────────────────────────────────

    async def search_handler(self, params: Dict[str, Any], context: Any) -> List[Dict]:
        """将异步检索适配为统一工具处理函数。"""
        query = params.get("query", "")
        top_k = params.get("top_k", 5)
        retrieval = str(params.get("retrieval", "vector")).lower()
        if retrieval == "bm25":
            return await self.search_bm25_async(query, top_k=top_k)
        if retrieval != "vector":
            raise ValueError(f"不支持的检索方式: {retrieval}")
        return await self.search_async(query, top_k=top_k)

    # ── 内部方法 ──────────────────────────────────────────────────────────────

    @staticmethod
    def _bm25_tokenize(text: str) -> List[str]:
        """
        为 BM25 生成稳定 Token。

        英文、数字和连字符编码保留完整形式并补充分段；中文使用双字片段。
        向量检索负责语义近似，BM25 主要负责精确词、状态码和商品型号。
        """
        normalized = (text or "").lower()
        tokens: List[str] = []

        for token in re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", normalized):
            tokens.append(token)
            if "-" in token or "_" in token:
                tokens.extend(part for part in re.split(r"[-_]", token) if part)

        for sequence in re.findall(r"[\u4e00-\u9fff]+", normalized):
            if len(sequence) == 1:
                tokens.append(sequence)
            else:
                tokens.extend(
                    sequence[index:index + 2]
                    for index in range(len(sequence) - 1)
                )
        return tokens

    def _rebuild_bm25_index(self) -> None:
        """从 ChromaDB 当前集合重建轻量内存 BM25 索引。"""
        getter = getattr(self._collection, "get", None)
        if not callable(getter):
            return

        payload = getter(include=["documents", "metadatas"])
        ids = payload.get("ids") or []
        documents = payload.get("documents") or []
        metadatas = payload.get("metadatas") or []

        items: List[Dict[str, Any]] = []
        tokenized: List[List[str]] = []
        document_frequency: Counter[str] = Counter()

        for chunk_id, document, metadata in zip(ids, documents, metadatas):
            metadata = metadata or {}
            item = {
                "chunk_id": str(chunk_id),
                "title": metadata.get("title", ""),
                "section": metadata.get("section", ""),
                "content": document or "",
                "score": 0.0,
                "chunk_index": metadata.get("chunk_index", 0),
            }
            tokens = self._bm25_tokenize(
                f"{item['title']} {item['section']} {item['content']}"
            )
            items.append(item)
            tokenized.append(tokens)
            document_frequency.update(set(tokens))

        average_length = (
            sum(len(tokens) for tokens in tokenized) / len(tokenized)
            if tokenized
            else 0.0
        )
        # 先完整构建局部变量，再一次替换，避免检索读到半成品索引。
        self._bm25_items = items
        self._bm25_tokens = tokenized
        self._bm25_doc_freq = dict(document_frequency)
        self._bm25_avg_doc_len = average_length
        logger.info("BM25 索引已重建: %s 个文档片段", len(items))

    def _chunk_document(
        self,
        text: str,
        default_section: str = "",
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> List[Dict[str, str]]:
        """先按 Markdown 标题拆章节，再对过长章节做带重叠的长度切分。"""
        sections: List[tuple[str, str]] = []
        current_section = default_section.strip()
        current_lines: List[str] = []

        def flush_section() -> None:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_section, body))

        for line in text.splitlines():
            heading = re.match(r"^\s*#{1,6}\s+(.+?)\s*$", line)
            if heading:
                flush_section()
                current_section = heading.group(1).strip()
                current_lines = []
            else:
                current_lines.append(line)
        flush_section()

        if not sections and text.strip():
            sections.append((default_section.strip(), text.strip()))

        chunks: List[Dict[str, str]] = []
        for section, body in sections:
            for chunk in self._chunk_text(
                body,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            ):
                chunks.append({"section": section, "content": chunk})
        return chunks

    def _chunk_text(
        self,
        text: str,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> List[str]:
        """在单个章节内按句子切片，并把前一片尾部带入后一片。"""
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")
        if len(text) <= chunk_size:
            return [text] if text.strip() else []

        units: List[str] = []
        for sent in re.split(r"(?<=[。！？!?；;])|\n+", text):
            sent = sent.strip()
            if not sent:
                continue
            units.extend(
                sent[start:start + chunk_size]
                for start in range(0, len(sent), chunk_size)
            )

        chunks: List[str] = []
        current = ""
        for unit in units:
            if len(current) + len(unit) > chunk_size:
                if current:
                    chunks.append(current)
                available_overlap = max(0, chunk_size - len(unit))
                overlap_size = min(chunk_overlap, available_overlap, len(current))
                overlap_text = current[-overlap_size:] if overlap_size else ""
                current = f"{overlap_text}{unit}"
            else:
                current = f"{current}{unit}" if current else unit

        if current:
            chunks.append(current)

        return chunks

    def _load_default_docs(self) -> None:
        """从固定语料文件导入默认电商知识库。"""
        if not self._corpus_path.exists():
            raise FileNotFoundError(f"知识库语料文件不存在: {self._corpus_path}")

        with self._corpus_path.open("r", encoding="utf-8") as file:
            default_docs = json.load(file)

        if not isinstance(default_docs, list):
            raise ValueError("知识库语料必须是 JSON 数组")

        chunk_count = self.add_documents(default_docs)
        logger.info(
            "已导入默认知识库: %s 篇文档、%s 个文档片段（collection=%s）",
            len(default_docs),
            chunk_count,
            self.collection_name,
        )
