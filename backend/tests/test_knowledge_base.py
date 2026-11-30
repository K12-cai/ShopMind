import json
import sys
import types
from pathlib import Path


# 该单元测试只验证文档 ID 和写入语义，本机无需安装完整 ChromaDB 依赖。
if "chromadb" not in sys.modules:
    try:
        import chromadb  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["chromadb"] = types.ModuleType("chromadb")

from app.tooling.knowledge_base import KnowledgeBase


def test_repeated_document_import_is_idempotent():
    class FakeCollection:
        def __init__(self):
            self.calls = []

        def upsert(self, **kwargs):
            self.calls.append(kwargs)

    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._collection = FakeCollection()
    documents = [{
        "title": "退款政策",
        "section": "退款条件",
        "content": "7 天内可以申请退款。",
    }]

    assert kb.add_documents(documents) == 1
    assert kb.add_documents(documents) == 1
    assert len(kb._collection.calls) == 2
    assert kb._collection.calls[0]["ids"] == kb._collection.calls[1]["ids"]
    assert kb._collection.calls[0]["metadatas"][0]["section"] == "退款条件"


def test_search_returns_chunk_id_and_source_fields():
    class FakeCollection:
        def query(self, **kwargs):
            assert kwargs == {"query_texts": ["退款多久到账"], "n_results": 5}
            return {
                "ids": [["chunk-md5"]],
                "documents": [["审核通过后原路退回。"]],
                "metadatas": [[{
                    "title": "退款售后规则",
                    "section": "退款审核与到账时间",
                    "chunk_index": 0,
                }]],
                "distances": [[0.15]],
            }

    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._collection = FakeCollection()

    assert kb.search("退款多久到账") == [{
        "chunk_id": "chunk-md5",
        "title": "退款售后规则",
        "section": "退款审核与到账时间",
        "content": "审核通过后原路退回。",
        "score": 0.85,
        "chunk_index": 0,
    }]


def test_external_embedding_is_used_for_documents_and_queries():
    class FakeEmbedding:
        enabled = True

        def __init__(self):
            self.calls = []

        def embed(self, texts):
            self.calls.append(list(texts))
            return [[1.0, 0.0] for _ in texts]

    class FakeCollection:
        def __init__(self):
            self.upsert_call = None
            self.query_call = None

        def upsert(self, **kwargs):
            self.upsert_call = kwargs

        def query(self, **kwargs):
            self.query_call = kwargs
            return {
                "ids": [["chunk-md5"]],
                "documents": [["退款正文"]],
                "metadatas": [[{"title": "退款规则", "section": "到账"}]],
                "distances": [[0.1]],
            }

    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._embedding = FakeEmbedding()
    kb._collection = FakeCollection()

    kb.add_documents([{
        "title": "退款规则",
        "section": "到账",
        "content": "退款通常在5至7个工作日内到账。",
    }])
    kb.search("退款多久能到账", top_k=3)

    assert kb._collection.upsert_call["embeddings"] == [[1.0, 0.0]]
    assert kb._collection.query_call == {
        "query_embeddings": [[1.0, 0.0]],
        "n_results": 3,
    }
    assert kb._embedding.calls == [
        ["退款通常在5至7个工作日内到账。"],
        ["退款多久能到账"],
    ]


def test_bm25_prefers_exact_business_code():
    class FakeCollection:
        def get(self, **kwargs):
            assert kwargs == {"include": ["documents", "metadatas"]}
            return {
                "ids": ["payment-code", "general-refund", "logistics"],
                "documents": [
                    "错误码PAY-CAP-31表示分期额度被临时占用。",
                    "退款通常在五到七个工作日内到账。",
                    "标准配送通常三到五个工作日送达。",
                ],
                "metadatas": [
                    {"title": "支付手册", "section": "分期占额", "chunk_index": 0},
                    {"title": "退款规则", "section": "到账", "chunk_index": 0},
                    {"title": "物流规则", "section": "时效", "chunk_index": 0},
                ],
            }

    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._collection = FakeCollection()
    kb._bm25_items = []
    kb._bm25_tokens = []
    kb._bm25_doc_freq = {}
    kb._bm25_avg_doc_len = 0.0
    kb._rebuild_bm25_index()

    results = kb.search_bm25("PAY-CAP-31额度为什么被占用", top_k=3)

    assert results[0]["chunk_id"] == "payment-code"
    assert results[0]["score"] > 0
    assert kb.bm25_doc_count == 3


def test_legacy_document_without_section_is_supported():
    class FakeCollection:
        def __init__(self):
            self.call = None

        def upsert(self, **kwargs):
            self.call = kwargs

    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._collection = FakeCollection()

    kb.add_documents([{"title": "旧文档", "content": "旧格式仍然可以导入。"}])
    assert kb._collection.call["metadatas"][0]["section"] == ""


def test_markdown_sections_are_preserved_in_metadata():
    class FakeCollection:
        def __init__(self):
            self.call = None

        def upsert(self, **kwargs):
            self.call = kwargs

    kb = KnowledgeBase.__new__(KnowledgeBase)
    kb._collection = FakeCollection()
    count = kb.add_documents([{
        "title": "示例规则",
        "content": "## 第一章\n第一章正文。\n\n## 第二章\n第二章正文。",
    }])

    assert count == 2
    assert kb._collection.call["documents"] == ["第一章正文。", "第二章正文。"]
    assert [meta["section"] for meta in kb._collection.call["metadatas"]] == [
        "第一章",
        "第二章",
    ]


def test_overlong_section_is_split_without_crossing_section_boundary():
    kb = KnowledgeBase.__new__(KnowledgeBase)
    chunks = kb._chunk_document(
        "## 第一章\n第一句。第二句。第三句。\n## 第二章\n第四句。",
        chunk_size=9,
        chunk_overlap=0,
    )

    assert chunks == [
        {"section": "第一章", "content": "第一句。第二句。"},
        {"section": "第一章", "content": "第三句。"},
        {"section": "第二章", "content": "第四句。"},
    ]


def test_overlap_repeats_only_the_previous_chunk_tail_within_same_section():
    kb = KnowledgeBase.__new__(KnowledgeBase)
    chunks = kb._chunk_document(
        "## 第一章\n甲甲甲。乙乙乙。丙丙丙。\n## 第二章\n丁丁丁。",
        chunk_size=8,
        chunk_overlap=4,
    )

    assert chunks == [
        {"section": "第一章", "content": "甲甲甲。乙乙乙。"},
        {"section": "第一章", "content": "乙乙乙。丙丙丙。"},
        {"section": "第二章", "content": "丁丁丁。"},
    ]
    assert chunks[0]["content"][-4:] == chunks[1]["content"][:4]
    assert "丙丙丙。" not in chunks[2]["content"]
    assert all(len(chunk["content"]) <= 8 for chunk in chunks)


def test_default_corpus_contains_6_documents_and_18_structured_chunks():
    corpus_path = (
        Path(__file__).resolve().parents[1]
        / "knowledge"
        / "ecommerce_knowledge.json"
    )
    documents = json.loads(corpus_path.read_text(encoding="utf-8"))

    assert len(documents) == 6
    assert all(doc["title"].strip() for doc in documents)
    assert all(doc["content"].strip() for doc in documents)
    assert sum(doc["content"].count("## ") for doc in documents) == 18

    kb = KnowledgeBase.__new__(KnowledgeBase)
    chunks = [
        chunk
        for doc in documents
        for chunk in kb._chunk_document(doc["content"], chunk_size=500)
    ]
    assert len(chunks) == 18
    assert all(chunk["section"] for chunk in chunks)
    assert all("## " not in chunk["content"] for chunk in chunks)


def test_long_corpus_contains_expected_documents_sections_and_overlap_chunks():
    corpus_path = (
        Path(__file__).resolve().parents[1]
        / "knowledge"
        / "ecommerce_knowledge_long.json"
    )
    documents = json.loads(corpus_path.read_text(encoding="utf-8"))

    assert len(documents) == 13
    assert all(doc["title"].strip() for doc in documents)
    assert all(doc["content"].strip() for doc in documents)
    assert sum(doc["content"].count("## ") for doc in documents) == 25

    kb = KnowledgeBase.__new__(KnowledgeBase)
    chunks = [
        {"title": doc["title"], **chunk}
        for doc in documents
        for chunk in kb._chunk_document(
            doc["content"],
            chunk_size=500,
            chunk_overlap=80,
        )
    ]
    assert len(chunks) == 28
    assert all(chunk["section"] for chunk in chunks)
    assert all(chunk["content"].strip() for chunk in chunks)
    assert all(len(chunk["content"]) <= 500 for chunk in chunks)

    index_chunks = [
        chunk for chunk in chunks
        if chunk["title"] == "业务标识、状态码与材料索引"
    ]
    assert len(index_chunks) == 4
    assert all(
        previous["content"][-80:] == current["content"][:80]
        for previous, current in zip(index_chunks, index_chunks[1:])
    )
