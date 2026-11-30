import math

from app.tooling.rag_embedding import RAGEmbedding


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return {"data": self._data}


class FakeClient:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def post(self, url, headers, json):
        self.calls.append({"url": url, "headers": headers, "json": json})
        return FakeResponse(self.rows)


def make_embedding(rows):
    embedding = RAGEmbedding.__new__(RAGEmbedding)
    embedding.enabled = True
    embedding.api_key = "test-key"
    embedding.model = "BAAI/bge-m3"
    embedding.url = "https://example.test/v1/embeddings"
    embedding.batch_size = 32
    embedding._client = FakeClient(rows)
    return embedding


def test_embedding_response_is_reordered_and_normalized():
    embedding = make_embedding([
        {"index": 1, "embedding": [0.0, 4.0]},
        {"index": 0, "embedding": [3.0, 0.0]},
    ])

    vectors = embedding.embed(["第一条", "第二条"])

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert embedding._client.calls[0]["json"] == {
        "model": "BAAI/bge-m3",
        "input": ["第一条", "第二条"],
        "encoding_format": "float",
    }
    assert all(math.isclose(sum(x * x for x in vector), 1.0) for vector in vectors)


def test_embedding_rejects_zero_vector():
    embedding = make_embedding([{"index": 0, "embedding": [0.0, 0.0]}])

    try:
        embedding.embed(["测试"])
    except ValueError as ex:
        assert "维度或范数" in str(ex)
    else:
        raise AssertionError("零向量应被拒绝")
