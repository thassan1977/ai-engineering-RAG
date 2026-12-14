"""Unit tests for SemanticRanker with a fake embedder, so no model is loaded."""

import pytest

from factories import make_document
from rag.model.document import Document
from rag.model.query import Query
from rag.provider.chunk_provider import ChunkProvider
from rag.provider.storage_provider import StorageProvider
from rag.ranker.semanticranker import SemanticRanker

WORDS = ("cat", "dog", "fish")


class FakeEmbedder:
    """Vector = how many times each word appears: "cat dog" -> (1, 1, 0). Easy to check by hand."""

    def __init__(self) -> None:
        self.document_calls = 0
        self.query_calls = 0

    def _vector(self, text: str) -> tuple[float, ...]:
        tokens = text.split()
        return tuple(float(tokens.count(word)) for word in WORDS)

    def embed_document(self, text: str) -> tuple[float, ...]:
        self.document_calls += 1
        return self._vector(text)

    def embed_query(self, text: str) -> tuple[float, ...]:
        self.query_calls += 1
        return self._vector(text)


def make_ranker(documents: list[Document], embedder: FakeEmbedder | None = None) -> SemanticRanker:
    # 2 tokens per chunk, no overlap: "a b c d" -> "a b", "c d"
    return SemanticRanker(
        embedding_provider=embedder or FakeEmbedder(),
        chunk_provider=ChunkProvider(chunk_size=2, chunk_overlap=0),
        storage_provider=StorageProvider(),
        documents=documents,
    )


class TestSemanticRanking:
    def test_closest_document_ranks_first(self):
        ranker = make_ranker(
            [make_document("CAT", "cat cat"), make_document("DOG", "dog dog"), make_document("FISH", "fish fish")]
        )
        assert ranker.rank(Query("Q", "dog"), 1) == ["DOG"]

    def test_document_score_is_best_chunk_not_average(self):
        # A: chunks "dog dog" (cos 1.0), "fish fish" (0), "fish fish" (0) -> max 1.0, average 0.33
        # B: chunks "cat dog" (cos 0.71), "cat dog" (0.71)               -> max 0.71, average 0.71
        # Max wins -> A first. If the code averaged chunks, B would win.
        ranker = make_ranker(
            [
                make_document("A", "dog dog fish fish fish fish"),
                make_document("B", "cat dog cat dog"),
            ]
        )
        assert ranker.rank(Query("Q", "dog"), 2) == ["A", "B"]

    def test_top_k_truncates(self):
        ranker = make_ranker(
            [make_document("CAT", "cat cat"), make_document("DOG", "dog dog"), make_document("FISH", "fish fish")]
        )
        assert len(ranker.rank(Query("Q", "dog"), 2)) == 2

    def test_top_k_larger_than_corpus_returns_all(self):
        ranker = make_ranker([make_document("CAT", "cat cat"), make_document("DOG", "dog dog")])
        assert sorted(ranker.rank(Query("Q", "dog"), 10)) == ["CAT", "DOG"]

    def test_ties_break_by_document_id(self):
        ranker = make_ranker([make_document("B", "dog dog"), make_document("A", "dog dog")])
        assert ranker.rank(Query("Q", "dog"), 2) == ["A", "B"]

    def test_empty_corpus_returns_empty(self):
        assert make_ranker([]).rank(Query("Q", "dog"), 3) == []


class TestSemanticIndexing:
    def test_every_chunk_is_embedded_and_stored(self):
        storage = StorageProvider()
        ranker = SemanticRanker(FakeEmbedder(), ChunkProvider(2, 0), storage, [make_document("A", "cat cat dog dog")])

        stored = storage.data["A"]
        assert [chunk.text for chunk in stored] == ["cat cat", "dog dog"]

        embedded = ranker.doc_embeddings["A"]
        assert [item.chunk for item in embedded] == stored
        assert [item.embedding for item in embedded] == [(2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]

    def test_documents_are_embedded_once_not_per_query(self):
        embedder = FakeEmbedder()
        ranker = make_ranker([make_document("A", "cat cat dog dog")], embedder)  # 2 chunks
        ranker.rank(Query("Q1", "cat"), 1)
        ranker.rank(Query("Q2", "dog"), 1)

        assert embedder.document_calls == 2  # once per chunk, at construction
        assert embedder.query_calls == 2  # once per rank() call


class TestCosineSimilarity:
    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [
            ((1.0, 0.0), (1.0, 0.0), 1.0),  # same direction
            ((1.0, 0.0), (5.0, 0.0), 1.0),  # length does not matter
            ((1.0, 0.0), (0.0, 1.0), 0.0),  # orthogonal
            ((1.0, 0.0), (-1.0, 0.0), -1.0),  # opposite
            ((1.0, 1.0), (1.0, 0.0), 2**-0.5),  # 45 degrees
            ((0.0, 0.0), (1.0, 0.0), 0.0),  # zero vector -> 0, not division by zero
        ],
        ids=["identical", "scaled", "orthogonal", "opposite", "45-degrees", "zero-vector"],
    )
    def test_values(self, a, b, expected):
        assert make_ranker([]).cosine_similarity(a, b) == pytest.approx(expected)

    def test_different_lengths_raise(self):
        with pytest.raises(ValueError, match="Vectors must have the same length"):
            make_ranker([]).cosine_similarity((1.0, 0.0), (1.0, 0.0, 0.0))


class TestSemanticValidation:
    @pytest.mark.parametrize(
        "query",
        [None, Query("Q", ""), Query("Q", "   ")],
        ids=["none", "empty", "whitespace"],
    )
    def test_empty_query_raises(self, query):
        with pytest.raises(ValueError, match="query must not be empty"):
            make_ranker([make_document("A", "cat cat")]).rank(query, 1)

    @pytest.mark.parametrize("k", [0, -1], ids=["zero-k", "negative-k"])
    def test_invalid_top_k_raises(self, k):
        with pytest.raises(ValueError, match="top_k must be positive"):
            make_ranker([make_document("A", "cat cat")]).rank(Query("Q", "cat"), k)
