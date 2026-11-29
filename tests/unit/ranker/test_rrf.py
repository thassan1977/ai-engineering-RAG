"""Unit tests for HybridRanker (RRF) using fake rankers, so no BM25 or model is needed."""

import pytest

from rag.model.query import Query
from rag.ranker.ranker import Ranker
from rag.ranker.rrf import HybridRanker

QUERY = Query("Q", "anything")


class FakeRanker(Ranker):
    """Returns a fixed list and records every call it receives."""

    def __init__(self, results: list[str]):
        self.results = results
        self.calls: list[int] = []

    def rank(self, query: Query, top_k: int) -> list[str]:
        self.calls.append(top_k)
        return self.results[:top_k]


def hybrid(bm25: list[str], semantic: list[str], **kwargs) -> HybridRanker:
    return HybridRanker(FakeRanker(bm25), FakeRanker(semantic), **kwargs)


class TestRRFFusion:
    def test_doc_found_by_both_rankers_wins(self):
        # constant 60: B = 1/62 + 1/61, A = 1/61, C = 1/62
        assert hybrid(["A", "B"], ["B", "C"]).rank(QUERY, 3) == ["B", "A", "C"]

    def test_same_rank_in_each_list_ties_and_breaks_by_id(self):
        # A and B both score 1/61
        assert hybrid(["B"], ["A"]).rank(QUERY, 2) == ["A", "B"]

    def test_top_k_truncates_fused_list(self):
        assert hybrid(["A", "B"], ["B", "C"]).rank(QUERY, 1) == ["B"]

    def test_one_empty_ranker_keeps_the_other_order(self):
        assert hybrid(["A", "B", "C"], []).rank(QUERY, 3) == ["A", "B", "C"]

    def test_both_empty_returns_empty(self):
        assert hybrid([], []).rank(QUERY, 3) == []

    def test_weight_shifts_the_winner(self):
        # semantic ranks C first; with semantic weighted 3x, C beats A
        assert hybrid(["A", "C"], ["C", "A"], semantic_weight=3.0).rank(QUERY, 1) == ["C"]
        assert hybrid(["A", "C"], ["C", "A"], bm25_weight=3.0).rank(QUERY, 1) == ["A"]


class TestRRFCalls:
    # Guards the "semantic loop runs twice" bug: each ranker must be called and counted exactly once.
    def test_each_ranker_called_once_with_candidate_k(self):
        bm25, semantic = FakeRanker(["A"]), FakeRanker(["B"])
        HybridRanker(bm25, semantic).rank(QUERY, 5)

        assert bm25.calls == [50]  # candidate_k = max(top_k * 10, 20)
        assert semantic.calls == [50]

    def test_candidate_k_has_a_floor_of_20(self):
        bm25, semantic = FakeRanker(["A"]), FakeRanker(["B"])
        HybridRanker(bm25, semantic).rank(QUERY, 1)
        assert bm25.calls == [20]

    def test_semantic_list_is_not_counted_twice(self):
        # Correct RRF: A = 1/61 and S = 1/61 tie, so A wins by ID.
        # If the semantic loop ran twice, S would score 2/61 and come first.
        assert hybrid(["A"], ["S"]).rank(QUERY, 2) == ["A", "S"]


class TestRRFValidation:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"rrf_constant": -1}, "rrf_constant must be non-negative"),
            ({"bm25_weight": -1.0}, "weights must be non-negative"),
            ({"semantic_weight": -1.0}, "weights must be non-negative"),
        ],
        ids=["negative-constant", "negative-bm25-weight", "negative-semantic-weight"],
    )
    def test_invalid_config_raises(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            hybrid([], [], **kwargs)

    @pytest.mark.parametrize("k", [0, -1], ids=["zero-k", "negative-k"])
    def test_invalid_top_k_raises(self, k):
        with pytest.raises(ValueError, match="top_k must be positive"):
            hybrid(["A"], ["B"]).rank(QUERY, k)
