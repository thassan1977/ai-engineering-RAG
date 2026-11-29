"""Unit tests for the NDCG@k metric."""

import pytest

from rag.metric.ndcg import NDCG

# 4 relevant docs (grades 3, 2, 1) and one judged non-relevant doc (grade 0).
RELEVANCE = {"D1": 3, "D2": 2, "D3": 1, "D9": 0}


class TestNDCG:
    @pytest.mark.parametrize(
        ("relevance", "retrieved", "k", "expected"),
        [
            (RELEVANCE, ["D1", "D2", "D3"], 3, 1.0),  # ideal order, k=3
            (RELEVANCE, ["D2", "D1"], 2, 0.8339912323981488),  # swapped top two
            (RELEVANCE, ["D3", "D2", "D1"], 3, 0.6806060567602009),  # reversed order
            (RELEVANCE, ["D1"], 5, 0.7452525342261976),  # fewer than k
            (RELEVANCE, ["D1", "D2", "D3", "D4"], 1, 1.0),  # k=1, D1 first relevant
            (RELEVANCE, ["X1", "D2", "D3", "D4"], 2, 0.2128453970090281),  # k=2, D2 in second position
            (RELEVANCE, ["X1", "X2", "X3"], 3, 0.0),  # no relevant docs found
            (RELEVANCE, [], 5, 0.0),  # nothing retrieved
            (RELEVANCE, ["D9"], 3, 0.0),  # grade 0 is not relevant
            ({"D9": 0}, ["D1", "X1", "D2", "X2"], 2, 0.0),  # judgments exist, but all grades are 0
            (RELEVANCE, ("D1", "D2", "D3"), 3, 1.0),  # any Sequence works, not only list
        ],
        ids=[
            "ideal-order",
            "swapped-top-two",
            "reversed-order",
            "fewer-than-k",
            "k1-first-relevant",
            "k2-second-relevant",
            "no-relevant",
            "non-retrieved",
            "grade-0",
            "all-relevant",
            "all-grades-zero",
        ],
    )
    def test_ndcg_values(self, relevance, retrieved, k, expected):
        assert NDCG(k=k).score(relevance, retrieved) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("relevance", "retrieved"),
        [
            ({}, ["D1", "D2", "D3", "D4"]),  # no judgments
        ],
        ids=["empty-judgments"],
    )
    def test_ndcg_without_relevant_docs_returns_none(self, relevance, retrieved):
        assert NDCG(k=5).score(relevance, retrieved) is None

    @pytest.mark.parametrize(
        ("k", "error"),
        [
            (0, ValueError),
            (-1, ValueError),
            (2.5, TypeError),
            ("3", TypeError),
            (True, TypeError),
        ],
        ids=["zero-k", "negative-k", "float-k", "string-k", "bool-k"],
    )
    def test_invalid_k_raises(self, k, error):
        with pytest.raises(error, match="k must be"):
            NDCG(k=k)
