"""Unit tests for the Reciprocal Rank@k metric."""

import pytest

from rag.metric.reciprocalrank import ReciprocalRank

# 4 relevant docs (grades 3, 2, 2, 1) and one judged non-relevant doc (grade 0).
RELEVANCE = {"D1": 3, "D2": 2, "D3": 2, "D4": 1, "D9": 0}


class TestReciprocalRank:
    @pytest.mark.parametrize(
        ("relevance", "retrieved", "k", "expected"),
        [
            (RELEVANCE, ["D1", "D2", "D3"], 3, 1.0),  # first doc is correct position
            (RELEVANCE, ["X1", "D1", "D2", "D3"], 4, 1 / 2),  # first relevant position 2
            (RELEVANCE, ["X1", "X2", "D3"], 3, 1 / 3),  # first relevant in position 3
            (RELEVANCE, ["X1", "X2", "X3", "D3"], 3, 0.0),  # relevant out of k
            (RELEVANCE, ["X1", "X2", "X3"], 3, 0.0),  # no-relevant-retrieved
            (RELEVANCE, [], 5, 0.0),  # empty retrieved
            (RELEVANCE, ["X1", "D1", "D2", "D3"], 4, 1 / 2),  # most relevant position 2
            (RELEVANCE, ["D9", "X1", "D2"], 3, 1 / 3),  # grade 0 is not relevant
            (RELEVANCE, ["X1", "D2", "D1"], 3, 1 / 2),  # D1 more relevant than D2 but D2 appears first
        ],
        ids=[
            "happy-path-first-doc",
            "position-2-relevant",
            "position-3-relevant",
            "relevant-out-k",
            "no-relevant-retrieved",
            "empty-retrieved",
            "most-relevant-position-2",
            "grade-zero-not-relevant",
            "first-relevant-position-2",
        ],
    )
    def test_reciprocal_rank_values(self, relevance, retrieved, k, expected):
        assert ReciprocalRank(k=k).score(relevance, retrieved) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("relevance", "retrieved"),
        [
            ({}, ["D1", "D2", "D3", "D4"]),  # no judgments
            ({"D9": 0}, ["D1", "X1", "D2", "X2"]),  # judgments exist, but all grades are 0
        ],
        ids=["empty-judgments", "all-grades-zero"],
    )
    def test_reciprocal_rank_without_relevant_docs_returns_none(self, relevance, retrieved):
        assert ReciprocalRank(k=5).score(relevance, retrieved) is None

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
            ReciprocalRank(k=k)
