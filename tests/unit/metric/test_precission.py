"""Unit tests for the Precision@k metric."""

import pytest

from rag.metric.precision import Precision

# 4 relevant docs (grades 3, 2, 1) and one judged non-relevant doc (grade 0).
RELEVANCE = {"D1": 3, "D2": 2, "D3": 1, "D9": 0}


class TestPrecision:
    @pytest.mark.parametrize(
        ("relevance", "retrieved", "k", "expected"),
        [
            (RELEVANCE, ["D1", "D2", "D3"], 3, 1.0),  # ideal order, k=3
            (RELEVANCE, ["D3", "D2", "D1"], 3, 1),  # swapped: order do no matter
            (RELEVANCE, ["X1", "X2", "D1"], 3, 1 / 3),  # one relevant doc in three retrieved
            (RELEVANCE, ["X1", "X2", "X3"], 3, 0.0),  # no relevant docs found
            (RELEVANCE, ["D3", "X1", "D1", "D2"], 1, 1.0),  # k=1, D1 first relevant
            (RELEVANCE, ["X1", "D2", "D3", "D4"], 2, 1 / 2),  # k=2, D2 in second position
            (RELEVANCE, [], 5, 0.0),  # nothing retrieved
            (RELEVANCE, ["D9"], 3, 0.0),  # grade 0 is relevant
            (RELEVANCE, ("D1", "D2", "D3"), 3, 1.0),  # any Sequence works, not only list
        ],
        ids=[
            "ideal-order",
            "swapped-order",
            "one-relevant",
            "no-relevant",
            "k1-first-relevant",
            "k2-second-relevant",
            "non-retrieved",
            "grade-0",
            "all-relevant",
        ],
    )
    def test_precision_values(self, relevance, retrieved, k, expected):
        assert Precision(k=k).score(relevance, retrieved) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("relevance", "retrieved"),
        [
            ({}, ["D1", "D2", "D3", "D4"]),  # no judgments
        ],
        ids=["empty-judgments"],
    )
    def test_precision_without_relevant_docs_returns_none(self, relevance, retrieved):
        assert Precision(k=5).score(relevance, retrieved) is None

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
            Precision(k=k)
