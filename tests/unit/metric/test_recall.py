"""Unit tests for the Recall@k metric."""

import pytest

from rag.metric.recall import Recall

# 4 relevant docs (grades 3, 2, 2, 1) and one judged non-relevant doc (grade 0).
RELEVANCE = {"D1": 3, "D2": 2, "D3": 2, "D4": 1, "D9": 0}


class TestRecall:
    @pytest.mark.parametrize(
        ("relevance", "retrieved", "k", "expected"),
        [
            (RELEVANCE, ["D1", "D2", "D3", "D4"], 4, 1.0),  # all relevant docs found
            (RELEVANCE, ["D1", "X1", "D2", "X2"], 5, 2 / 4),  # some relevant docs found
            (RELEVANCE, ["X1", "X2", "X3"], 5, 0.0),  # no relevant docs found
            (RELEVANCE, ["D1", "D2", "X1", "D3"], 3, 2 / 4),  # D3 at rank 4 is outside k=3
            (RELEVANCE, [], 5, 0.0),  # nothing retrieved
            (RELEVANCE, ["D3", "D1", "D4", "D2"], 4, 1.0),  # order does not change recall
            (RELEVANCE, ["D9"], 3, 0.0),  # grade 0 is not relevant
            (RELEVANCE, ["D4"], 3, 1 / 4),  # grade 1 counts the same as grade 3
            (RELEVANCE, ["D1", "D2"], 5, 2 / 4),  # fewer results than k: divide by relevant count
            (RELEVANCE, ["D1", "D2", "D3", "D4"], 2, 2 / 4),  # 4 relevant > k=2: max recall is 2/4
            (RELEVANCE, ("D1", "D2"), 5, 2 / 4),  # any Sequence works, not only list
        ],
        ids=[
            "all-found",
            "partial",
            "none-found",
            "outside-k",
            "empty-retrieved",
            "order-independent",
            "grade-zero-not-relevant",
            "grades-count-equally",
            "fewer-than-k",
            "more-relevant-than-k",
            "tuple-input",
        ],
    )
    def test_recall_values(self, relevance, retrieved, k, expected):
        assert Recall(k=k).score(relevance, retrieved) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("relevance", "retrieved"),
        [
            ({}, ["D1", "D2", "D3", "D4"]),  # no judgments
            ({"D9": 0}, ["D1", "X1", "D2", "X2"]),  # judgments exist, but all grades are 0
        ],
        ids=["empty-judgments", "all-grades-zero"],
    )
    def test_recall_without_relevant_docs_returns_none(self, relevance, retrieved):
        assert Recall(k=5).score(relevance, retrieved) is None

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
            Recall(k=k)
