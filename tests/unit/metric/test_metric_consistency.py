"""All metrics must follow the same rules for edge cases, so their means are comparable."""

import pytest

from rag.metric.ndcg import NDCG
from rag.metric.precision import Precision
from rag.metric.recall import Recall
from rag.metric.reciprocalrank import ReciprocalRank

ALL_METRICS = [Recall, Precision, ReciprocalRank, NDCG]
METRIC_IDS = ["recall", "precision", "rr", "ndcg"]


@pytest.mark.parametrize("metric_class", ALL_METRICS, ids=METRIC_IDS)
class TestMetricConsistency:
    @pytest.mark.parametrize(
        ("relevance", "retrieved"),
        [
            ({}, ["D1"]),  # no judgments
            ({"D1": 0, "D2": 0}, ["D1", "D2"]),  # judged, but nothing relevant
            ({"D1": 0}, []),  # nothing relevant and nothing retrieved
        ],
        ids=["empty-judgments", "all-grades-zero", "all-zero-empty-retrieved"],
    )
    def test_no_relevant_docs_returns_none(self, metric_class, relevance, retrieved):
        assert metric_class(k=5).score(relevance, retrieved) is None

    def test_nothing_retrieved_returns_float_zero(self, metric_class):
        result = metric_class(k=5).score({"D1": 1}, [])
        assert result == 0.0
        assert isinstance(result, float)  # not int 0

    def test_perfect_single_result_scores_one_at_k1(self, metric_class):
        assert metric_class(k=1).score({"D1": 1}, ["D1"]) == pytest.approx(1.0)
