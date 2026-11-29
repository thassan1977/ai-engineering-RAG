"""Unit tests for HybridRanker (RRF) using fake rankers, so no BM25 or model is needed."""

import pytest

from rag.metric.recall import Recall
from rag.model.query import Query
from rag.ranker.ranker import Ranker
from rag.ranker.rrf import HybridRanker
from rag.utils.evaluate import Evaluator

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


"""Unit tests for Evaluator: evaluate, compare_reports, check_regression."""


def report(per_query: dict, metric: str = "Recall", k: int = 5) -> dict:
    """Build a minimal report by hand, so compare tests don't depend on evaluate()."""
    return {"metric": metric, "k": k, "per_query": per_query}


def comparison(per_query_delta: dict) -> dict:
    values = list(per_query_delta.values())
    return {"mean_delta": sum(values) / len(values) if values else None, "per_query_delta": per_query_delta}


class TestEvaluate:
    QRELS = {
        "Q1": {"D1": 1, "D2": 1},  # 2 relevant
        "Q2": {"D3": 1},  # relevant, but missing from runs
        "Q3": {},  # no judgments -> excluded
    }
    RUNS = {"Q1": ["D1", "X1"], "Q3": ["D1"]}

    def test_per_query_scores(self):
        result = Evaluator.evaluate(self.QRELS, self.RUNS, Recall(k=2))
        assert result["per_query"] == {"Q1": 0.5, "Q2": 0.0, "Q3": None}

    def test_mean_ignores_excluded_queries(self):
        result = Evaluator.evaluate(self.QRELS, self.RUNS, Recall(k=2))
        assert result["mean_score"] == pytest.approx(0.25)  # (0.5 + 0.0) / 2, not / 3
        assert result["num_evaluated_queries"] == 2
        assert result["num_excluded_queries"] == 1

    def test_report_records_metric_and_k(self):
        result = Evaluator.evaluate(self.QRELS, self.RUNS, Recall(k=2))
        assert (result["metric"], result["k"]) == ("Recall", 2)

    def test_all_queries_excluded_gives_none_mean(self):
        result = Evaluator.evaluate({"Q1": {}}, {}, Recall(k=2))
        assert result["mean_score"] is None


class TestCompareReports:
    def test_classifies_each_query(self):
        baseline = report({"Q1": 0.5, "Q2": 0.5, "Q3": 0.5, "Q4": None})
        candidate = report({"Q1": 1.0, "Q2": 0.25, "Q3": 0.5, "Q4": None})
        result = Evaluator.compare_reports(baseline, candidate)

        assert result["improved"] == ["Q1"]
        assert result["regressed"] == ["Q2"]
        assert result["unchanged"] == ["Q3"]
        assert result["excluded"] == ["Q4"]

    def test_deltas_and_mean_delta(self):
        result = Evaluator.compare_reports(report({"Q1": 0.5, "Q2": 0.5}), report({"Q1": 1.0, "Q2": 0.25}))
        assert result["per_query_delta"] == pytest.approx({"Q1": 0.5, "Q2": -0.25})
        assert result["mean_delta"] == pytest.approx(0.125)

    def test_float_noise_counts_as_unchanged(self):
        # 0.1 + 0.2 is 0.30000000000000004, which must not count as an improvement
        result = Evaluator.compare_reports(report({"Q1": 0.3}), report({"Q1": 0.1 + 0.2}))
        assert result["unchanged"] == ["Q1"]

    def test_all_excluded_gives_none_mean_delta(self):
        result = Evaluator.compare_reports(report({"Q1": None}), report({"Q1": None}))
        assert result["mean_delta"] is None

    @pytest.mark.parametrize(
        ("baseline", "candidate", "message"),
        [
            (report({"Q1": 0.5}), report({"Q1": 0.5}, metric="NDCG"), "metrics must be the same"),
            (report({"Q1": 0.5}), report({"Q1": 0.5}, k=10), "k must be the same"),
            (report({"Q1": 0.5}), report({"Q2": 0.5}), "same set of queries"),
            (report({"Q1": 0.5}), report({"Q1": None}), "Inconsistent evaluation coverage for Q1"),
        ],
        ids=["metric-mismatch", "k-mismatch", "query-mismatch", "none-on-one-side"],
    )
    def test_incomparable_reports_raise(self, baseline, candidate, message):
        with pytest.raises(ValueError, match=message):
            Evaluator.compare_reports(baseline, candidate)


class TestCheckRegression:
    def test_small_drops_pass(self):
        result = Evaluator.check_regression(comparison({"Q1": 0.1, "Q2": -0.01}), 0.05, 0.05)
        assert result["status"] == "PASS"

    def test_mean_drop_fails(self):
        result = Evaluator.check_regression(comparison({"Q1": -0.04, "Q2": -0.04}), 0.01, 0.05)
        assert result["status"] == "FAIL"
        assert "mean delta below threshold" in result["reasons"]

    def test_one_bad_query_fails_even_when_mean_improves(self):
        # The main reason per-query checks exist: +0.5 hides a -0.3
        result = Evaluator.check_regression(comparison({"Q1": 0.5, "Q2": 0.5, "Q3": -0.3}), 0.05, 0.1)
        assert result["status"] == "FAIL"
        assert any("query Q3" in reason for reason in result["reasons"])

    def test_drop_exactly_at_threshold_passes_with_warning(self):
        result = Evaluator.check_regression(comparison({"Q1": 0.2, "Q2": -0.1}), 0.05, 0.1)
        assert result["status"] == "PASS"
        assert any("query Q2" in warning for warning in result["warnings"])

    def test_no_evaluated_queries_is_inconclusive(self):
        result = Evaluator.check_regression(comparison({}), 0.05, 0.05)
        assert result["status"] == "INCONCLUSIVE"

    @pytest.mark.parametrize(
        ("mean_drop", "query_drop", "message"),
        [(-0.1, 0.05, "max_mean_drop must be non-negative"), (0.05, -0.1, "max_query_drop must be non-negative")],
        ids=["negative-mean-drop", "negative-query-drop"],
    )
    def test_negative_thresholds_raise(self, mean_drop, query_drop, message):
        with pytest.raises(ValueError, match=message):
            Evaluator.check_regression(comparison({"Q1": 0.0}), mean_drop, query_drop)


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
