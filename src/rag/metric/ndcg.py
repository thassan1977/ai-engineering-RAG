import math
from collections.abc import Sequence

from rag.metric.metric import Metric

from .types import RelevanceJudgments


class NDCG(Metric):
    def score(self, relevance: RelevanceJudgments, retrieved_ids: Sequence[str]) -> float | None:
        # No judged doc with grade > 0 means this query cannot be scored (same rule as the other metrics).
        if not any(grade > 0 for grade in relevance.values()):
            return None
        if not retrieved_ids:
            return 0.0

        if len(retrieved_ids[: self.k]) != len(set(retrieved_ids[: self.k])):
            raise ValueError("retrieved_ids must not have duplicate document IDs")

        dcg = 0.0
        for i, retrieved_id in enumerate(retrieved_ids[: self.k], start=1):
            rel_value = relevance.get(retrieved_id, 0)
            dcg += (2.0**rel_value - 1) / math.log2(i + 1)

        # Best possible order: the highest grades first, cut at k.
        ideal_grades = sorted((grade for grade in relevance.values() if grade > 0), reverse=True)[: self.k]
        ideal_dcg = sum((2.0**grade - 1) / math.log2(i + 1) for i, grade in enumerate(ideal_grades, start=1))

        # ideal_dcg > 0 here, because at least one grade is > 0 (checked above).
        return dcg / ideal_dcg
