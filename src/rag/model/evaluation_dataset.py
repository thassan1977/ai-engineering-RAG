from collections.abc import Mapping
from dataclasses import dataclass, field

from rag.metric.types import RelevanceJudgments
from rag.model.document import Document
from rag.model.query import Query

VALID_GRADES = (0, 1, 2)


@dataclass(frozen=True)
class EvaluationDataset:
    name: str
    documents: list[Document]
    queries: list[Query]
    judgments: Mapping[str, RelevanceJudgments]
    documents_by_id: dict[str, Document] = field(init=False, repr=False)
    queries_by_id: dict[str, Query] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "documents_by_id", {document.id: document for document in self.documents})
        object.__setattr__(self, "queries_by_id", {query.id: query for query in self.queries})

    @property
    def judged_queries(self) -> list[Query]:
        return [query for query in self.queries if query.id in self.judgments]

    def validate(self) -> None:
        # Duplicate document IDs
        doc_ids = [doc.id for doc in self.documents]

        if len(doc_ids) != len(set(doc_ids)):
            raise ValueError(f"{self.name}: duplicate document IDs found")

        # Duplicate query IDs
        query_ids = [query.id for query in self.queries]

        if len(query_ids) != len(set(query_ids)):
            raise ValueError(f"{self.name}: duplicate query IDs found")

        # Unknown query references
        unknown_queries = set(self.judgments) - set(query_ids)

        if unknown_queries:
            raise ValueError(f"{self.name}: judgments reference unknown queries: {sorted(unknown_queries)}")

        # Unknown document references
        known_docs = set(doc_ids)

        for query_id, query_judgments in self.judgments.items():
            unknown_docs = set(query_judgments) - known_docs

            if unknown_docs:
                raise ValueError(
                    f"{self.name}: query '{query_id}' references unknown documents: {sorted(unknown_docs)}"
                )

        # Validate relevance grades
        for query_id, query_judgments in self.judgments.items():
            for doc_id, grade in query_judgments.items():
                if grade not in VALID_GRADES:
                    raise ValueError(
                        f"{self.name}: invalid relevance grade {grade} for query '{query_id}', document '{doc_id}'"
                    )
