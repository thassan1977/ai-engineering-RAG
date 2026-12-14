from dataclasses import dataclass, field
from xml.dom.minidom import Document

from rag.model.query import Query


@dataclass(frozen=True)
class EvaluationDataset:
    name: str
    documents: list[Document]
    queries: list[Query]
    judjements: dict[str, dict[str, int]]
    by_id: dict[str, Document] = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "by_id", {document.id: document for document in self.documents})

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
        known_queries = set(query_ids)

        unknown_queries = set(self.judgments) - known_queries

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
                if grade not in (0, 1, 2):
                    raise ValueError(
                        f"{self.name}: invalid relevance grade {grade} for query '{query_id}', document '{doc_id}'"
                    )
