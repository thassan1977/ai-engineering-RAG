import csv
import datetime
import json
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from rag.metric.types import RelevanceJudgments
from rag.model.document import Document
from rag.model.evaluation_dataset import EvaluationDataset
from rag.model.query import Query

T = TypeVar("T")


CORPUS_FILE = "corpus.jsonl"
QUERIES_FILE = "queries.jsonl"
JUDGMENTS_FILE = "qrels/train.tsv"


def to_query(data: dict) -> Query:
    return Query(
        id=data["_id"],
        text=data["text"],
    )


def to_document(data: dict) -> Document:
    return Document(
        id=data["_id"],
        source="scifact",
        title=data["title"],
        url=None,
        metadata={},
        content_hash="",
        ingested_at=datetime.datetime.now(datetime.UTC),
        content=data["text"],
    )


def load_jsonl(path: Path, factory: Callable[[dict], T]) -> list[T]:
    records: list[T] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
                record = factory(data)
                records.append(record)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"Failed to parse {path}:{line_number}: {exc}") from exc

    return records


def load_documents(root: Path) -> list[Document]:
    return load_jsonl(root / CORPUS_FILE, to_document)


def load_queries(root: Path) -> list[Query]:
    return load_jsonl(root / QUERIES_FILE, to_query)


def load_judgments(root: Path) -> RelevanceJudgments:
    path = root / JUDGMENTS_FILE
    judgments: RelevanceJudgments = {}

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file, delimiter="\t")

        for line_number, row in enumerate(reader, start=1):
            if not row or not any(value.strip() for value in row):
                continue

            # BEIR header
            if line_number == 1 and row[0].strip().lower() in {"query-id", "query_id"}:
                continue

            try:
                if len(row) == 3:
                    query_id, doc_id, grade = row
                elif len(row) == 4:
                    query_id, _, doc_id, grade = row
                else:
                    raise ValueError(f"Expected 3 or 4 columns, got {len(row)}")

                query_id = query_id.strip()
                doc_id = doc_id.strip()
                grade = int(grade.strip())

                if not query_id or not doc_id:
                    raise ValueError("Empty query or document ID")

                if grade < 0:
                    raise ValueError("Negative relevance grade")

                query_judgments = judgments.setdefault(query_id, {})

                if doc_id in query_judgments:
                    raise ValueError(f"Duplicate judgment for {query_id}/{doc_id}")

                query_judgments[doc_id] = grade

            except ValueError as exc:
                raise ValueError(f"Invalid judgment in {path}:{line_number}: {exc}") from exc

    return judgments


def load_scifact(root: Path) -> EvaluationDataset:
    # SciFact-specific file reading and parsing.
    documents = load_documents(root)
    queries = load_queries(root)
    judgments = load_judgments(root)

    evalDs = EvaluationDataset(
        name="scifact",
        documents=documents,
        queries=queries,
        judgments=judgments,
    )
    evalDs.validate()
    return evalDs
