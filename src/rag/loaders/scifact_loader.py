import csv
import datetime
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from rag.model.document import Document, compute_content_hash
from rag.model.evaluation_dataset import EvaluationDataset
from rag.model.query import Query

CORPUS_FILE = "corpus.jsonl"
QUERIES_FILE = "queries.jsonl"
JUDGMENTS_DIR = "qrels"

Split = Literal["train", "test"]


def to_query(data: dict[str, Any]) -> Query:
    return Query(
        id=data["_id"],
        text=data["text"],
    )


def to_document(data: dict[str, Any]) -> Document:
    content = data["text"]
    return Document(
        id=data["_id"],
        source="scifact",
        title=data["title"],
        url=None,
        metadata={},
        content_hash=compute_content_hash(content),
        ingested_at=datetime.datetime.now(datetime.UTC),
        content=content,
    )


def load_jsonl[T](path: Path, factory: Callable[[dict[str, Any]], T]) -> list[T]:
    records: list[T] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
                record = factory(data)
                records.append(record)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Failed to parse {path}:{line_number}: {exc}") from exc

    return records


def load_documents(root: Path) -> list[Document]:
    return load_jsonl(root / CORPUS_FILE, to_document)


def load_queries(root: Path) -> list[Query]:
    return load_jsonl(root / QUERIES_FILE, to_query)


def load_judgments(root: Path, split: Split = "train") -> dict[str, dict[str, int]]:
    path = root / JUDGMENTS_DIR / f"{split}.tsv"
    judgments: dict[str, dict[str, int]] = {}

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
                    query_id, doc_id, raw_grade = row
                elif len(row) == 4:
                    query_id, _, doc_id, raw_grade = row
                else:
                    raise ValueError(f"Expected 3 or 4 columns, got {len(row)}")

                query_id = query_id.strip()
                doc_id = doc_id.strip()
                grade = int(raw_grade.strip())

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


def load_scifact(root: Path, split: Split = "train") -> EvaluationDataset:
    # SciFact-specific file reading and parsing.
    documents = load_documents(root)
    queries = load_queries(root)
    judgments = load_judgments(root, split)

    dataset = EvaluationDataset(
        name="scifact",
        documents=documents,
        queries=queries,
        judgments=judgments,
    )
    dataset.validate()
    return dataset
