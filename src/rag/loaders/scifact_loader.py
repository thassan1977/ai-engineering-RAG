

import csv
import datetime
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from rag.loaders.corpus_loader import (
    CorpusLoadError,
    CorpusLoader,
    LoadIssue,
)
from rag.model.document import Document, compute_content_hash
from rag.model.evaluation_dataset import EvaluationDataset
from rag.model.query import Query


CORPUS_FILE = "corpus.jsonl"
QUERIES_FILE = "queries.jsonl"
JUDGMENTS_DIR = "qrels"

Split = str
T = TypeVar("T")


def _validate_root(root: Path) -> None:
    if not root.exists():
        raise CorpusLoadError(f"Corpus directory does not exist: {root}")

    if not root.is_dir():
        raise CorpusLoadError(f"Corpus root is not a directory: {root}")


def _validate_json_object(
    data: Any,
    path: Path,
    line_number: int,
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object in {path}:{line_number}"
        )

    return data


def to_query(data: dict[str, Any]) -> Query:
    query_id = data["_id"]
    text = data["text"]

    if not isinstance(query_id, str) or not query_id.strip():
        raise ValueError("Invalid query ID")

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Invalid query text")

    return Query(
        id=query_id,
        text=text,
    )


def to_document(data: dict[str, Any]) -> Document:
    document_id = data["_id"]
    title = data["title"]
    content = data["text"]

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("Invalid document ID")

    if not isinstance(title, str):
        raise ValueError("Invalid document title")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Invalid document content")

    return Document(
        id=document_id,
        source="scifact",
        title=title,
        url=None,
        metadata={},
        content_hash=compute_content_hash(content),
        ingested_at=datetime.datetime.now(datetime.UTC),
        content=content,
    )


def load_jsonl[T](
    path: Path,
    factory: Callable[[dict[str, Any]], T],
) -> tuple[list[T], list[LoadIssue]]:
    """
    Load JSONL records.

    Malformed individual records are reported and skipped.
    File-level failures raise CorpusLoadError.
    """
    records: list[T] = []
    issues: list[LoadIssue] = []
    seen_ids: set[str] = set()

    if not path.is_file():
        raise CorpusLoadError(f"Required file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    data = json.loads(line)
                    data = _validate_json_object(
                        data, path, line_number
                    )

                    record = factory(data)

                    record_id = getattr(record, "id", None)

                    if isinstance(record_id, str):
                        if record_id in seen_ids:
                            raise ValueError(
                                f"Duplicate record ID: {record_id}"
                            )
                        seen_ids.add(record_id)

                    records.append(record)

                except (
                    json.JSONDecodeError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as exc:
                    issues.append(
                        LoadIssue(
                            source=str(path),
                            message=str(exc),
                            line_number=line_number,
                        )
                    )

    except (OSError, UnicodeError) as exc:
        raise CorpusLoadError(
            f"Failed reading {path}: {exc}"
        ) from exc

    return records, issues


def load_documents(root: Path) -> tuple[
    list[Document], list[LoadIssue]
]:
    return load_jsonl(root / CORPUS_FILE, to_document)


def load_queries(root: Path) -> tuple[
    list[Query], list[LoadIssue]
]:
    return load_jsonl(root / QUERIES_FILE, to_query)


def load_judgments(
    root: Path,
    split: str = "train",
) -> dict[str, dict[str, int]]:
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported SciFact split: {split}")

    path = root / JUDGMENTS_DIR / f"{split}.tsv"

    if not path.is_file():
        raise CorpusLoadError(
            f"Judgments file not found: {path}"
        )

    judgments: dict[str, dict[str, int]] = {}

    try:
        with path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:
            reader = csv.reader(file, delimiter="\t")

            for line_number, row in enumerate(reader, start=1):
                if not row or not any(v.strip() for v in row):
                    continue

                if (
                    line_number == 1
                    and row[0].strip().lower()
                    in {"query-id", "query_id"}
                ):
                    continue

                try:
                    if len(row) == 3:
                        query_id, doc_id, raw_grade = row

                    elif len(row) == 4:
                        query_id, _, doc_id, raw_grade = row

                    else:
                        raise ValueError(
                            f"Expected 3 or 4 columns, got {len(row)}"
                        )

                    query_id = query_id.strip()
                    doc_id = doc_id.strip()

                    if not query_id or not doc_id:
                        raise ValueError("Empty query or document ID")

                    grade = int(raw_grade.strip())

                    if grade < 0:
                        raise ValueError("Negative relevance grade")

                    query_judgments = judgments.setdefault(
                        query_id, {}
                    )

                    if doc_id in query_judgments:
                        raise ValueError(
                            f"Duplicate judgment: {query_id}/{doc_id}"
                        )

                    query_judgments[doc_id] = grade

                except ValueError as exc:
                    raise ValueError(
                        f"Invalid judgment in {path}:"
                        f"{line_number}: {exc}"
                    ) from exc

    except (OSError, UnicodeError) as exc:
        raise CorpusLoadError(
            f"Failed reading judgments {path}: {exc}"
        ) from exc

    return judgments

def load_scifact(
    root: Path,
    split: str = "train",
) -> EvaluationDataset:
    return SciFactLoader().load_evaluation_dataset(root, split)


class SciFactLoader(CorpusLoader):

    @property
    def name(self) -> str:
        return "scifact"

    def load_corpus(
        self,
        root: Path,
    ) -> tuple[list[Document], list[LoadIssue]]:

        _validate_root(root)

        return load_documents(root)

    def load_evaluation_dataset(
        self,
        root: Path,
        split: str = "train",
    ) -> EvaluationDataset:
        """
        Load a complete evaluation dataset.

        Evaluation datasets must not silently contain
        partially loaded documents or queries.
        """
        documents, document_issues = self.load_corpus(root)

        queries, query_issues = load_queries(root)

        issues = document_issues + query_issues

        if issues:
            details = "\n".join(
                f"{issue.source}:{issue.line_number}: "
                f"{issue.message}"
                for issue in issues
            )

            raise CorpusLoadError(
                f"SciFact evaluation ingestion failed:\n{details}"
            )

        judgments = load_judgments(root, split)

        dataset = EvaluationDataset(
            name=self.name,
            documents=documents,
            queries=queries,
            judgments=judgments,
        )

        dataset.validate()

        return dataset






# import csv
# import datetime
# import json
# from collections.abc import Callable
# from pathlib import Path
# from typing import Any, Literal

# from rag.model.document import Document, compute_content_hash
# from rag.model.evaluation_dataset import EvaluationDataset
# from rag.model.query import Query

# CORPUS_FILE = "corpus.jsonl"
# QUERIES_FILE = "queries.jsonl"
# JUDGMENTS_DIR = "qrels"

# Split = Literal["train", "test"]


# def to_query(data: dict[str, Any]) -> Query:
#     return Query(
#         id=data["_id"],
#         text=data["text"],
#     )


# def to_document(data: dict[str, Any]) -> Document:
#     content = data["text"]
#     return Document(
#         id=data["_id"],
#         source="scifact",
#         title=data["title"],
#         url=None,
#         metadata={},
#         content_hash=compute_content_hash(content),
#         ingested_at=datetime.datetime.now(datetime.UTC),
#         content=content,
#     )


# def load_jsonl[T](path: Path, factory: Callable[[dict[str, Any]], T]) -> list[T]:
#     records: list[T] = []

#     with path.open("r", encoding="utf-8") as file:
#         for line_number, line in enumerate(file, start=1):
#             if not line.strip():
#                 continue

#             try:
#                 data = json.loads(line)
#                 record = factory(data)
#                 records.append(record)
#             except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
#                 raise ValueError(f"Failed to parse {path}:{line_number}: {exc}") from exc

#     return records


# def load_documents(root: Path) -> list[Document]:
#     return load_jsonl(root / CORPUS_FILE, to_document)


# def load_queries(root: Path) -> list[Query]:
#     return load_jsonl(root / QUERIES_FILE, to_query)


# def load_judgments(root: Path, split: Split = "train") -> dict[str, dict[str, int]]:
#     path = root / JUDGMENTS_DIR / f"{split}.tsv"
#     judgments: dict[str, dict[str, int]] = {}

#     with path.open("r", encoding="utf-8", newline="") as file:
#         reader = csv.reader(file, delimiter="\t")

#         for line_number, row in enumerate(reader, start=1):
#             if not row or not any(value.strip() for value in row):
#                 continue

#             # BEIR header
#             if line_number == 1 and row[0].strip().lower() in {"query-id", "query_id"}:
#                 continue

#             try:
#                 if len(row) == 3:
#                     query_id, doc_id, raw_grade = row
#                 elif len(row) == 4:
#                     query_id, _, doc_id, raw_grade = row
#                 else:
#                     raise ValueError(f"Expected 3 or 4 columns, got {len(row)}")

#                 query_id = query_id.strip()
#                 doc_id = doc_id.strip()
#                 grade = int(raw_grade.strip())

#                 if not query_id or not doc_id:
#                     raise ValueError("Empty query or document ID")

#                 if grade < 0:
#                     raise ValueError("Negative relevance grade")

#                 query_judgments = judgments.setdefault(query_id, {})

#                 if doc_id in query_judgments:
#                     raise ValueError(f"Duplicate judgment for {query_id}/{doc_id}")

#                 query_judgments[doc_id] = grade

#             except ValueError as exc:
#                 raise ValueError(f"Invalid judgment in {path}:{line_number}: {exc}") from exc

#     return judgments


# def load_scifact(root: Path, split: Split = "train") -> EvaluationDataset:
#     # SciFact-specific file reading and parsing.
#     documents = load_documents(root)
#     queries = load_queries(root)
#     judgments = load_judgments(root, split)

#     dataset = EvaluationDataset(
#         name="scifact",
#         documents=documents,
#         queries=queries,
#         judgments=judgments,
#     )
#     dataset.validate()
#     return dataset
