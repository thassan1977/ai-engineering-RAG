import csv
import datetime
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from rag.configs.config import ScifactSpec
from rag.loaders.corpus_loader import (
    CorpusLoader,
    CorpusLoadError,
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


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _validate_json_object(
    data: Any,
    path: Path,
    line_number: int,
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}:{line_number}")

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
                    data = _validate_json_object(data, path, line_number)

                    record = factory(data)

                    record_id = getattr(record, "id", None)

                    if isinstance(record_id, str):
                        if record_id in seen_ids:
                            raise ValueError(f"Duplicate record ID: {record_id}")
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
        raise CorpusLoadError(f"Failed reading {path}: {exc}") from exc

    return records, issues


def load_documents(root: Path) -> tuple[list[Document], list[LoadIssue]]:
    return load_jsonl(root / CORPUS_FILE, to_document)


def load_queries(root: Path) -> tuple[list[Query], list[LoadIssue]]:
    return load_jsonl(root / QUERIES_FILE, to_query)


def load_judgments(
    root: Path,
    split: str = "train",
) -> dict[str, dict[str, int]]:
    if split not in {"train", "test"}:
        raise ValueError(f"Unsupported SciFact split: {split}")

    path = root / JUDGMENTS_DIR / f"{split}.tsv"

    if not path.is_file():
        raise CorpusLoadError(f"Judgments file not found: {path}")

    return parse_judgments(path)


def parse_judgments(path: Path) -> dict[str, dict[str, int]]:
    """Parse a BEIR/TREC qrels TSV file at an explicit path."""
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

                    if not query_id or not doc_id:
                        raise ValueError("Empty query or document ID")

                    grade = int(raw_grade.strip())

                    if grade < 0:
                        raise ValueError("Negative relevance grade")

                    query_judgments = judgments.setdefault(query_id, {})

                    if doc_id in query_judgments:
                        raise ValueError(f"Duplicate judgment: {query_id}/{doc_id}")

                    query_judgments[doc_id] = grade

                except ValueError as exc:
                    raise ValueError(f"Invalid judgment in {path}:{line_number}: {exc}") from exc

    except (OSError, UnicodeError) as exc:
        raise CorpusLoadError(f"Failed reading judgments {path}: {exc}") from exc

    return judgments


def _assert_no_issues(issues: list[LoadIssue]) -> None:
    if not issues:
        return

    details = "\n".join(f"{issue.source}:{issue.line_number}: {issue.message}" for issue in issues)

    raise CorpusLoadError(f"SciFact evaluation ingestion failed:\n{details}")


def load_scifact(
    root: Path,
    split: str = "train",
) -> EvaluationDataset:
    """Load a validated SciFact evaluation dataset from a directory root.

    Convenience for the standard on-disk layout; the manifest-driven path is
    ``SciFactLoader(spec).load_evaluation_dataset(split)``.
    """
    documents, document_issues = load_documents(root)
    queries, query_issues = load_queries(root)

    _assert_no_issues(document_issues + query_issues)

    judgments = load_judgments(root, split)

    dataset = EvaluationDataset(
        name="scifact",
        documents=documents,
        queries=queries,
        judgments=judgments,
    )

    dataset.validate()

    return dataset


class SciFactLoader(CorpusLoader):
    """Load SciFact documents and evaluation data from a manifest spec."""

    def __init__(self, spec: ScifactSpec) -> None:
        self._spec = spec

    @property
    def name(self) -> str:
        return "scifact"

    @property
    def spec(self) -> ScifactSpec:
        return self._spec

    def verify_file_integrity(self) -> None:
        """Verify every manifest file against its declared sha256 checksum."""
        for file_path, expected in self._spec.file_checksums().items():
            if not file_path.is_file():
                raise CorpusLoadError(f"Missing corpus file: {file_path}")

            actual = _sha256_file(file_path)

            if actual != expected:
                raise CorpusLoadError(
                    f"Checksum mismatch for {file_path}: expected {expected}, got {actual}"
                )

    def load_corpus(self) -> tuple[list[Document], list[LoadIssue]]:
        return load_jsonl(self._spec.corpus_path, to_document)

    def load_evaluation_dataset(
        self,
        split: str = "train",
    ) -> EvaluationDataset:
        """
        Load a complete evaluation dataset.

        Evaluation datasets must not silently contain
        partially loaded documents or queries.
        """
        if split not in {"train", "test"}:
            raise ValueError(f"Unsupported SciFact split: {split}")

        documents, document_issues = self.load_corpus()
        queries, query_issues = load_jsonl(self._spec.queries_path, to_query)

        _assert_no_issues(document_issues + query_issues)

        qrels_path = self._spec.qrels_path(split)

        if not qrels_path.is_file():
            raise CorpusLoadError(f"Judgments file not found: {qrels_path}")

        judgments = parse_judgments(qrels_path)

        dataset = EvaluationDataset(
            name=self.name,
            documents=documents,
            queries=queries,
            judgments=judgments,
        )

        dataset.validate()

        return dataset
