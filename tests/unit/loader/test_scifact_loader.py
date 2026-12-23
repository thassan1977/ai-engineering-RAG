import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from rag.configs.config import (
    FileRef,
    ScifactFiles,
    ScifactQrels,
    ScifactSpec,
)
from rag.loaders.corpus_loader import (
    CorpusLoadError,
)
from rag.loaders.scifact_loader import (
    SciFactLoader,
    load_documents,
    load_jsonl,
    load_judgments,
    load_queries,
    to_document,
    to_query,
)
from rag.model.document import Document, compute_content_hash
from rag.model.query import Query

DUMMY_SHA = "0" * 64


def scifact_spec(root: Path, *, verified: bool = False) -> ScifactSpec:
    """A ScifactSpec pointing at the standard on-disk layout under ``root``.

    With ``verified=True`` the declared checksums are computed from the files
    actually on disk (so ``verify_file_integrity`` passes); otherwise dummy
    hashes are used for tests that never verify.
    """

    def digest(relative: str) -> str:
        if not verified:
            return DUMMY_SHA
        return hashlib.sha256((root / relative).read_bytes()).hexdigest()

    return ScifactSpec(
        corpus="scifact",
        repository="https://example.com/scifact.zip",
        commit_date=date(2026, 1, 1),
        local_path=root,
        files=ScifactFiles(
            corpus=FileRef(path="corpus.jsonl", sha256=digest("corpus.jsonl")),
            queries=FileRef(path="queries.jsonl", sha256=digest("queries.jsonl")),
            qrels=ScifactQrels(
                train=FileRef(path="qrels/train.tsv", sha256=digest("qrels/train.tsv")),
                test=FileRef(path="qrels/test.tsv", sha256=digest("qrels/test.tsv")),
            ),
        ),
    )

REAL_SCIFACT = Path(__file__).parent.parent.parent.parent / "data" / "scifact"

needs_real_scifact = pytest.mark.skipif(
    not (REAL_SCIFACT / "corpus.jsonl").is_file(),
    reason="SciFact not downloaded to data/scifact",
)


def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )
    return path


def write_scifact(
    root: Path,
    qrels: str,
    split: str = "train",
) -> Path:
    write_jsonl(
        root / "corpus.jsonl",
        [
            {
                "_id": "d1",
                "title": "T1",
                "text": "first",
            },
            {
                "_id": "d2",
                "title": "T2",
                "text": "second",
            },
        ],
    )

    write_jsonl(
        root / "queries.jsonl",
        [
            {"_id": "q1", "text": "query one"},
            {"_id": "q2", "text": "query two"},
        ],
    )

    (root / "qrels").mkdir(exist_ok=True)

    (root / "qrels" / f"{split}.tsv").write_text(
        qrels,
        encoding="utf-8",
    )

    return root


def write_full_scifact(
    root: Path,
    train: str = "q1\td1\t1\n",
    test: str = "q1\td1\t1\n",
) -> Path:
    """Write both qrels splits so manifest-wide checksum verification passes."""
    write_scifact(root, train, split="train")
    write_scifact(root, test, split="test")
    return root


class TestSciFactLoader:
    @pytest.fixture
    def loader(self, tmp_path: Path) -> SciFactLoader:
        return SciFactLoader(scifact_spec(tmp_path))

    @pytest.fixture
    def corpus_file(self, tmp_path: Path) -> Path:
        return write_jsonl(
            tmp_path / "corpus.jsonl",
            [
                {
                    "_id": "doc1",
                    "title": "Scientific paper",
                    "text": "Scientific content",
                },
                {
                    "_id": "doc2",
                    "title": "Another paper",
                    "text": "Another content",
                },
            ],
        )

    @pytest.fixture
    def queries_file(self, tmp_path: Path) -> Path:
        return write_jsonl(
            tmp_path / "queries.jsonl",
            [
                {
                    "_id": "query1",
                    "text": "What is scientific evidence?",
                },
                {
                    "_id": "query2",
                    "text": "What is machine learning?",
                },
            ],
        )

    def test_loader_name(self, loader: SciFactLoader) -> None:
        assert loader.name == "scifact"

    def test_load_documents(
        self,
        corpus_file: Path,
    ) -> None:
        documents, issues = load_jsonl(
            corpus_file,
            to_document,
        )

        assert len(documents) == 2
        assert issues == []
        assert all(isinstance(doc, Document) for doc in documents)

        assert documents[0].id == "doc1"
        assert documents[0].title == "Scientific paper"
        assert documents[0].content == "Scientific content"
        assert documents[0].source == "scifact"

    def test_document_content_hash_is_computed(
        self,
        corpus_file: Path,
    ) -> None:
        documents, issues = load_jsonl(
            corpus_file,
            to_document,
        )

        assert issues == []

        assert documents[0].content_hash == (compute_content_hash("Scientific content"))

        assert documents[0].content_hash != (documents[1].content_hash)

    def test_document_ingestion_timestamp_is_utc(
        self,
        corpus_file: Path,
    ) -> None:
        documents, _ = load_jsonl(corpus_file, to_document)

        assert documents[0].ingested_at.tzinfo is not None
        assert documents[0].ingested_at.utcoffset().total_seconds() == 0

    def test_load_queries(
        self,
        queries_file: Path,
    ) -> None:
        queries, issues = load_jsonl(
            queries_file,
            to_query,
        )

        assert len(queries) == 2
        assert issues == []
        assert all(isinstance(query, Query) for query in queries)

        assert queries[0].id == "query1"
        assert queries[0].text == "What is scientific evidence?"

    def test_load_empty_file(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "empty.jsonl"
        path.write_text("", encoding="utf-8")

        records, issues = load_jsonl(path, to_query)

        assert records == []
        assert issues == []

    def test_load_skips_blank_lines(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "queries.jsonl"

        path.write_text(
            '{"_id": "q1", "text": "Query one"}\n\n{"_id": "q2", "text": "Query two"}\n',
            encoding="utf-8",
        )

        records, issues = load_jsonl(path, to_query)

        assert len(records) == 2
        assert issues == []

    def test_malformed_json_produces_issue(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "invalid.jsonl"

        path.write_text(
            '{"_id": "q1", "text": "valid"}\n{"_id": "q2", invalid}\n{"_id": "q3", "text": "valid"}\n',
            encoding="utf-8",
        )

        records, issues = load_jsonl(path, to_query)

        assert len(records) == 2
        assert len(issues) == 1

        assert issues[0].source == str(path)
        assert issues[0].line_number == 2

    @pytest.mark.parametrize(
        "record",
        [
            {},
            {"_id": "q1"},
            {"_id": "", "text": "Query"},
            {"_id": "q1", "text": ""},
            {"_id": 123, "text": "Query"},
            {"_id": "q1", "text": 123},
            [],
            None,
        ],
    )
    def test_invalid_query_produces_issue(
        self,
        tmp_path: Path,
        record: dict,
    ) -> None:
        path = tmp_path / "queries.jsonl"

        path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        records, issues = load_jsonl(path, to_query)

        assert records == []
        assert len(issues) == 1
        assert issues[0].line_number == 1

    @pytest.mark.parametrize(
        "record",
        [
            {},
            {"_id": "d1", "title": "Title"},
            {"_id": "", "title": "Title", "text": "Content"},
            {"_id": "d1", "title": 123, "text": "Content"},
            {"_id": "d1", "title": "Title", "text": ""},
        ],
    )
    def test_invalid_document_produces_issue(
        self,
        tmp_path: Path,
        record: dict,
    ) -> None:
        path = tmp_path / "corpus.jsonl"

        path.write_text(
            json.dumps(record),
            encoding="utf-8",
        )

        records, issues = load_jsonl(path, to_document)

        assert records == []
        assert len(issues) == 1

    def test_duplicate_record_id_produces_issue(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "queries.jsonl"

        write_jsonl(
            path,
            [
                {"_id": "q1", "text": "First query"},
                {"_id": "q1", "text": "Duplicate query"},
            ],
        )

        records, issues = load_jsonl(path, to_query)

        assert len(records) == 1
        assert records[0].text == "First query"
        assert len(issues) == 1
        assert "Duplicate record ID" in issues[0].message

    def test_missing_file_raises_error(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "missing.jsonl"

        with pytest.raises(CorpusLoadError):
            load_jsonl(path, to_query)

    def test_load_corpus(
        self,
        loader: SciFactLoader,
        tmp_path: Path,
    ) -> None:
        write_scifact(tmp_path, "q1\td1\t1\n")

        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert issues == []

    def test_missing_corpus_file_raises_error(
        self,
        loader: SciFactLoader,
    ) -> None:
        with pytest.raises(CorpusLoadError):
            loader.load_corpus()

    def test_load_documents_returns_issues(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "corpus.jsonl"

        path.write_text(
            '{"_id": "d1", "title": "Title", "text": "Content"}\n{"_id": "d2", "title": 123, "text": "Invalid"}\n',
            encoding="utf-8",
        )

        documents, issues = load_documents(tmp_path)

        assert len(documents) == 1
        assert len(issues) == 1

    def test_load_queries_returns_issues(
        self,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "queries.jsonl"

        path.write_text(
            '{"_id": "q1", "text": "Valid"}\n{"_id": "q2"}\n',
            encoding="utf-8",
        )

        queries, issues = load_queries(tmp_path)

        assert len(queries) == 1
        assert len(issues) == 1

    @needs_real_scifact
    def test_load_real_documents(self) -> None:
        documents, issues = load_jsonl(
            REAL_SCIFACT / "corpus.jsonl",
            to_document,
        )

        assert len(documents) == 5183
        assert issues == []

    @needs_real_scifact
    def test_load_real_dataset(self) -> None:
        dataset = SciFactLoader(scifact_spec(REAL_SCIFACT, verified=True)).load_evaluation_dataset("test")

        assert len(dataset.documents) == 5183
        assert len(dataset.judgments) == 300


class TestLoadJudgments:
    def test_beir_three_columns_with_header(
        self,
        tmp_path: Path,
    ) -> None:
        write_scifact(
            tmp_path,
            "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t1\nq2\td2\t1\n",
        )

        assert load_judgments(tmp_path) == {
            "q1": {"d1": 1, "d2": 1},
            "q2": {"d2": 1},
        }

    def test_trec_four_columns(
        self,
        tmp_path: Path,
    ) -> None:
        write_scifact(tmp_path, "q1\t0\td1\t2\n")

        assert load_judgments(tmp_path) == {
            "q1": {"d1": 2},
        }

    def test_reads_requested_split(
        self,
        tmp_path: Path,
    ) -> None:
        write_scifact(
            tmp_path,
            "q1\td1\t1\n",
            split="train",
        )

        write_scifact(
            tmp_path,
            "q2\td2\t1\n",
            split="test",
        )

        assert load_judgments(tmp_path, "train") == {
            "q1": {"d1": 1},
        }

        assert load_judgments(tmp_path, "test") == {
            "q2": {"d2": 1},
        }

    def test_skips_blank_lines(
        self,
        tmp_path: Path,
    ) -> None:
        write_scifact(
            tmp_path,
            "q1\td1\t1\n\n\t\n",
        )

        assert load_judgments(tmp_path) == {
            "q1": {"d1": 1},
        }

    def test_empty_judgments_file(
        self,
        tmp_path: Path,
    ) -> None:
        write_scifact(tmp_path, "")

        assert load_judgments(tmp_path) == {}

    @pytest.mark.parametrize(
        ("qrels", "message"),
        [
            ("q1\td1\n", "Expected 3 or 4 columns"),
            ("q1\td1\tabc\n", "invalid literal"),
            ("q1\td1\t-1\n", "Negative relevance grade"),
            ("\td1\t1\n", "Empty query or document ID"),
            ("q1\t\t1\n", "Empty query or document ID"),
            (
                "q1\td1\t1\nq1\td1\t1\n",
                "Duplicate judgment",
            ),
        ],
        ids=[
            "too-few-columns",
            "non-integer-grade",
            "negative-grade",
            "empty-query-id",
            "empty-document-id",
            "duplicate",
        ],
    )
    def test_invalid_rows_raise_with_line_number(
        self,
        tmp_path: Path,
        qrels: str,
        message: str,
    ) -> None:
        write_scifact(tmp_path, qrels)

        with pytest.raises(CorpusLoadError, match=message) as error:
            load_judgments(tmp_path)

        assert "train.tsv:" in str(error.value)

    def test_missing_judgments_file_raises_error(
        self,
        tmp_path: Path,
    ) -> None:
        (tmp_path / "qrels").mkdir()

        with pytest.raises(CorpusLoadError):
            load_judgments(tmp_path)

    def test_invalid_split_raises_error(
        self,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            load_judgments(tmp_path, "validation")


class TestLoadEvaluationDataset:
    def test_builds_validated_dataset(
        self,
        tmp_path: Path,
    ) -> None:
        write_full_scifact(
            tmp_path,
            train="query-id\tcorpus-id\tscore\nq1\td1\t1\n",
        )

        dataset = SciFactLoader(scifact_spec(tmp_path, verified=True)).load_evaluation_dataset("train")

        assert dataset.name == "scifact"
        assert [d.id for d in dataset.documents] == ["d1", "d2"]
        assert dataset.documents_by_id["d2"].content == "second"
        assert dataset.queries_by_id["q1"].text == "query one"
        assert dataset.judgments == {"q1": {"d1": 1}}
        assert [q.id for q in dataset.judged_queries] == ["q1"]

    def test_judgment_for_unknown_document_is_rejected(
        self,
        tmp_path: Path,
    ) -> None:
        write_full_scifact(
            tmp_path,
            train="q1\tmissing\t1\n",
        )

        with pytest.raises(ValueError, match="unknown documents"):
            SciFactLoader(scifact_spec(tmp_path, verified=True)).load_evaluation_dataset("train")

    def test_document_issues_reject_evaluation_dataset(
        self,
        tmp_path: Path,
    ) -> None:
        write_full_scifact(tmp_path)

        with (tmp_path / "corpus.jsonl").open("a", encoding="utf-8") as file:
            file.write('{"_id": "invalid"}\n')

        with pytest.raises(CorpusLoadError, match="ingestion failed"):
            SciFactLoader(scifact_spec(tmp_path, verified=True)).load_evaluation_dataset()

    def test_query_issues_reject_evaluation_dataset(
        self,
        tmp_path: Path,
    ) -> None:
        write_full_scifact(tmp_path)

        with (tmp_path / "queries.jsonl").open("a", encoding="utf-8") as file:
            file.write('{"_id": "invalid"}\n')

        with pytest.raises(CorpusLoadError, match="ingestion failed"):
            SciFactLoader(scifact_spec(tmp_path, verified=True)).load_evaluation_dataset()

    def test_requested_split_is_used(
        self,
        tmp_path: Path,
    ) -> None:
        write_full_scifact(
            tmp_path,
            train="q1\td1\t1\n",
            test="q2\td2\t2\n",
        )

        dataset = SciFactLoader(scifact_spec(tmp_path, verified=True)).load_evaluation_dataset("test")

        assert dataset.judgments == {"q2": {"d2": 2}}

    def test_invalid_split_raises_error(
        self,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            SciFactLoader(scifact_spec(tmp_path)).load_evaluation_dataset("validation")  # type: ignore[arg-type]


class TestFileIntegrity:
    def test_matching_checksums_pass(
        self,
        tmp_path: Path,
    ) -> None:
        write_full_scifact(tmp_path)

        # Must not raise.
        SciFactLoader(scifact_spec(tmp_path, verified=True)).verify_file_integrity()

    def test_mismatched_checksum_raises(
        self,
        tmp_path: Path,
    ) -> None:
        write_full_scifact(tmp_path)

        spec = scifact_spec(tmp_path, verified=True)

        # Corrupt a file after its checksum was recorded.
        (tmp_path / "corpus.jsonl").write_text("tampered", encoding="utf-8")

        with pytest.raises(CorpusLoadError, match="Checksum mismatch"):
            SciFactLoader(spec).verify_file_integrity()

    def test_missing_file_raises(
        self,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(CorpusLoadError, match="Missing corpus file"):
            SciFactLoader(scifact_spec(tmp_path)).verify_file_integrity()

    def test_load_evaluation_dataset_verifies_integrity(
        self,
        tmp_path: Path,
    ) -> None:
        write_full_scifact(tmp_path)

        spec = scifact_spec(tmp_path, verified=True)

        # Tamper after hashing: the load path must reject it before ingestion.
        (tmp_path / "qrels" / "test.tsv").write_text("q9\td9\t1\n", encoding="utf-8")

        with pytest.raises(CorpusLoadError, match="Checksum mismatch"):
            SciFactLoader(spec).load_evaluation_dataset("train")
