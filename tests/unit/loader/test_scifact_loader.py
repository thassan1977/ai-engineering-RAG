import json
from pathlib import Path

import pytest

from rag.loaders.scifact_loader import load_jsonl, load_judgments, load_scifact, to_document, to_query
from rag.model.document import Document, compute_content_hash
from rag.model.query import Query

REAL_SCIFACT = Path(__file__).parent.parent.parent.parent / "data" / "scifact"
needs_real_scifact = pytest.mark.skipif(
    not (REAL_SCIFACT / "corpus.jsonl").is_file(), reason="SciFact not downloaded to data/scifact"
)


class TestScifactLoader:
    @pytest.fixture
    def corpus_file(self, tmp_path: Path) -> Path:
        data = [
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
        ]

        file_path = tmp_path / "corpus.jsonl"
        file_path.write_text(
            "\n".join(json.dumps(item) for item in data),
            encoding="utf-8",
        )

        return file_path

    @pytest.fixture
    def queries_file(self, tmp_path: Path) -> Path:
        data = [
            {"_id": "query1", "text": "What is scientific evidence?"},
            {"_id": "query2", "text": "What is machine learning?"},
        ]

        path = tmp_path / "queries.jsonl"
        path.write_text(
            "\n".join(json.dumps(item) for item in data),
            encoding="utf-8",
        )
        return path

    def test_load_documents(self, corpus_file: Path) -> None:
        documents = load_jsonl(corpus_file, to_document)

        assert len(documents) == 2
        assert all(isinstance(doc, Document) for doc in documents)

        assert documents[0].id == "doc1"
        assert documents[0].title == "Scientific paper"
        assert documents[0].content == "Scientific content"
        assert documents[0].source == "scifact"

    @needs_real_scifact
    def test_load_real_documents(self) -> None:
        documents = load_jsonl(REAL_SCIFACT / "corpus.jsonl", to_document)
        assert len(documents) == 5183

    @needs_real_scifact
    def test_load_real_dataset(self) -> None:
        dataset = load_scifact(REAL_SCIFACT, "test")
        assert len(dataset.documents) == 5183
        assert len(dataset.judgments) == 300

    def test_document_content_hash_is_computed(self, corpus_file: Path) -> None:
        documents = load_jsonl(corpus_file, to_document)

        assert documents[0].content_hash == compute_content_hash("Scientific content")
        assert documents[0].content_hash != documents[1].content_hash

    def test_load_queries(self, queries_file: Path) -> None:
        queries = load_jsonl(queries_file, to_query)

        assert len(queries) == 2
        assert all(isinstance(query, Query) for query in queries)

        assert queries[0].id == "query1"
        assert queries[0].text == "What is scientific evidence?"

    def test_load_empty_file(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.jsonl"
        path.write_text("", encoding="utf-8")

        result = load_jsonl(path, to_query)

        assert result == []

    def test_load_skips_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "queries.jsonl"
        path.write_text(
            '{"_id": "q1", "text": "Query one"}\n\n{"_id": "q2", "text": "Query two"}\n',
            encoding="utf-8",
        )

        result = load_jsonl(path, to_query)

        assert len(result) == 2

    def test_invalid_json_raises_error(self, tmp_path: Path) -> None:
        path = tmp_path / "invalid.jsonl"
        path.write_text('{"_id": "q1", invalid}', encoding="utf-8")

        with pytest.raises(ValueError, match="Failed to parse"):
            load_jsonl(path, to_query)

    def test_missing_required_field_raises_error(self, tmp_path: Path) -> None:
        path = tmp_path / "invalid.jsonl"
        path.write_text(
            '{"_id": "q1"}',
            encoding="utf-8",
        )

        with pytest.raises((ValueError, KeyError)):
            load_jsonl(path, to_query)

    def test_missing_file_raises_error(self, tmp_path: Path) -> None:
        path = tmp_path / "missing.jsonl"

        with pytest.raises(FileNotFoundError):
            load_jsonl(path, to_query)


def write_scifact(root: Path, qrels: str, split: str = "train") -> Path:
    (root / "corpus.jsonl").write_text(
        '{"_id": "d1", "title": "T1", "text": "first"}\n{"_id": "d2", "title": "T2", "text": "second"}\n',
        encoding="utf-8",
    )
    (root / "queries.jsonl").write_text(
        '{"_id": "q1", "text": "query one"}\n{"_id": "q2", "text": "query two"}\n',
        encoding="utf-8",
    )
    (root / "qrels").mkdir(exist_ok=True)
    (root / "qrels" / f"{split}.tsv").write_text(qrels, encoding="utf-8")
    return root


class TestLoadJudgments:
    def test_beir_three_columns_with_header(self, tmp_path: Path) -> None:
        write_scifact(tmp_path, "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t1\nq2\td2\t1\n")

        assert load_judgments(tmp_path) == {"q1": {"d1": 1, "d2": 1}, "q2": {"d2": 1}}

    def test_trec_four_columns(self, tmp_path: Path) -> None:
        write_scifact(tmp_path, "q1\t0\td1\t2\n")

        assert load_judgments(tmp_path) == {"q1": {"d1": 2}}

    def test_reads_requested_split(self, tmp_path: Path) -> None:
        write_scifact(tmp_path, "q1\td1\t1\n", split="train")
        write_scifact(tmp_path, "q2\td2\t1\n", split="test")

        assert load_judgments(tmp_path, "train") == {"q1": {"d1": 1}}
        assert load_judgments(tmp_path, "test") == {"q2": {"d2": 1}}

    def test_skips_blank_lines(self, tmp_path: Path) -> None:
        write_scifact(tmp_path, "q1\td1\t1\n\n\t\n")

        assert load_judgments(tmp_path) == {"q1": {"d1": 1}}

    @pytest.mark.parametrize(
        ("qrels", "message"),
        [
            ("q1\td1\n", "Expected 3 or 4 columns"),
            ("q1\td1\tabc\n", "invalid literal"),
            ("q1\td1\t-1\n", "Negative relevance grade"),
            ("\td1\t1\n", "Empty query or document ID"),
            ("q1\td1\t1\nq1\td1\t1\n", "Duplicate judgment"),
        ],
        ids=["too-few-columns", "non-integer-grade", "negative-grade", "empty-id", "duplicate"],
    )
    def test_invalid_rows_raise_with_line_number(self, tmp_path: Path, qrels: str, message: str) -> None:
        write_scifact(tmp_path, qrels)

        with pytest.raises(ValueError, match=message) as error:
            load_judgments(tmp_path)
        assert "train.tsv:" in str(error.value)


class TestLoadScifact:
    def test_builds_validated_dataset(self, tmp_path: Path) -> None:
        write_scifact(tmp_path, "query-id\tcorpus-id\tscore\nq1\td1\t1\n")

        dataset = load_scifact(tmp_path)

        assert dataset.name == "scifact"
        assert [d.id for d in dataset.documents] == ["d1", "d2"]
        assert dataset.documents_by_id["d2"].content == "second"
        assert dataset.queries_by_id["q1"].text == "query one"
        assert dataset.judgments == {"q1": {"d1": 1}}
        assert [q.id for q in dataset.judged_queries] == ["q1"]

    def test_judgment_for_unknown_document_is_rejected(self, tmp_path: Path) -> None:
        write_scifact(tmp_path, "q1\tmissing\t1\n")

        with pytest.raises(ValueError, match="unknown documents"):
            load_scifact(tmp_path)
