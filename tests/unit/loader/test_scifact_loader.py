import json
from pathlib import Path

import pytest

from rag.loaders.scifact_loader import load_jsonl, to_document, to_query
from rag.model.document import Document
from rag.model.query import Query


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

    def test_load_real_documents(self) -> None:
        corpus_file = Path(__file__).parent.parent.parent.parent / "data" / "scifact" / "corpus.jsonl"
        documents = load_jsonl(corpus_file, to_document)
        assert len(documents) == 5183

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
