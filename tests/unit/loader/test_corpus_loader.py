from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from rag.loaders.corpus_loader import (
    CorpusLoader,
    LoadIssue,
)


class TestLoadIssue:
    def test_creates_issue(self) -> None:
        issue = LoadIssue(
            source="corpus.jsonl",
            kind="malformed_record",
            message="Invalid JSON",
            line_number=5,
        )

        assert issue.source == "corpus.jsonl"
        assert issue.kind == "malformed_record"
        assert issue.message == "Invalid JSON"
        assert issue.line_number == 5

    def test_line_number_is_optional(self) -> None:
        issue = LoadIssue(
            source="corpus.jsonl",
            kind="unreadable",
            message="File unreadable",
        )

        assert issue.line_number is None

    def test_issue_is_immutable(self) -> None:
        issue = LoadIssue(
            source="corpus.jsonl",
            kind="malformed_record",
            message="Invalid JSON",
        )

        with pytest.raises(FrozenInstanceError):
            issue.message = "Updated message"  # type: ignore[misc]


class TestCorpusLoader:
    def test_cannot_instantiate_abstract_loader(self) -> None:
        with pytest.raises(TypeError):
            CorpusLoader()  # type: ignore[abstract]

    def test_concrete_loader_must_implement_name(self) -> None:

        class InvalidLoader(CorpusLoader):
            def load_corpus(self, root: Path):
                return [], []

        with pytest.raises(TypeError):
            InvalidLoader()

    def test_concrete_loader_must_implement_load_corpus(self) -> None:

        class InvalidLoader(CorpusLoader):
            @property
            def name(self) -> str:
                return "invalid"

        with pytest.raises(TypeError):
            InvalidLoader()
