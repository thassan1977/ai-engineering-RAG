
from pathlib import Path

import pytest

from rag.loaders.corpus_loader import CorpusLoadError
from rag.loaders.kubernetes_loader import KubernetesLoader
from rag.model.document import Document, compute_content_hash


class TestKubernetesLoader:

    @pytest.fixture
    def loader(self) -> KubernetesLoader:
        return KubernetesLoader()

    @pytest.fixture
    def corpus_root(self, tmp_path: Path) -> Path:
        root = tmp_path / "kubernetes"

        (root / "concepts").mkdir(parents=True)
        (root / "tasks").mkdir(parents=True)

        (root / "concepts" / "architecture.md").write_text(
            "# Kubernetes Architecture\n\n"
            "Kubernetes is a container orchestration platform.",
            encoding="utf-8",
        )

        (root / "tasks" / "networking.md").write_text(
            "# Networking\n\n"
            "Kubernetes provides networking capabilities.",
            encoding="utf-8",
        )

        return root

    def test_loader_name(
        self,
        loader: KubernetesLoader,
    ) -> None:
        assert loader.name == "kubernetes"

    def test_loads_markdown_documents(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        documents, issues = loader.load_corpus(corpus_root)

        assert len(documents) == 2
        assert issues == []

        assert all(
            isinstance(document, Document)
            for document in documents
        )

    def test_loads_nested_directories(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        nested = corpus_root / "concepts" / "advanced"

        nested.mkdir()

        (nested / "scheduling.md").write_text(
            "# Scheduling\n\nPod scheduling documentation.",
            encoding="utf-8",
        )

        documents, issues = loader.load_corpus(corpus_root)

        assert len(documents) == 3
        assert issues == []

    def test_document_source_is_kubernetes(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        documents, _ = loader.load_corpus(corpus_root)

        assert all(
            document.source == "kubernetes"
            for document in documents
        )

    def test_document_title_is_extracted(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        documents, _ = loader.load_corpus(corpus_root)

        document = next(
            doc for doc in documents
            if doc.metadata["path"] == "concepts/architecture.md"
        )

        assert document.title == "Kubernetes Architecture"

    def test_document_title_uses_filename_fallback(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        path = corpus_root / "concepts" / "no-heading.md"

        path.write_text(
            "Documentation without a heading.",
            encoding="utf-8",
        )

        documents, _ = loader.load_corpus(corpus_root)

        document = next(
            doc for doc in documents
            if doc.metadata["path"] == "concepts/no-heading.md"
        )

        assert document.title == "no-heading"

    def test_document_content_is_preserved(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        expected = (
            "# Kubernetes Architecture\n\n"
            "Kubernetes is a container orchestration platform."
        )

        documents, _ = loader.load_corpus(corpus_root)

        document = next(
            doc for doc in documents
            if doc.metadata["path"] == "concepts/architecture.md"
        )

        assert document.content == expected

    def test_document_content_hash_is_computed(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        documents, _ = loader.load_corpus(corpus_root)

        document = next(
            doc for doc in documents
            if doc.metadata["path"] == "concepts/architecture.md"
        )

        assert document.content_hash == compute_content_hash(
            document.content
        )

    def test_document_metadata_contains_relative_path(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        documents, _ = loader.load_corpus(corpus_root)

        document = next(
            doc for doc in documents
            if doc.metadata["path"] == "concepts/architecture.md"
        )

        assert document.metadata == {
            "path": "concepts/architecture.md",
            "format": "markdown",
        }

    def test_document_ids_are_deterministic(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        first_documents, _ = loader.load_corpus(corpus_root)
        second_documents, _ = loader.load_corpus(corpus_root)

        first_ids = {
            document.metadata["path"]: document.id
            for document in first_documents
        }

        second_ids = {
            document.metadata["path"]: document.id
            for document in second_documents
        }

        assert first_ids == second_ids

    def test_document_ids_are_unique(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        documents, _ = loader.load_corpus(corpus_root)

        ids = [document.id for document in documents]

        assert len(ids) == len(set(ids))

    def test_documents_are_loaded_in_deterministic_order(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        documents, _ = loader.load_corpus(corpus_root)

        paths = [
            document.metadata["path"]
            for document in documents
        ]

        assert paths == sorted(paths)

    def test_unsupported_files_are_ignored(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "config.yaml").write_text(
            "apiVersion: v1",
            encoding="utf-8",
        )

        (corpus_root / "concepts" / "notes.txt").write_text(
            "Plain text",
            encoding="utf-8",
        )

        documents, issues = loader.load_corpus(corpus_root)

        assert len(documents) == 2
        assert issues == []

    def test_markdown_extension_is_case_insensitive(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "UPPER.MD").write_text(
            "# Uppercase extension",
            encoding="utf-8",
        )

        documents, issues = loader.load_corpus(corpus_root)

        assert len(documents) == 3
        assert issues == []

    def test_empty_document_produces_issue(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "empty.md").write_text(
            "   \n  ",
            encoding="utf-8",
        )

        documents, issues = loader.load_corpus(corpus_root)

        assert len(documents) == 2
        assert len(issues) == 1

        assert issues[0].source.endswith("empty.md")
        assert "empty" in issues[0].message.lower()

    def test_invalid_utf8_produces_issue(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        path = corpus_root / "concepts" / "invalid.md"

        path.write_bytes(b"\xff\xfe\xfa")

        documents, issues = loader.load_corpus(corpus_root)

        assert len(documents) == 2
        assert len(issues) == 1

        assert issues[0].source.endswith("invalid.md")

    def test_empty_corpus_returns_issue(
        self,
        loader: KubernetesLoader,
        tmp_path: Path,
    ) -> None:
        root = tmp_path / "empty"
        root.mkdir()

        documents, issues = loader.load_corpus(root)

        assert documents == []
        assert len(issues) == 1
        assert "No supported Markdown" in issues[0].message

    def test_missing_root_raises_error(
        self,
        loader: KubernetesLoader,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(CorpusLoadError):
            loader.load_corpus(tmp_path / "missing")

    def test_root_file_raises_error(
        self,
        loader: KubernetesLoader,
        tmp_path: Path,
    ) -> None:
        root = tmp_path / "not-a-directory"
        root.write_text("data", encoding="utf-8")

        with pytest.raises(CorpusLoadError):
            loader.load_corpus(root)

    def test_rejects_symlink_file(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
        tmp_path: Path,
    ) -> None:
        external = tmp_path / "external.md"

        external.write_text(
            "# External document",
            encoding="utf-8",
        )

        link = corpus_root / "concepts" / "external.md"

        try:
            link.symlink_to(external)
        except (OSError, NotImplementedError):
            pytest.skip("Symbolic links are not supported")

        documents, issues = loader.load_corpus(corpus_root)

        assert len(documents) == 2
        assert any(
            "outside corpus root" in issue.message
            or "Symbolic links" in issue.message
            for issue in issues
        )
