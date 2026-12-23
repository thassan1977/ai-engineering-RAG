from datetime import date
from pathlib import Path

import pytest

from rag.configs.config import KubernetesRoots, KubernetesSpec
from rag.loaders.corpus_loader import CorpusLoadError
from rag.loaders.kubernetes_loader import KubernetesLoader
from rag.model.document import Document, compute_content_hash


def make_loader(
    root: Path,
    scope: tuple[str, ...] = ("concepts", "tasks"),
    base_url: str | None = None,
) -> KubernetesLoader:
    """Build a loader whose content root is ``root`` with the given scopes.

    ``content`` is ``.`` so relative paths are anchored at ``root`` and keep
    their scope prefix (e.g. ``concepts/...``), mirroring the real manifest.
    """
    spec = KubernetesSpec(
        corpus="kubernetes",
        repository="https://github.com/kubernetes/website",
        commit="deadbeef",
        commit_date=date(2026, 1, 1),
        local_path=root,
        roots=KubernetesRoots(content=".", examples=".", includes="."),
        scope=list(scope),
        base_url=base_url,
    )
    return KubernetesLoader(spec)


class TestKubernetesLoader:
    @pytest.fixture
    def corpus_root(self, tmp_path: Path) -> Path:
        root = tmp_path / "kubernetes"

        (root / "concepts").mkdir(parents=True)
        (root / "tasks").mkdir(parents=True)

        (root / "concepts" / "architecture.md").write_text(
            "# Kubernetes Architecture\n\nKubernetes is a container orchestration platform.",
            encoding="utf-8",
        )

        (root / "tasks" / "networking.md").write_text(
            "# Networking\n\nKubernetes provides networking capabilities.",
            encoding="utf-8",
        )

        return root

    @pytest.fixture
    def loader(self, corpus_root: Path) -> KubernetesLoader:
        return make_loader(corpus_root)

    def test_loader_name(
        self,
        loader: KubernetesLoader,
    ) -> None:
        assert loader.name == "kubernetes"

    def test_loads_markdown_documents(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert issues == []

        assert all(isinstance(document, Document) for document in documents)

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

        documents, issues = loader.load_corpus()

        assert len(documents) == 3
        assert issues == []

    def test_scope_limits_ingestion(
        self,
        corpus_root: Path,
    ) -> None:
        # Only the "concepts" scope is walked, so "tasks" is excluded.
        loader = make_loader(corpus_root, scope=("concepts",))

        documents, issues = loader.load_corpus()

        assert [document.metadata["path"] for document in documents] == ["concepts/architecture.md"]
        assert issues == []

    def test_relative_path_keeps_scope_prefix(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        paths = {document.metadata["path"] for document in documents}

        assert paths == {"concepts/architecture.md", "tasks/networking.md"}

    def test_document_source_is_kubernetes(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        assert all(document.source == "kubernetes" for document in documents)

    def test_document_title_is_extracted(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/architecture.md")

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

        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/no-heading.md")

        assert document.title == "no-heading"

    def test_document_content_is_preserved(
        self,
        loader: KubernetesLoader,
    ) -> None:
        expected = "# Kubernetes Architecture\n\nKubernetes is a container orchestration platform."

        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/architecture.md")

        assert document.content == expected

    def test_document_content_hash_is_computed(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/architecture.md")

        assert document.content_hash == compute_content_hash(document.content)

    def test_document_metadata_contains_relative_path(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/architecture.md")

        assert document.metadata == {
            "path": "concepts/architecture.md",
            "format": "markdown",
        }

    def test_url_is_none_without_base_url(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        assert all(document.url is None for document in documents)

    def test_url_is_built_from_base_url(
        self,
        corpus_root: Path,
    ) -> None:
        loader = make_loader(corpus_root, base_url="https://kubernetes.io")

        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/architecture.md")

        assert document.url == "https://kubernetes.io/docs/concepts/architecture/"

    def test_index_url_drops_index_segment(
        self,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "overview").mkdir()

        (corpus_root / "concepts" / "overview" / "_index.md").write_text(
            "# Overview",
            encoding="utf-8",
        )

        loader = make_loader(corpus_root, base_url="https://kubernetes.io")

        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/overview/_index.md")

        assert document.url == "https://kubernetes.io/docs/concepts/overview/"

    def test_document_ids_are_deterministic(
        self,
        loader: KubernetesLoader,
    ) -> None:
        first_documents, _ = loader.load_corpus()
        second_documents, _ = loader.load_corpus()

        first_ids = {document.metadata["path"]: document.id for document in first_documents}

        second_ids = {document.metadata["path"]: document.id for document in second_documents}

        assert first_ids == second_ids

    def test_document_ids_are_unique(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        ids = [document.id for document in documents]

        assert len(ids) == len(set(ids))

    def test_documents_are_loaded_in_deterministic_order(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        paths = [document.metadata["path"] for document in documents]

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

        documents, issues = loader.load_corpus()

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

        documents, issues = loader.load_corpus()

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

        documents, issues = loader.load_corpus()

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

        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert len(issues) == 1

        assert issues[0].source.endswith("invalid.md")

    def test_empty_scope_returns_issue(
        self,
        tmp_path: Path,
    ) -> None:
        root = tmp_path / "empty"

        (root / "concepts").mkdir(parents=True)

        loader = make_loader(root, scope=("concepts",))

        documents, issues = loader.load_corpus()

        assert documents == []
        assert len(issues) == 1
        assert "No supported Markdown" in issues[0].message

    def test_missing_content_root_raises_error(
        self,
        tmp_path: Path,
    ) -> None:
        loader = make_loader(tmp_path / "missing")

        with pytest.raises(CorpusLoadError):
            loader.load_corpus()

    def test_missing_scope_raises_error(
        self,
        tmp_path: Path,
    ) -> None:
        root = tmp_path / "corpus"
        root.mkdir()

        loader = make_loader(root, scope=("concepts",))

        with pytest.raises(CorpusLoadError):
            loader.load_corpus()

    def test_content_root_file_raises_error(
        self,
        tmp_path: Path,
    ) -> None:
        root = tmp_path / "not-a-directory"
        root.write_text("data", encoding="utf-8")

        loader = make_loader(root)

        with pytest.raises(CorpusLoadError):
            loader.load_corpus()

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

        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert any("outside content root" in issue.message or "Symbolic links" in issue.message for issue in issues)
