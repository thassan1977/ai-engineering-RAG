from datetime import date
from pathlib import Path

import pytest

from rag.configs.config import KubernetesRoots, KubernetesSpec
from rag.loaders.corpus_loader import CorpusLoadError
from rag.loaders.kubernetes_loader import KubernetesLoader
from rag.model.document import Document, compute_content_hash

ARCHITECTURE = "---\ntitle: Kubernetes Architecture\n---\n\nKubernetes is a container orchestration platform."
NETWORKING = "---\ntitle: Networking\n---\n\nKubernetes provides networking capabilities."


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

        (root / "concepts" / "architecture.md").write_text(ARCHITECTURE, encoding="utf-8")
        (root / "tasks" / "networking.md").write_text(NETWORKING, encoding="utf-8")

        return root

    @pytest.fixture
    def loader(self, corpus_root: Path) -> KubernetesLoader:
        return make_loader(corpus_root)

    def architecture(self, documents: list[Document]) -> Document:
        return next(doc for doc in documents if doc.metadata["path"] == "concepts/architecture.md")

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
            "Pod scheduling documentation.",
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

    def test_title_from_front_matter(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        assert self.architecture(documents).title == "Kubernetes Architecture"

    def test_title_uses_filename_fallback(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "no-front-matter.md").write_text(
            "Documentation without front matter.",
            encoding="utf-8",
        )

        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/no-front-matter.md")

        assert document.title == "no-front-matter"

    def test_title_ignores_body_heading(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        # A "#" inside a fenced code block (a shell comment) must not be a title.
        (corpus_root / "concepts" / "run-pod.md").write_text(
            "```bash\n# create the pod\nkubectl run nginx --image=nginx\n```",
            encoding="utf-8",
        )

        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/run-pod.md")

        assert document.title == "run-pod"

    def test_document_content_excludes_front_matter(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        assert self.architecture(documents).content == "Kubernetes is a container orchestration platform."

    def test_document_content_hash_covers_title_and_body(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        document = self.architecture(documents)

        assert document.content_hash == compute_content_hash(f"{document.title}\n{document.content}")

    def test_title_only_edit_changes_hash(
        self,
        corpus_root: Path,
    ) -> None:
        body = "Shared body content."

        (corpus_root / "concepts" / "a.md").write_text(f"---\ntitle: Alpha\n---\n\n{body}", encoding="utf-8")
        (corpus_root / "concepts" / "b.md").write_text(f"---\ntitle: Beta\n---\n\n{body}", encoding="utf-8")

        documents, _ = make_loader(corpus_root, scope=("concepts",)).load_corpus()

        hashes = {doc.metadata["path"]: doc.content_hash for doc in documents}

        assert hashes["concepts/a.md"] != hashes["concepts/b.md"]

    def test_id_is_readable_path_without_extension(
        self,
        loader: KubernetesLoader,
    ) -> None:
        documents, _ = loader.load_corpus()

        assert self.architecture(documents).id == "concepts/architecture"

    def test_id_keeps_index_segment(
        self,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "overview").mkdir()
        (corpus_root / "concepts" / "overview" / "_index.md").write_text(
            "---\ntitle: Overview\n---\n\nSection landing page.",
            encoding="utf-8",
        )

        documents, _ = make_loader(corpus_root, scope=("concepts",)).load_corpus()

        ids = {doc.id for doc in documents}

        assert "concepts/overview/_index" in ids

    def test_duplicate_id_across_extensions_is_reported(
        self,
        corpus_root: Path,
    ) -> None:
        # foo.md and foo.markdown collapse to the same extension-free ID.
        (corpus_root / "concepts" / "foo.md").write_text("First.", encoding="utf-8")
        (corpus_root / "concepts" / "foo.markdown").write_text("Second.", encoding="utf-8")

        documents, issues = make_loader(corpus_root, scope=("concepts",)).load_corpus()

        ids = [doc.id for doc in documents]

        assert ids.count("concepts/foo") == 1
        assert any(issue.kind == "duplicate_id" for issue in issues)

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

        assert self.architecture(documents).url == "https://kubernetes.io/docs/concepts/architecture/"

    def test_index_url_drops_index_segment(
        self,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "overview").mkdir()
        (corpus_root / "concepts" / "overview" / "_index.md").write_text(
            "---\ntitle: Overview\n---\n\nSection landing page.",
            encoding="utf-8",
        )

        loader = make_loader(corpus_root, scope=("concepts",), base_url="https://kubernetes.io")

        documents, _ = loader.load_corpus()

        document = next(doc for doc in documents if doc.id == "concepts/overview/_index")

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
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "UPPER.MD").write_text(
            "Uppercase extension body.",
            encoding="utf-8",
        )

        loader = make_loader(corpus_root, base_url="https://kubernetes.io")

        documents, issues = loader.load_corpus()

        assert len(documents) == 3
        assert issues == []

        # The uppercase extension is stripped from both the ID and the URL.
        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/UPPER.MD")

        assert document.id == "concepts/UPPER"
        assert document.url == "https://kubernetes.io/docs/concepts/upper/"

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
        assert issues[0].kind == "empty_document"
        assert issues[0].source.endswith("empty.md")

    def test_front_matter_only_index_reports_issue(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        # A section _index.md with only front matter is common and recoverable.
        (corpus_root / "concepts" / "section").mkdir()
        (corpus_root / "concepts" / "section" / "_index.md").write_text(
            "---\ntitle: Section\n---\n",
            encoding="utf-8",
        )

        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert any(issue.kind == "empty_document" and issue.source.endswith("_index.md") for issue in issues)

    def test_comment_only_page_is_flagged_empty(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        # Kubernetes pages use <!-- overview --> / <!-- body --> markers; a page
        # with only markers has no real content.
        (corpus_root / "concepts" / "markers.md").write_text(
            "<!-- overview -->\n\n<!-- body -->\n",
            encoding="utf-8",
        )

        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert any(issue.kind == "empty_document" and issue.source.endswith("markers.md") for issue in issues)

    def test_comments_inside_code_blocks_are_preserved(
        self,
        corpus_root: Path,
    ) -> None:
        body = "Intro paragraph.\n\n```html\n<!-- keep me -->\n```"

        (corpus_root / "concepts" / "sample.md").write_text(
            f"---\ntitle: Sample\n---\n\n{body}",
            encoding="utf-8",
        )

        documents, _ = make_loader(corpus_root, scope=("concepts",)).load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/sample.md")

        assert "<!-- keep me -->" in document.content

    def test_front_matter_fields_are_stored_in_metadata(
        self,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "typed.md").write_text(
            "---\ntitle: Typed\ncontent_type: concept\nweight: 40\n---\n\nBody.",
            encoding="utf-8",
        )

        documents, _ = make_loader(corpus_root, scope=("concepts",)).load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/typed.md")

        assert document.metadata["content_type"] == "concept"
        assert document.metadata["weight"] == "40"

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
        assert issues[0].kind == "unreadable"
        assert issues[0].source.endswith("invalid.md")

    def test_empty_scope_raises_error(
        self,
        tmp_path: Path,
    ) -> None:
        root = tmp_path / "empty"

        (root / "concepts").mkdir(parents=True)

        loader = make_loader(root, scope=("concepts",))

        with pytest.raises(CorpusLoadError, match="no documents"):
            loader.load_corpus()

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

    def test_invalid_yaml_front_matter_is_reported_and_skipped(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "broken.md").write_text(
            "---\ntitle: [unterminated\n---\n\nBody text.",
            encoding="utf-8",
        )

        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert any(issue.kind == "invalid_front_matter" and issue.source.endswith("broken.md") for issue in issues)

    def test_unterminated_front_matter_is_reported_and_skipped(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "open.md").write_text(
            "---\ntitle: No Close\n\nBody with no closing delimiter.",
            encoding="utf-8",
        )

        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert any(
            issue.kind == "invalid_front_matter" and "unterminated" in issue.message for issue in issues
        )

    def test_non_mapping_front_matter_is_reported_and_skipped(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "list.md").write_text(
            "---\n- a\n- b\n---\n\nBody text.",
            encoding="utf-8",
        )

        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert any(
            issue.kind == "invalid_front_matter" and "mapping" in issue.message for issue in issues
        )

    def test_numeric_title_is_reported_but_page_ingested(
        self,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "numeric.md").write_text(
            "---\ntitle: 42\n---\n\nBody text.",
            encoding="utf-8",
        )

        documents, issues = make_loader(corpus_root, scope=("concepts",)).load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/numeric.md")

        # Page is ingested with the filename fallback, and the problem is flagged.
        assert document.title == "numeric"
        assert any(
            issue.kind == "invalid_front_matter" and issue.source.endswith("numeric.md") for issue in issues
        )

    def test_missing_title_is_not_an_issue(
        self,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "untitled.md").write_text(
            "---\ncontent_type: concept\n---\n\nBody text.",
            encoding="utf-8",
        )

        documents, issues = make_loader(corpus_root, scope=("concepts",)).load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/untitled.md")

        assert document.title == "untitled"
        assert not any(issue.kind == "invalid_front_matter" for issue in issues)

    def test_byte_order_mark_does_not_hide_front_matter(
        self,
        corpus_root: Path,
    ) -> None:
        (corpus_root / "concepts" / "bom.md").write_text(
            "---\ntitle: BOM Title\n---\n\nBody text.",
            encoding="utf-8-sig",
        )

        documents, issues = make_loader(corpus_root, scope=("concepts",)).load_corpus()

        document = next(doc for doc in documents if doc.metadata["path"] == "concepts/bom.md")

        assert document.title == "BOM Title"
        assert document.content == "Body text."
        assert not any(issue.kind == "invalid_front_matter" for issue in issues)

    def test_rejects_symlink_file(
        self,
        loader: KubernetesLoader,
        corpus_root: Path,
        tmp_path: Path,
    ) -> None:
        external = tmp_path / "external.md"

        external.write_text(
            "External document body.",
            encoding="utf-8",
        )

        link = corpus_root / "concepts" / "external.md"

        try:
            link.symlink_to(external)
        except (OSError, NotImplementedError):
            pytest.skip("Symbolic links are not supported")

        documents, issues = loader.load_corpus()

        assert len(documents) == 2
        assert any(issue.kind in ("symlink", "outside_root") for issue in issues)
