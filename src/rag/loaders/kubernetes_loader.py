import datetime
import hashlib
from pathlib import Path

from rag.configs.config import KubernetesSpec
from rag.loaders.corpus_loader import (
    CorpusLoader,
    CorpusLoadError,
    LoadIssue,
)
from rag.model.document import Document, compute_content_hash

SUPPORTED_EXTENSIONS = {".md", ".markdown"}


class KubernetesLoader(CorpusLoader):
    """Ingest Kubernetes documentation into RAG documents.

    The content root is the base for relative-path / URL computation, while
    ``scope`` selects which subtrees are actually walked. The two are distinct:
    walking ``content_dir / scope`` keeps ingestion to the configured sections,
    and computing paths relative to ``content_dir`` preserves the scope prefix
    (e.g. ``concepts/...``) needed for stable IDs and URLs.
    """

    def __init__(self, spec: KubernetesSpec) -> None:
        self._spec = spec

    @property
    def name(self) -> str:
        return "kubernetes"

    @property
    def spec(self) -> KubernetesSpec:
        return self._spec

    def load_corpus(self) -> tuple[list[Document], list[LoadIssue]]:
        content_dir = self._spec.content_dir

        if not content_dir.exists():
            raise CorpusLoadError(f"Kubernetes content root does not exist: {content_dir}")

        if not content_dir.is_dir():
            raise CorpusLoadError(f"Kubernetes content root is not a directory: {content_dir}")

        resolved_content = content_dir.resolve(strict=True)

        candidates = self._discover(content_dir)

        documents: list[Document] = []
        issues: list[LoadIssue] = []

        seen_ids: set[str] = set()

        for relative_path, path in candidates:
            try:
                # Avoid ingesting files that resolve outside the content root
                resolved_path = path.resolve(strict=True)

                if not resolved_path.is_relative_to(resolved_content):
                    issues.append(
                        LoadIssue(
                            source=str(path),
                            message="File resolves outside content root",
                        )
                    )
                    continue

                if path.is_symlink():
                    issues.append(
                        LoadIssue(
                            source=str(path),
                            message="Symbolic links are not supported",
                        )
                    )
                    continue

                content = path.read_text(encoding="utf-8")

                if not content.strip():
                    issues.append(
                        LoadIssue(
                            source=str(path),
                            message="Document is empty",
                        )
                    )
                    continue

                document_id = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()

                if document_id in seen_ids:
                    issues.append(
                        LoadIssue(
                            source=str(path),
                            message="Duplicate document ID",
                        )
                    )
                    continue

                seen_ids.add(document_id)

                title = self._extract_title(
                    content,
                    path.stem,
                )

                document = Document(
                    id=document_id,
                    source=self.name,
                    title=title,
                    url=self._build_url(relative_path),
                    metadata={
                        "path": relative_path,
                        "format": "markdown",
                    },
                    content_hash=compute_content_hash(content),
                    ingested_at=datetime.datetime.now(datetime.UTC),
                    content=content,
                )

                documents.append(document)

            except (OSError, UnicodeError, ValueError) as exc:
                issues.append(
                    LoadIssue(
                        source=str(path),
                        message=str(exc),
                    )
                )

        return documents, issues

    def _discover(self, content_dir: Path) -> list[tuple[str, Path]]:
        """Collect (relative_path, path) pairs across every configured scope.

        Relative paths are anchored at ``content_dir`` (not the scope dir) so the
        scope prefix is preserved. Results are de-duplicated and globally sorted
        for deterministic ingestion order.
        """
        discovered: dict[str, Path] = {}

        for scope in self._spec.scope:
            scope_dir = content_dir / scope

            # A configured scope that does not exist is a manifest/config error.
            if not scope_dir.is_dir():
                raise CorpusLoadError(f"Kubernetes scope not found: {scope_dir}")

            found_in_scope = 0

            try:
                for path in scope_dir.rglob("*"):
                    if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                        continue

                    relative_path = path.relative_to(content_dir).as_posix()
                    discovered[relative_path] = path
                    found_in_scope += 1

            except OSError as exc:
                raise CorpusLoadError(f"Failed discovering Kubernetes documents: {exc}") from exc

            # A configured scope that yields no documents is also a config error.
            if found_in_scope == 0:
                raise CorpusLoadError(f"Kubernetes scope has no documents: {scope_dir}")

        return sorted(discovered.items())

    def _build_url(self, relative_path: str) -> str | None:
        """Map a content-relative markdown path to its published site URL.

        Hugo rules: drop the extension, drop a trailing ``_index`` segment,
        lowercase, and publish under ``/docs/``. Returns ``None`` when the
        manifest declares no ``base_url``.
        """
        if self._spec.base_url is None:
            return None

        slug = relative_path

        for extension in (".markdown", ".md"):
            if slug.endswith(extension):
                slug = slug[: -len(extension)]
                break

        if slug == "_index":
            slug = ""
        elif slug.endswith("/_index"):
            slug = slug[: -len("/_index")]

        slug = slug.strip("/").lower()

        base = str(self._spec.base_url).rstrip("/")
        path_part = f"docs/{slug}".rstrip("/")

        return f"{base}/{path_part}/"

    @staticmethod
    def _extract_title(
        content: str,
        fallback: str,
    ) -> str:
        for line in content.splitlines():
            stripped = line.strip()

            if stripped.startswith("#"):
                title = stripped.lstrip("#").strip()

                if title:
                    return title

        return fallback
