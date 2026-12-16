
import datetime
import hashlib
from pathlib import Path

from rag.loaders.corpus_loader import (
    CorpusLoadError,
    CorpusLoader,
    LoadIssue,
)
from rag.model.document import Document, compute_content_hash


SUPPORTED_EXTENSIONS = {".md", ".markdown"}


class KubernetesLoader(CorpusLoader):
    """Ingest Kubernetes documentation into RAG documents."""

    @property
    def name(self) -> str:
        return "kubernetes"

    def load_corpus(
        self,
        root: Path,
    ) -> tuple[list[Document], list[LoadIssue]]:

        if not root.exists():
            raise CorpusLoadError(
                f"Kubernetes corpus does not exist: {root}"
            )

        if not root.is_dir():
            raise CorpusLoadError(
                f"Kubernetes corpus root is not a directory: {root}"
            )

        documents: list[Document] = []
        issues: list[LoadIssue] = []

        try:
            files = sorted(
                path
                for path in root.rglob("*")
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_EXTENSIONS
            )

        except OSError as exc:
            raise CorpusLoadError(
                f"Failed discovering Kubernetes documents: {exc}"
            ) from exc

        if not files:
            issues.append(
                LoadIssue(
                    source=str(root),
                    message="No supported Markdown documents found",
                )
            )

        seen_ids: set[str] = set()

        for path in files:
            try:
                # Avoid ingesting files outside the corpus root
                resolved_path = path.resolve(strict=True)
                resolved_root = root.resolve(strict=True)

                if not resolved_path.is_relative_to(resolved_root):
                    issues.append(
                        LoadIssue(
                            source=str(path),
                            message="File resolves outside corpus root",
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

                relative_path = path.relative_to(root).as_posix()

                document_id = hashlib.sha256(
                    relative_path.encode("utf-8")
                ).hexdigest()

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
                    url=None,
                    metadata={
                        "path": relative_path,
                        "format": "markdown",
                    },
                    content_hash=compute_content_hash(content),
                    ingested_at=datetime.datetime.now(
                        datetime.UTC
                    ),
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
