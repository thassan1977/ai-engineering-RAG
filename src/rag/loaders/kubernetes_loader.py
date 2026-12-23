import datetime
import re
from pathlib import Path
from typing import Any

import yaml

from rag.configs.config import KubernetesSpec
from rag.loaders.corpus_loader import (
    CorpusLoader,
    CorpusLoadError,
    LoadIssue,
)
from rag.model.document import Document, compute_content_hash

SUPPORTED_EXTENSIONS = (".markdown", ".md")


class KubernetesLoader(CorpusLoader):
    """Ingest Kubernetes documentation into RAG documents.

    The content root is the base for relative-path / URL computation, while
    ``scope`` selects which subtrees are actually walked. The two are distinct:
    walking ``content_dir / scope`` keeps ingestion to the configured sections,
    and computing paths relative to ``content_dir`` preserves the scope prefix
    (e.g. ``concepts/...``) needed for stable IDs and URLs.

    Each page is processed as: read -> split front matter from body -> clean the
    body -> skip if empty -> hash (title + body) -> build the document.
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
                            kind="outside_root",
                            message="File resolves outside content root",
                        )
                    )
                    continue

                if path.is_symlink():
                    issues.append(
                        LoadIssue(
                            source=str(path),
                            kind="symlink",
                            message="Symbolic links are not supported",
                        )
                    )
                    continue

                raw = path.read_text(encoding="utf-8")
                front_matter, body = _split_front_matter(raw)
                content = _clean_body(body).strip()

                # A front-matter-only page (e.g. a section _index.md) is common
                # and recoverable, not a hard failure.
                if not content:
                    issues.append(
                        LoadIssue(
                            source=str(path),
                            kind="empty_document",
                            message="Document has no body content",
                        )
                    )
                    continue

                # Readable, extension-independent ID. ``_index`` is kept so a
                # section page is distinct from a same-named leaf page.
                document_id = _strip_extension(relative_path)

                if document_id in seen_ids:
                    issues.append(
                        LoadIssue(
                            source=str(path),
                            kind="duplicate_id",
                            message=f"Duplicate document ID: {document_id}",
                        )
                    )
                    continue

                seen_ids.add(document_id)

                title = self._title(front_matter, path.stem)

                document = Document(
                    id=document_id,
                    source=self.name,
                    title=title,
                    url=self._build_url(document_id),
                    metadata=self._metadata(relative_path, front_matter),
                    # Hash title + body so a title-only edit triggers re-ingestion
                    # (the title is part of each chunk downstream).
                    content_hash=compute_content_hash(f"{title}\n{content}"),
                    ingested_at=datetime.datetime.now(datetime.UTC),
                    content=content,
                )

                documents.append(document)

            except (OSError, UnicodeError, ValueError) as exc:
                issues.append(
                    LoadIssue(
                        source=str(path),
                        kind="unreadable",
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

    def _build_url(self, document_id: str) -> str | None:
        """Map a content-relative document ID to its published site URL.

        Hugo rules: drop a trailing ``_index`` segment, lowercase, and publish
        under ``/docs/``. Returns ``None`` when the manifest declares no
        ``base_url``.
        """
        if self._spec.base_url is None:
            return None

        slug = document_id

        if slug == "_index":
            slug = ""
        elif slug.endswith("/_index"):
            slug = slug[: -len("/_index")]

        slug = slug.strip("/").lower()

        base = str(self._spec.base_url).rstrip("/")
        path_part = f"docs/{slug}".rstrip("/")

        return f"{base}/{path_part}/"

    @staticmethod
    def _metadata(relative_path: str, front_matter: dict[str, Any]) -> dict[str, str]:
        """Provenance plus selected front-matter fields.

        ``Document.metadata`` is string-valued, so ``weight`` (an int in Hugo
        front matter) is stored as text; callers that need ordering can parse it.
        """
        metadata = {"path": relative_path, "format": "markdown"}

        content_type = front_matter.get("content_type")
        if isinstance(content_type, str) and content_type.strip():
            metadata["content_type"] = content_type.strip()

        weight = front_matter.get("weight")
        if isinstance(weight, (int, str)) and not isinstance(weight, bool):
            metadata["weight"] = str(weight)

        return metadata

    @staticmethod
    def _title(front_matter: dict[str, Any], fallback: str) -> str:
        """Title from front matter, then the filename.

        The in-body ``#`` heading is deliberately ignored: a ``#`` in a fenced
        code block (e.g. a shell comment) is not a title.
        """
        title = front_matter.get("title")

        if isinstance(title, str) and title.strip():
            return title.strip()

        return fallback


def _strip_extension(relative_path: str) -> str:
    lowered = relative_path.lower()

    for extension in SUPPORTED_EXTENSIONS:
        if lowered.endswith(extension):
            return relative_path[: -len(extension)]

    return relative_path


_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def _clean_body(body: str) -> str:
    """Remove HTML comments outside fenced code blocks.

    Kubernetes pages use ``<!-- ... -->`` markers heavily; left in, a page with
    only markers looks non-empty. Comments inside code fences are preserved,
    since there they are literal sample content.
    """
    out: list[str] = []
    non_code: list[str] = []
    in_fence = False
    fence_marker = ""

    def flush_non_code() -> None:
        if non_code:
            out.append(_HTML_COMMENT_RE.sub("", "".join(non_code)))
            non_code.clear()

    for line in body.splitlines(keepends=True):
        match = _FENCE_RE.match(line)

        if not in_fence and match:
            flush_non_code()
            in_fence = True
            fence_marker = match.group(1)
            out.append(line)
        elif in_fence and match and match.group(1) == fence_marker:
            in_fence = False
            out.append(line)
        elif in_fence:
            out.append(line)
        else:
            non_code.append(line)

    flush_non_code()

    return "".join(out)


def _split_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split a Hugo-style YAML front matter block from the body.

    Returns ``(front_matter, body)``. When there is no well-formed ``---``
    delimited block, the front matter is empty and the body is the whole text.
    """
    lines = text.splitlines(keepends=True)

    if not lines or lines[0].strip() != "---":
        return {}, text

    for index in range(1, len(lines)):
        if lines[index].strip() in ("---", "..."):
            block = "".join(lines[1:index])
            body = "".join(lines[index + 1 :])

            try:
                parsed = yaml.safe_load(block)
            except yaml.YAMLError:
                return {}, text

            front_matter = parsed if isinstance(parsed, dict) else {}

            return front_matter, body

    # Unterminated front matter: treat the whole file as body.
    return {}, text
