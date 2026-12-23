from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from rag.model.document import Document

IssueKind = Literal[
    "malformed_record",      # a structured record failed to parse/validate
    "invalid_front_matter",  # front matter was unparseable, not a mapping, or had a bad field
    "empty_document",        # no content after cleaning (e.g. front-matter-only page)
    "duplicate_id",          # two sources resolved to the same document ID
    "symlink",               # symlinks are not followed
    "outside_root",          # a path resolved outside the corpus root
    "unreadable",            # an OS/decoding error while reading a file
    "unknown_shortcode",     # an unrecognised shortcode (reserved for shortcode handling)
]


@dataclass(frozen=True, slots=True)
class LoadIssue:
    """A recoverable issue encountered during corpus ingestion.

    ``kind`` is a stable tag for programmatic grouping; ``message`` is the
    human-readable detail (and should name the offending item, e.g. an unknown
    shortcode's name).
    """

    source: str
    kind: IssueKind
    message: str
    line_number: int | None = None


class CorpusLoadError(Exception):
    """Raised when a corpus cannot be loaded safely."""


class CorpusLoader(ABC):
    """Contract for all corpus document loaders."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique corpus identifier."""
        ...

    @abstractmethod
    def load_corpus(self) -> tuple[list[Document], list[LoadIssue]]:
        """
        Load documents for the corpus this loader was configured with.

        Where the corpus lives (root, scope, file layout) comes from the
        loader's manifest spec, not from a caller-supplied path.

        Fatal errors raise CorpusLoadError.
        Recoverable errors are returned as LoadIssue objects.
        """
        ...
