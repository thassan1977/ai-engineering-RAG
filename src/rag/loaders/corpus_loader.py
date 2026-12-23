from abc import ABC, abstractmethod
from dataclasses import dataclass

from rag.model.document import Document


@dataclass(frozen=True, slots=True)
class LoadIssue:
    """A recoverable issue encountered during corpus ingestion."""

    source: str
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
