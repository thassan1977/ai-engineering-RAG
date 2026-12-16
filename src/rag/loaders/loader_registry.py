
from types import MappingProxyType

from rag.loaders.corpus_loader import CorpusLoader
from rag.loaders.scifact_loader import SciFactLoader
from rag.loaders.kubernetes_loader import KubernetesLoader


_LOADER_CLASSES: dict[str, type[CorpusLoader]] = {
    "scifact": SciFactLoader,
    "kubernetes": KubernetesLoader,
}

CORPUS_LOADERS = MappingProxyType(_LOADER_CLASSES)


def create_corpus_loader(name: str) -> CorpusLoader:
    """
    Create a corpus loader by its registered name.
    """
    normalized_name = name.strip().lower()

    if not normalized_name:
        raise ValueError("Corpus name cannot be empty")

    loader_class = CORPUS_LOADERS.get(normalized_name)

    if loader_class is None:
        supported = ", ".join(sorted(CORPUS_LOADERS))

        raise ValueError(
            f"Unsupported corpus '{name}'. "
            f"Supported corpora: {supported}"
        )

    return loader_class()


def registered_corpora() -> tuple[str, ...]:
    """Return registered corpus names in deterministic order."""
    return tuple(sorted(CORPUS_LOADERS))
