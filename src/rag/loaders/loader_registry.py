from types import MappingProxyType

from rag.configs.config import CorpusSpec, KubernetesSpec, ScifactSpec
from rag.loaders.corpus_loader import CorpusLoader
from rag.loaders.kubernetes_loader import KubernetesLoader
from rag.loaders.scifact_loader import SciFactLoader

_LOADER_CLASSES: dict[str, type[CorpusLoader]] = {
    "scifact": SciFactLoader,
    "kubernetes": KubernetesLoader,
}

CORPUS_LOADERS = MappingProxyType(_LOADER_CLASSES)


def build_loader(spec: CorpusSpec) -> CorpusLoader:
    """Create the corpus loader for a validated manifest spec.

    The spec's own type selects the loader, so callers never pass a corpus
    name or per-corpus paths — everything the loader needs is in the spec.
    """
    if isinstance(spec, ScifactSpec):
        return SciFactLoader(spec)

    if isinstance(spec, KubernetesSpec):
        return KubernetesLoader(spec)

    raise ValueError(f"Unsupported corpus spec: {type(spec).__name__}")


def registered_corpora() -> tuple[str, ...]:
    """Return registered corpus names in deterministic order."""
    return tuple(sorted(CORPUS_LOADERS))
