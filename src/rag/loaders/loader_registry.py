from rag.configs.config import CorpusSpec, KubernetesSpec, ScifactSpec
from rag.loaders.corpus_loader import CorpusLoader
from rag.loaders.kubernetes_loader import KubernetesLoader
from rag.loaders.scifact_loader import SciFactLoader


def build_loader(spec: CorpusSpec) -> CorpusLoader:
    """Create the corpus loader for a validated manifest spec.

    The spec's own type selects the loader, so this is the single place that
    maps a corpus to its loader — adding a corpus means adding its spec to the
    ``CorpusSpec`` union and one branch here.
    """
    if isinstance(spec, ScifactSpec):
        return SciFactLoader(spec)

    if isinstance(spec, KubernetesSpec):
        return KubernetesLoader(spec)

    raise ValueError(f"Unsupported corpus spec: {type(spec).__name__}")
