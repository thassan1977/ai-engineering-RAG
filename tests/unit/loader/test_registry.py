from datetime import date
from pathlib import Path
from types import MappingProxyType

import pytest

from rag.configs.config import (
    FileRef,
    KubernetesRoots,
    KubernetesSpec,
    ScifactFiles,
    ScifactQrels,
    ScifactSpec,
)
from rag.loaders.corpus_loader import CorpusLoader
from rag.loaders.kubernetes_loader import KubernetesLoader
from rag.loaders.loader_registry import (
    CORPUS_LOADERS,
    build_loader,
    registered_corpora,
)
from rag.loaders.scifact_loader import SciFactLoader

DUMMY_SHA = "0" * 64


def scifact_spec(root: Path) -> ScifactSpec:
    return ScifactSpec(
        corpus="scifact",
        repository="https://example.com/scifact.zip",
        commit_date=date(2026, 1, 1),
        local_path=root,
        files=ScifactFiles(
            corpus=FileRef(path="corpus.jsonl", sha256=DUMMY_SHA),
            queries=FileRef(path="queries.jsonl", sha256=DUMMY_SHA),
            qrels=ScifactQrels(
                train=FileRef(path="qrels/train.tsv", sha256=DUMMY_SHA),
                test=FileRef(path="qrels/test.tsv", sha256=DUMMY_SHA),
            ),
        ),
    )


def kubernetes_spec(root: Path) -> KubernetesSpec:
    return KubernetesSpec(
        corpus="kubernetes",
        repository="https://github.com/kubernetes/website",
        commit="deadbeef",
        commit_date=date(2026, 1, 1),
        local_path=root,
        roots=KubernetesRoots(content=".", examples=".", includes="."),
        scope=["concepts"],
    )


class TestCorpusRegistry:
    def test_registered_corpora(self) -> None:
        assert registered_corpora() == (
            "kubernetes",
            "scifact",
        )

    def test_builds_scifact_loader(self, tmp_path: Path) -> None:
        loader = build_loader(scifact_spec(tmp_path))

        assert isinstance(loader, SciFactLoader)
        assert loader.name == "scifact"

    def test_builds_kubernetes_loader(self, tmp_path: Path) -> None:
        loader = build_loader(kubernetes_spec(tmp_path))

        assert isinstance(loader, KubernetesLoader)
        assert loader.name == "kubernetes"

    def test_loader_is_bound_to_spec(self, tmp_path: Path) -> None:
        spec = scifact_spec(tmp_path)

        loader = build_loader(spec)

        assert loader.spec is spec

    def test_factory_creates_new_instances(self, tmp_path: Path) -> None:
        spec = scifact_spec(tmp_path)

        first = build_loader(spec)
        second = build_loader(spec)

        assert first is not second
        assert type(first) is type(second)

    def test_registry_is_read_only(self) -> None:
        assert isinstance(CORPUS_LOADERS, MappingProxyType)

        with pytest.raises(TypeError):
            CORPUS_LOADERS["new"] = SciFactLoader  # type: ignore[index]

    def test_registry_contains_only_loader_classes(self) -> None:
        assert all(
            isinstance(loader_class, type) and issubclass(loader_class, CorpusLoader)
            for loader_class in CORPUS_LOADERS.values()
        )
