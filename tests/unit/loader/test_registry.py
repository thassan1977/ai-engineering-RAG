
from types import MappingProxyType

import pytest

from rag.loaders.corpus_loader import CorpusLoader
from rag.loaders.kubernetes_loader import KubernetesLoader
from rag.loaders.loader_registry import (
    CORPUS_LOADERS,
    create_corpus_loader,
    registered_corpora,
)
from rag.loaders.scifact_loader import SciFactLoader


class TestCorpusRegistry:

    def test_registered_corpora(self) -> None:
        assert registered_corpora() == (
            "kubernetes",
            "scifact",
        )

    @pytest.mark.parametrize(
        ("name", "expected_type"),
        [
            ("scifact", SciFactLoader),
            ("kubernetes", KubernetesLoader),
        ],
    )
    def test_creates_correct_loader(
        self,
        name: str,
        expected_type: type[CorpusLoader],
    ) -> None:
        loader = create_corpus_loader(name)

        assert isinstance(loader, expected_type)

    @pytest.mark.parametrize(
        "name",
        [
            "SCIFACT",
            "SciFact",
            "scifact",
            "KUBERNETES",
            "Kubernetes",
        ],
    )
    def test_name_is_case_insensitive(
        self,
        name: str,
    ) -> None:
        loader = create_corpus_loader(name)

        assert loader.name == name.lower()

    def test_factory_creates_new_instances(self) -> None:
        first = create_corpus_loader("scifact")
        second = create_corpus_loader("scifact")

        assert first is not second
        assert type(first) is type(second)

    @pytest.mark.parametrize(
        "name",
        ["", " "],
    )
    def test_empty_corpus_name_raises_error(self, name: str) -> None:
        with pytest.raises(
            ValueError,
            match="Corpus name cannot be empty",
        ):
            create_corpus_loader(name)


    @pytest.mark.parametrize(
        "name",
        ["unknown", "beir", "invalid"],
    )
    def test_unknown_corpus_raises_error(self, name: str) -> None:
        with pytest.raises(
            ValueError,
            match="Unsupported corpus",
        ):
            create_corpus_loader(name)
    def test_registry_is_read_only(self) -> None:
        assert isinstance(CORPUS_LOADERS, MappingProxyType)

        with pytest.raises(TypeError):
            CORPUS_LOADERS["new"] = SciFactLoader  # type: ignore[index]

    def test_registry_contains_only_loader_classes(self) -> None:
        assert all(
            isinstance(loader_class, type)
            and issubclass(loader_class, CorpusLoader)
            for loader_class in CORPUS_LOADERS.values()
        )
