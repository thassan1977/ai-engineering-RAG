from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.configs.config import (
    KubernetesRoots,
    KubernetesSpec,
    ScifactSpec,
    load_manifest,
)

MANIFESTS = Path(__file__).parent.parent.parent.parent / "manifests"


def kubernetes_spec(scope: list[str]) -> KubernetesSpec:
    return KubernetesSpec(
        corpus="kubernetes",
        repository="https://github.com/kubernetes/website",
        commit="deadbeef",
        commit_date=date(2026, 1, 1),
        local_path=Path("data/k8s"),
        roots=KubernetesRoots(content="content/en/docs", examples="x", includes="y"),
        scope=scope,
    )


class TestLoadManifest:
    def test_scifact_manifest_validates(self) -> None:
        manifest = load_manifest(MANIFESTS / "scifact.yaml")

        assert isinstance(manifest.source, ScifactSpec)
        assert manifest.source.corpus == "scifact"
        assert manifest.source.corpus_path == Path("data/scifact/corpus.jsonl")

    def test_kubernetes_manifest_validates(self) -> None:
        manifest = load_manifest(MANIFESTS / "kubernetes.yaml")

        assert isinstance(manifest.source, KubernetesSpec)
        assert manifest.source.corpus == "kubernetes"
        assert manifest.source.scope_dirs() == [
            Path("data/kubernetes-website/content/en/docs/concepts"),
        ]

    def test_missing_manifest_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_manifest(tmp_path / "nope.yaml")

    def test_unknown_key_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "m.yaml"
        path.write_text(
            "source:\n"
            "  corpus: scifact\n"
            "  surprise: true\n",
            encoding="utf-8",
        )

        with pytest.raises(ValidationError):
            load_manifest(path)


class TestScopeValidation:
    def test_valid_scope_is_accepted(self) -> None:
        assert kubernetes_spec(["concepts", "tasks"]).scope == ["concepts", "tasks"]

    @pytest.mark.parametrize(
        ("scope", "message"),
        [
            ([""], "must not be empty"),
            (["   "], "must not be empty"),
            (["/concepts"], "must be relative"),
            (["../docs/concepts"], "must not contain"),
            (["concepts/../../etc"], "must not contain"),
        ],
    )
    def test_invalid_scope_is_rejected(self, scope: list[str], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            kubernetes_spec(scope)
