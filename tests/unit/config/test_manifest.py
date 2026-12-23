from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from rag.configs.config import (
    CorpusManifest,
    KubernetesRoots,
    KubernetesSpec,
    ScifactSpec,
    load_manifest,
)
from rag.loaders.loader_registry import build_loader

MANIFESTS = Path(__file__).parent.parent.parent.parent / "manifests"
REAL_SCIFACT = Path(__file__).parent.parent.parent.parent / "data" / "scifact"

needs_real_scifact = pytest.mark.skipif(
    not (REAL_SCIFACT / "corpus.jsonl").is_file(),
    reason="SciFact not downloaded to data/scifact",
)

DUMMY_SHA = "0" * 64


def valid_scifact_source() -> dict[str, Any]:
    return {
        "corpus": "scifact",
        "repository": "https://example.com/scifact.zip",
        "commit_date": "2026-01-01",
        "local_path": "data/scifact",
        "files": {
            "corpus": {"path": "corpus.jsonl", "sha256": DUMMY_SHA},
            "queries": {"path": "queries.jsonl", "sha256": DUMMY_SHA},
            "qrels": {
                "train": {"path": "qrels/train.tsv", "sha256": DUMMY_SHA},
                "test": {"path": "qrels/test.tsv", "sha256": DUMMY_SHA},
            },
        },
    }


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

    def test_unknown_key_is_rejected(self) -> None:
        source = valid_scifact_source()

        # The otherwise-valid source must validate, so the only reason the next
        # case fails is the unknown key (not a missing required field).
        CorpusManifest.model_validate({"source": source})

        with pytest.raises(ValidationError, match="surprise"):
            CorpusManifest.model_validate({"source": {**source, "surprise": True}})

    @needs_real_scifact
    def test_real_scifact_manifest_hashes_match_data(self) -> None:
        loader = build_loader(load_manifest(MANIFESTS / "scifact.yaml").source)

        # Raises on any mismatch between declared sha256 and the files on disk.
        loader.verify_file_integrity()  # type: ignore[attr-defined]


class TestScopeValidation:
    def test_valid_scope_is_accepted(self) -> None:
        assert kubernetes_spec(["concepts", "tasks"]).scope == ["concepts", "tasks"]

    @pytest.mark.parametrize(
        ("scope", "message"),
        [
            ([""], "must not be empty"),
            (["   "], "must not be empty"),
            (["."], "content root"),
            (["./"], "content root"),
            (["/concepts"], "must be relative"),
            (["../docs/concepts"], "must not contain"),
            (["concepts/../../etc"], "must not contain"),
        ],
    )
    def test_invalid_scope_is_rejected(self, scope: list[str], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            kubernetes_spec(scope)
