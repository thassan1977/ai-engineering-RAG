from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.configs.config import ExperimentSettings
from rag.configs.config_factory import ConfigFactory


@pytest.fixture
def base_yaml_path(tmp_path: Path) -> Path:
    yaml_file = tmp_path / "base.yaml"
    yaml_file.write_text(
        """
name: base_exp
ranker: hybrid
metrics:
  - recall
  - reciprocalrank
embedding:
  model_name: sentence-transformers/all-MiniLM-L6-v2
  model_device: cpu
chunk:
  chunk_size: 50
  overlap: 20
bm25:
  k1: 1.5
  b: 0.75
rrf:
  rrf_constant: 60
  bm25_weight: 1.0
  semantic_weight: 1.0
retrieval:
  candidate_k: 50
  top_k: 5
evaluation:
  max_mean_drop: 0.01
  max_query_drop: 0.20
""".strip(),
        encoding="utf-8",
    )
    return yaml_file


def test_from_default_loads_settings(base_yaml_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAG_RANKER", raising=False)
    factory = ConfigFactory(default_yaml=base_yaml_path)

    settings = factory.from_default()

    assert isinstance(settings, ExperimentSettings)
    assert settings.name == "base_exp"
    assert settings.ranker == "hybrid"
    assert settings.retrieval.top_k == 5


def test_from_yaml_loads_custom_file(tmp_path: Path, base_yaml_path: Path) -> None:
    custom_yaml = tmp_path / "bm25_exp.yaml"
    custom_yaml.write_text(
        """
name: bm25_only
ranker: bm25
bm25:
  k1: 2.0
  b: 0.5
""".strip(),
        encoding="utf-8",
    )
    factory = ConfigFactory(default_yaml=base_yaml_path)

    settings = factory.from_yaml(custom_yaml)

    assert settings.name == "bm25_only"
    assert settings.ranker == "bm25"
    assert settings.bm25.k1 == 2.0
    assert settings.bm25.b == 0.5
    # Unspecified nested defaults still apply
    assert settings.retrieval.top_k == 5


def test_from_overrides_deep_nested_preserves_siblings(base_yaml_path: Path) -> None:
    factory = ConfigFactory(default_yaml=base_yaml_path)

    settings = factory.from_overrides(
        {
            "ranker": "bm25",
            "bm25": {"k1": 1.8},
            "retrieval": {"top_k": 10, "candidate_k": 60},
        }
    )

    assert settings.ranker == "bm25"
    # Nested update keeps sibling b=0.75 intact
    assert settings.bm25.k1 == 1.8
    assert settings.bm25.b == 0.75
    assert settings.retrieval.top_k == 10
    assert settings.retrieval.candidate_k == 60
    # Other sections remain untouched
    assert settings.chunk.chunk_size == 50
    assert settings.chunk.overlap == 20


def test_from_overrides_can_use_custom_base_yaml(tmp_path: Path, base_yaml_path: Path) -> None:
    other_base = tmp_path / "other_base.yaml"
    other_base.write_text(
        """
name: custom_base
evaluation:
  max_mean_drop: 0.05
  max_query_drop: 0.30
""".strip(),
        encoding="utf-8",
    )
    factory = ConfigFactory(default_yaml=base_yaml_path)

    settings = factory.from_overrides(
        overrides={"evaluation": {"max_mean_drop": 0.02}},
        base_yaml=other_base,
    )

    assert settings.name == "custom_base"
    assert settings.evaluation.max_mean_drop == 0.02
    assert settings.evaluation.max_query_drop == 0.30


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"unknown_top_level_key": 123},
        {"bm25": {"unknown_nested_key": 1.0}},
        {"ranker": "invalid_ranker"},
        {"bm25": {"k1": 0.0}},
        {"bm25": {"b": 1.5}},
        {"chunk": {"chunk_size": 20, "overlap": 20}},
        {"retrieval": {"candidate_k": 3, "top_k": 5}},
    ],
)
def test_from_overrides_rejects_invalid_configs(
    base_yaml_path: Path,
    bad_overrides: dict,
) -> None:
    factory = ConfigFactory(default_yaml=base_yaml_path)

    with pytest.raises(ValidationError):
        factory.from_overrides(bad_overrides)


def test_from_yaml_missing_file_raises_file_not_found(base_yaml_path: Path, tmp_path: Path) -> None:
    factory = ConfigFactory(default_yaml=base_yaml_path)

    with pytest.raises(FileNotFoundError):
        factory.from_yaml(tmp_path / "does_not_exist.yaml")
