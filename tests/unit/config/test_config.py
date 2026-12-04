from pathlib import Path

import pytest
from pydantic import ValidationError

from rag.configs.config import load_settings


def loads_default_yaml_when_no_path_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "default.yaml").write_text("name: from-default-yaml\n")

    settings = load_settings()
    assert settings.name == "from-default-yaml"
    assert settings.rrf.rrf_constant == 60
    assert isinstance(settings.rrf.rrf_constant, int)


def loads_explicit_yaml_path_without_side_effects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "default.yaml").write_text("name: default-exp\n")

    custom = tmp_path / "custom.yaml"
    custom.write_text(
        """
        name: custom-exp
        ranker: bm25
        metrics: ["ndcg"]
        bm25:
          k1: 1.2
          b: 0.5
        """
    )

    custom_settings = load_settings(custom)
    assert custom_settings.name == "custom-exp"
    assert custom_settings.ranker == "bm25"
    assert custom_settings.metrics == ["ndcg"]
    assert custom_settings.bm25.k1 == 1.2

    # Ensure subsequent default call is unaffected
    default_settings = load_settings()
    assert default_settings.name == "default-exp"


def env_vars_with_rag_prefix_override_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "exp.yaml"
    custom.write_text("bm25:\n  k1: 1.5\nretrieval:\n  top_k: 5\n")

    monkeypatch.setenv("RAG_BM25__K1", "2.1")
    monkeypatch.setenv("RAG_RETRIEVAL__TOP_K", "10")

    settings = load_settings(custom)
    assert settings.bm25.k1 == 2.1
    assert settings.retrieval.top_k == 10


def top_level_extra_key_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_top.yaml"
    bad_yaml.write_text("unknown_top_key: 123\n")

    with pytest.raises(ValidationError):
        load_settings(bad_yaml)


def nested_extra_key_rejected_by_strict_model(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_nested.yaml"
    bad_yaml.write_text("bm25:\n  k1: 1.5\n  typo_param: 99\n")

    with pytest.raises(ValidationError):
        load_settings(bad_yaml)


def removed_fields_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "removed_fields.yaml"
    bad_yaml.write_text("embedding:\n  dimensions: 384\n")

    with pytest.raises(ValidationError):
        load_settings(bad_yaml)

    bad_eval = tmp_path / "removed_eval.yaml"
    bad_eval.write_text("evaluation:\n  delta_tolerance: 1e-9\n")

    with pytest.raises(ValidationError):
        load_settings(bad_eval)


def chunk_overlap_must_be_less_than_chunk_size(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_chunk.yaml"
    bad_yaml.write_text("chunk:\n  chunk_size: 50\n  overlap: 50\n")

    with pytest.raises(ValidationError, match="overlap"):
        load_settings(bad_yaml)


def retrieval_candidate_k_must_be_ge_top_k(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_retrieval.yaml"
    bad_yaml.write_text("retrieval:\n  candidate_k: 5\n  top_k: 10\n")

    with pytest.raises(ValidationError, match="candidate_k"):
        load_settings(bad_yaml)


def invalid_ranker_literal_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_ranker.yaml"
    bad_yaml.write_text("ranker: invalid_ranker\n")

    with pytest.raises(ValidationError):
        load_settings(bad_yaml)


def non_exist_config_file_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "nop.yaml"
    with pytest.raises(FileNotFoundError):
        load_settings(bad_yaml)


REPO_CONFIGS = Path(__file__).parents[3] / "configs"


@pytest.mark.parametrize(
    "path",
    sorted(REPO_CONFIGS.glob("*.yaml")),
    ids=lambda p: p.name,
)
def test_repo_configs_are_valid(path: Path) -> None:
    load_settings(path)  # raises ValidationError if the file is bad
