import os
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

MetricName = Literal["recall", "precision", "reciprocalrank", "ndcg"]


def _default_metrics() -> list[MetricName]:
    return ["recall", "precision", "reciprocalrank", "ndcg"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Corpus manifests
#
# A manifest describes WHERE a corpus lives and how to resolve its files.
# Two corpus kinds exist, selected by the ``corpus`` discriminator:
#   - scifact    : an evaluation dataset (documents + queries + qrels)
#   - kubernetes : a plain document tree (markdown under a content root)
# Each variant validates its own shape; unknown keys are rejected.
# ---------------------------------------------------------------------------


class _SourceBase(StrictModel):
    """Provenance fields shared by every corpus kind.

    ``local_path`` is resolved relative to the current working directory, so
    runs must be launched from the repository root (or the path made absolute).
    """

    repository: HttpUrl
    commit_date: date
    local_path: Path
    license: str | None = Field(default=None, min_length=1)
    attribution: str | None = Field(default=None, min_length=1)


class FileRef(StrictModel):
    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ScifactQrels(StrictModel):
    train: FileRef
    test: FileRef


class ScifactFiles(StrictModel):
    corpus: FileRef
    queries: FileRef
    qrels: ScifactQrels


class ScifactSpec(_SourceBase):
    corpus: Literal["scifact"]
    files: ScifactFiles

    @property
    def corpus_path(self) -> Path:
        return self.local_path / self.files.corpus.path

    @property
    def queries_path(self) -> Path:
        return self.local_path / self.files.queries.path

    def qrels_path(self, split: Literal["train", "test"]) -> Path:
        ref = self.files.qrels.train if split == "train" else self.files.qrels.test
        return self.local_path / ref.path

    def file_checksums(self) -> dict[Path, str]:
        """Resolved file path -> expected sha256, for integrity checks."""
        return {
            self.corpus_path: self.files.corpus.sha256,
            self.queries_path: self.files.queries.sha256,
            self.qrels_path("train"): self.files.qrels.train.sha256,
            self.qrels_path("test"): self.files.qrels.test.sha256,
        }


class KubernetesRoots(StrictModel):
    content: Path
    examples: Path
    includes: Path


class KubernetesSpec(_SourceBase):
    corpus: Literal["kubernetes"]
    commit: str = Field(min_length=1)
    roots: KubernetesRoots
    scope: list[str] = Field(min_length=1)
    base_url: HttpUrl | None = None

    @field_validator("scope")
    @classmethod
    def _check_scope(cls, value: list[str]) -> list[str]:
        """Scope entries must be relative subtrees of the content root.

        An empty entry would walk the entire content root (defeating scoping),
        and ``..`` / absolute entries would escape it and poison relative paths,
        IDs and URLs.
        """
        for entry in value:
            if not entry.strip():
                raise ValueError("scope entry must not be empty")

            relative = PurePosixPath(entry)

            if relative.is_absolute():
                raise ValueError(f"scope entry must be relative: {entry!r}")

            if ".." in relative.parts:
                raise ValueError(f"scope entry must not contain '..': {entry!r}")

            # "." (or "./") normalises to no parts and would walk the whole
            # content root, defeating the point of scoping.
            if not relative.parts:
                raise ValueError(f"scope entry must name a subtree, not the content root: {entry!r}")

        return value

    @property
    def content_dir(self) -> Path:
        """Base for relative-path / URL computation (NOT the subtree walked)."""
        return self.local_path / self.roots.content

    @property
    def examples_dir(self) -> Path:
        return self.local_path / self.roots.examples

    @property
    def includes_dir(self) -> Path:
        return self.local_path / self.roots.includes

    def scope_dirs(self) -> list[Path]:
        """Subtrees actually walked during ingestion."""
        return [self.content_dir / scope for scope in self.scope]


CorpusSpec = Annotated[
    ScifactSpec | KubernetesSpec,
    Field(discriminator="corpus"),
]


class CorpusManifest(StrictModel):
    source: CorpusSpec


def load_manifest(path: str | Path) -> CorpusManifest:
    """Parse and validate a corpus manifest YAML file."""
    manifest_path = Path(path)

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    with manifest_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    return CorpusManifest.model_validate(data)


class ChunkConfig(StrictModel):
    chunk_size: int = Field(default=50, gt=0, description="Chunk size is the number of tokens in each chunk")
    overlap: int = Field(default=20, ge=0, description="Overlap number of tokens between consecutive chunks")

    @model_validator(mode="after")
    def check_overlap(self) -> "ChunkConfig":
        if self.overlap >= self.chunk_size:
            raise ValueError(f"overlap ({self.overlap}) must be less than chunk_size ({self.chunk_size})")
        return self


class EmbeddingConfig(StrictModel):
    model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", description="Model name for embedding")
    model_device: str = Field(default="cpu", description="Device for the embedding model")


class BM25Config(StrictModel):
    k1: float = Field(default=1.5, gt=0, description="BM25 term-frequency saturation (k1)")
    b: float = Field(default=0.75, ge=0, le=1, description="BM25 length normalization (b)")


class RRFConfig(StrictModel):
    rrf_constant: int = Field(
        default=60, gt=0, description="RRF constant is the constant for the RRF ranking algorithm"
    )
    bm25_weight: float = Field(default=1.0, ge=0, description="BM25 weight for BM25 scores in the hybrid ranker")
    semantic_weight: float = Field(
        default=1.0, ge=0, description="Semantic weight for semantic scores in the hybrid ranker"
    )


class RetrievalConfig(StrictModel):
    candidate_k: int = Field(default=50, gt=0, description="Candidate k is candidate doc to retrieve before ranking")
    top_k: int = Field(default=5, gt=0, description="Top k is top doc to return after ranking")

    @model_validator(mode="after")
    def check_candidate_k(self) -> "RetrievalConfig":
        if self.candidate_k < self.top_k:
            raise ValueError(f"candidate_k ({self.candidate_k}) >= to top_k ({self.top_k})")
        return self


class EvaluationConfig(StrictModel):
    max_mean_drop: float = Field(default=0.01, ge=0, description="Max mean drop in score for the evaluation metrics")
    max_query_drop: float = Field(default=0.20, ge=0, description="Max query drop in score for the evaluation metrics")


class ExperimentSettings(BaseSettings):
    name: str = Field(default="default", description="Experiment name")
    ranker: Literal["bm25", "semantic", "hybrid"] = Field(default="hybrid", description="Ranker strategy")
    metrics: list[MetricName] = Field(
        default_factory=_default_metrics,
        description="Evaluation metrics to compute",
    )
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    chunk: ChunkConfig = Field(default_factory=ChunkConfig)
    bm25: BM25Config = Field(default_factory=BM25Config)
    rrf: RRFConfig = Field(default_factory=RRFConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_path = Path(os.getenv("RAG_CONFIG", "configs/default.yaml"))

        return (
            init_settings,  # 1. Direct arguments passed to ExperimentSettings()
            env_settings,  # 2. Environment variables
            YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path),  # 3. YAML file
        )


def load_settings(path: str | Path | None = None) -> ExperimentSettings:
    """Load experiment settings from a specific YAML path without mutating global state."""
    if path is None:
        return ExperimentSettings()

    yaml_path = Path(path)

    if not yaml_path.is_file():
        raise FileNotFoundError(yaml_path)

    class _BoundSettings(ExperimentSettings):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return (
                init_settings,
                env_settings,
                YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path),
            )

    return _BoundSettings()
