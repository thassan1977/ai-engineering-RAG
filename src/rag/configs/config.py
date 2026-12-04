import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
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
