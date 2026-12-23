import argparse
from pathlib import Path
from typing import Any, cast

from rag.configs.config import ExperimentSettings, MetricName, load_manifest, load_settings
from rag.loaders.loader_registry import build_loader
from rag.loaders.scifact_loader import SciFactLoader, Split
from rag.metric.metric import Metric
from rag.metric.ndcg import NDCG
from rag.metric.precision import Precision
from rag.metric.recall import Recall
from rag.metric.reciprocalrank import ReciprocalRank
from rag.model.evaluation_dataset import EvaluationDataset
from rag.provider.chunk_provider import ChunkProvider
from rag.provider.embedding.sentence_embed_provider import SentenceEmbedProvider
from rag.provider.storage_provider import StorageProvider
from rag.ranker.bm25ranker import Bm25Ranker
from rag.ranker.ranker import Ranker
from rag.ranker.rrf import HybridRanker
from rag.ranker.semanticranker import SemanticRanker
from rag.utils.evaluate import Evaluator

METRICS: dict[MetricName, type[Metric]] = {
    "recall": Recall,
    "precision": Precision,
    "reciprocalrank": ReciprocalRank,
    "ndcg": NDCG,
}


def build_bm25(settings: ExperimentSettings, dataset: EvaluationDataset) -> Bm25Ranker:
    return Bm25Ranker(dataset.documents, k1=settings.bm25.k1, b=settings.bm25.b)


def build_semantic(settings: ExperimentSettings, dataset: EvaluationDataset) -> SemanticRanker:
    return SemanticRanker(
        embedding_provider=SentenceEmbedProvider(
            model_name=settings.embedding.model_name,
            device=settings.embedding.model_device,
        ),
        chunk_provider=ChunkProvider(chunk_size=settings.chunk.chunk_size, chunk_overlap=settings.chunk.overlap),
        storage_provider=StorageProvider(),
        documents=dataset.documents,
    )


def build_ranker(settings: ExperimentSettings, dataset: EvaluationDataset) -> Ranker:
    if settings.ranker == "bm25":
        return build_bm25(settings, dataset)
    if settings.ranker == "semantic":
        return build_semantic(settings, dataset)
    return HybridRanker(
        build_bm25(settings, dataset),
        build_semantic(settings, dataset),
        rrf_constant=settings.rrf.rrf_constant,
        bm25_weight=settings.rrf.bm25_weight,
        semantic_weight=settings.rrf.semantic_weight,
    )


def run(ranker: Ranker, dataset: EvaluationDataset, top_k: int) -> dict[str, list[str]]:
    return {query.id: ranker.rank(query, top_k) for query in dataset.judged_queries}


def evaluate(
    settings: ExperimentSettings, dataset: EvaluationDataset, runs: dict[str, list[str]]
) -> list[dict[str, Any]]:
    top_k = settings.retrieval.top_k
    return [Evaluator.evaluate(dataset.judgments, runs, METRICS[name](k=top_k)) for name in settings.metrics]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a retrieval experiment on a corpus.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/scifact.yaml"))
    parser.add_argument("--split", choices=["train", "test"], default="train")
    args = parser.parse_args()

    settings = load_settings(args.config)
    split = cast(Split, args.split)

    spec = load_manifest(args.manifest).source
    loader = build_loader(spec)

    if not isinstance(loader, SciFactLoader):
        raise SystemExit(
            f"Corpus '{spec.corpus}' has no relevance judgments; "
            f"evaluation requires an evaluation dataset (e.g. scifact)."
        )

    dataset = loader.load_evaluation_dataset(split)

    print(f"Experiment: {settings.name} ({settings.ranker})")
    print(f"Settings: {settings.model_dump_json()}")
    print(
        f"Dataset: {dataset.name}/{split}: {len(dataset.documents)} documents, "
        f"{len(dataset.judged_queries)} judged queries"
    )

    top_k = settings.retrieval.top_k
    candidate_reports = evaluate(settings, dataset, run(build_ranker(settings, dataset), dataset, top_k))

    for report in candidate_reports:
        print(f"{report['metric']}@{report['k']}: {report['mean_score']}")

    if settings.ranker == "bm25":
        return

    baseline_reports = evaluate(settings, dataset, run(build_bm25(settings, dataset), dataset, top_k))
    for baseline, candidate in zip(baseline_reports, candidate_reports, strict=True):
        comparison = Evaluator.compare_reports(baseline, candidate)
        regression = Evaluator.check_regression(
            comparison,
            max_mean_drop=settings.evaluation.max_mean_drop,
            max_query_drop=settings.evaluation.max_query_drop,
        )
        print(
            f"vs BM25 {comparison['metric']}@{comparison['k']}: mean delta {comparison['mean_delta']}, "
            f"{regression['status']}"
        )


if __name__ == "__main__":
    main()
