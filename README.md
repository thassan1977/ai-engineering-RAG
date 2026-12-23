# RAG Retrieval Engineering Lab

I am building a Retrieval-Augmented Generation (RAG) system step by step, to learn how a real one works. I write the core algorithms myself (BM25, chunking, rank fusion, metrics, regression checks) and measure each change.

The project started on a small toy dataset. It is now moving to real documents:

- **SciFact** (from the BEIR benchmark): scientific abstracts with ready-made relevance judgments. It lets me compare my results with published ones.
- **Kubernetes documentation**: real multi-page docs. This is the corpus the finished system will answer questions about.

There is no LLM in the project yet. The first goal is to find the right evidence, because a RAG system can give a confident answer from the wrong documents.

## Where the project is now

**Current step: 1.2, loading real documents.** Both corpora load. The next job is cleaning the Kubernetes pages.

| Part | Status |
|---|---|
| BM25, semantic and hybrid (RRF) ranking | ✅ Working |
| Metrics and regression checks | ✅ Working |
| Settings in YAML | 🟡 One setting, `candidate_k`, is not connected yet |
| SciFact loader with checksum verification | ✅ Working |
| Kubernetes loader | 🟡 Pages load, but Hugo shortcodes are not cleaned yet |
| Chunking by headings | ⬜ Not started |
| Results on real data | ⬜ Not recorded yet |
| Reranking, database, LLM answers, API | ⬜ Planned |

The full plan is in [ROADMAP.md](ROADMAP.md).

## How it works

```text
manifests/*.yaml             configs/default.yaml
(which corpus, which version)  (ranker, chunk size, weights)
        │                              │
        ▼                              │
Corpus loader ──> Documents            │
                      │                │
          ┌───────────┴──────────┐ <───┘
          ▼                      ▼
   Lexical tokenizer       Overlapping chunks
          │                      │
          ▼                      ▼
        BM25             Embeddings + cosine similarity
          │                      │
          └──────────┬───────────┘
                     ▼
             RRF hybrid ranking
                     │
                     ▼
              Top-k documents
                     │
                     ▼
    Metrics, then regression check against BM25
```

The evaluation steps need relevance judgments, so today they run on SciFact only.

## The two corpora

Each corpus has a manifest in `manifests/` that records its source and exact version.

| | SciFact | Kubernetes docs |
|---|---|---|
| Purpose | Check that my algorithms are correct | The real system |
| Loaded so far | 5,183 documents | 188 documents from `concepts/` |
| Load issues | 0 | 1 page with no content |
| Version check | SHA-256 of every file, before each evaluation | Commit recorded in the manifest |
| Relevance judgments | Included | To be written by hand (step 2.2) |

### Loading Kubernetes pages

For each page, the loader:

1. Separates the front matter (title, content type, weight) from the text.
2. Removes HTML comments, but keeps the ones inside code blocks.
3. Creates a readable ID and the public page URL.
4. Hashes the title and text, so changed pages can be detected later.

Problems such as an empty page or broken front matter are reported as issues. Nothing is skipped silently.

### Next: Hugo shortcodes

The pages contain Hugo shortcodes, such as `{{< glossary_tooltip text="Pod" >}}`. Left as they are, they add noise to search and to embeddings.

I counted them before writing any cleaning code: **23 different shortcodes, used 1,700 times in 189 pages**.

| Shortcode | Uses | Pages |
|---|---:|---:|
| `glossary_tooltip` | 587 | 142 |
| `note` | 301 | 101 |
| `feature-state` | 267 | 105 |
| `heading` | 142 | 137 |
| `code_sample` | 98 | 33 |
| 18 others | 305 | |

The next step is a parser for them, followed by a handler for each type.

## Retrieval methods

**BM25** ranks documents by exact words. It considers how often a word appears, how rare it is in the collection, and the document length. It is a strong baseline for names, commands and identifiers.

**Semantic search** splits documents into overlapping chunks and embeds them with `sentence-transformers/all-MiniLM-L6-v2`. A document's score is the best cosine similarity among its chunks. The model receives the original text, not the lowercase BM25 tokens.

**Hybrid search** combines both rankings with Reciprocal Rank Fusion (RRF). RRF uses positions instead of scores, because BM25 and cosine scores are not on the same scale.

## Evaluation

| Metric | What it measures |
|---|---|
| Recall@k | How many relevant documents were found in the first k results |
| Precision@k | How many of the first k results are relevant |
| Reciprocal Rank@k | How early the first relevant result appears |
| NDCG@k | Whether the most relevant documents are near the top |

Semantic and hybrid runs are compared with BM25 on the same queries. The check fails if the mean score drops too far, or if any single query does. This stops a better average from hiding a query that got much worse.

Queries without relevance judgments are left out of the mean.

### Results so far

**No results on real data are recorded yet.** Step 2.1 will compare my BM25 with the published SciFact score.

The first version was measured on a small synthetic dataset at `k=5`:

| Metric | BM25 | Hybrid | Change |
|---|---:|---:|---:|
| Recall@5 | 0.5731 | 0.6848 | +0.1117 |
| Precision@5 | 0.6600 | 0.7800 | +0.1200 |
| Reciprocal Rank@5 | 0.9500 | 1.0000 | +0.0500 |
| NDCG@5 | 0.7245 | 0.9086 | +0.1841 |

These numbers only showed that the pipeline worked. That dataset has since been replaced by the real corpora, so the current code no longer reproduces them.

## Run it

The project uses [uv](https://docs.astral.sh/uv/). It installs the right Python version if needed. Run every command from the repository root.

```bash
uv sync
uv run pre-commit install
```

### Get the data

The data is not stored in this repository.

SciFact:

```bash
mkdir -p data
curl -L -o data/scifact.zip https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
unzip data/scifact.zip -d data
```

Kubernetes docs, at the commit in the manifest:

```bash
git clone --filter=blob:none --no-checkout https://github.com/kubernetes/website data/kubernetes-website
git -C data/kubernetes-website checkout fb6f79ec4d7a599f0f6aee7c707ec3c0f48aa986
```

### Inspect a corpus

Count documents and issues (add `--list` to see each issue):

```bash
uv run python scripts/inventory.py manifests/kubernetes.yaml
```

Count the shortcodes in the Kubernetes pages:

```bash
uv run python scripts/shortcode_inventory.py manifests/kubernetes.yaml
```

### Run an experiment

BM25 only, which is the quickest to start with:

```bash
RAG_RANKER=bm25 uv run python -m rag.main
```

Hybrid, compared with BM25:

```bash
uv run python -m rag.main
```

- The default is the SciFact **train** split, which I use for tuning. `--split test` is for final numbers only.
- The first semantic or hybrid run downloads the embedding model from Hugging Face. It also embeds every chunk one at a time, so it is slow.
- Settings are in `configs/default.yaml`. Environment variables override them, for example `RAG_BM25__K1=1.2`.

### Check the code

```bash
uv run ruff check && uv run ruff format --check && uv run mypy
```

```bash
uv run pytest
```

Tests must cover at least 85% of the code. Tests that need the real SciFact files are skipped if the data is missing. The embedding tests download the model.

## Known limitations

- Shortcodes are still raw text in the loaded Kubernetes pages.
- Chunks are cut by word count and ignore headings, paragraphs and code blocks.
- Titles are loaded, but neither ranker searches them yet.
- `candidate_k` in the YAML has no effect. The hybrid ranker calculates its own value.
- Embeddings are kept in memory and calculated again on every run.
- The checks run on my machine through pre-commit. There is no CI yet.

## Project layout

```text
configs/      experiment settings
manifests/    source and version of each corpus
scripts/      corpus and shortcode inventories
src/rag/
  loaders/    SciFact and Kubernetes loaders
  provider/   chunking, embeddings, in-memory storage
  ranker/     BM25, semantic, RRF hybrid
  metric/     Recall, Precision, RR, NDCG
  configs/    typed settings and manifests
  model/      Document, Chunk, Query, EvaluationDataset
  utils/      evaluator, tokenizer, Markdown helpers
  main.py     runs one experiment
tests/unit/
```

## Data credits

- Kubernetes documentation by the Kubernetes documentation authors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The loader modifies the text by removing front matter and HTML comments.
- SciFact, distributed through the [BEIR benchmark](https://github.com/beir-cellar/beir).

## Author

Built as part of my move from senior backend and software architecture work into production AI engineering, with a focus on retrieval, evaluation and reliability.
