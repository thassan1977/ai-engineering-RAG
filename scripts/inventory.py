#!/usr/bin/env python
"""Inventory a corpus manifest: report document and issue counts.

Runs the manifest's loader over its documents and prints how many documents
were produced and how many issues of each kind were recorded. Works for any
corpus (the loader is chosen from the manifest's ``corpus`` discriminator).

Usage:
    uv run python scripts/inventory.py manifests/kubernetes.yaml
    uv run python scripts/inventory.py manifests/scifact.yaml --list

Paths in the manifest are resolved relative to the current working directory,
so run this from the repository root.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from rag.configs.config import load_manifest
from rag.loaders.corpus_loader import CorpusLoadError
from rag.loaders.loader_registry import build_loader


def main() -> int:
    parser = argparse.ArgumentParser(description="Report document and issue counts for a corpus manifest.")
    parser.add_argument("manifest", type=Path, help="Path to a corpus manifest YAML file")
    parser.add_argument("--list", action="store_true", help="List each issue (source and message), not just counts")
    args = parser.parse_args()

    try:
        spec = load_manifest(args.manifest).source
        documents, issues = build_loader(spec).load_corpus()
    except FileNotFoundError as exc:
        print(f"error: manifest or corpus file not found: {exc}", file=sys.stderr)
        return 2
    except CorpusLoadError as exc:
        print(f"error: corpus could not be loaded: {exc}", file=sys.stderr)
        return 1

    counts = Counter(issue.kind for issue in issues)

    print(f"manifest:  {args.manifest}")
    print(f"corpus:    {spec.corpus}")
    print(f"documents: {len(documents)}")
    print(f"issues:    {len(issues)}")

    for kind, count in sorted(counts.items()):
        print(f"  {kind}: {count}")

    if args.list:
        for issue in issues:
            location = issue.source if issue.line_number is None else f"{issue.source}:{issue.line_number}"
            print(f"    - [{issue.kind}] {location}: {issue.message}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
