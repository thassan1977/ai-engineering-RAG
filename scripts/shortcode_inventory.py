#!/usr/bin/env python
"""Inventory Hugo shortcodes (and a few cleaning signals) in a corpus's raw pages.

Kept separate from the loader on purpose: it reports on the raw source so you can
decide which shortcode handlers to write first, and you re-run it whenever the
manifest scope or the pinned commit changes.

For each distinct shortcode it records:
  - uses        total occurrences
  - pages       how many pages use it (common vs. one page repeating it)
  - delim       {{< >}} (raw) vs {{% %}} (inner text processed as Markdown)
  - kind        paired (has a {{< /name >}} close, wraps content) vs standalone
  - in/out code occurrences inside vs outside fenced code blocks (Hugo expands
                shortcodes inside code blocks too, so the cleaner can't skip them)

The escaped form {{</* name */>}} renders a shortcode as literal text and is NOT
counted as a real use (reported separately).

It also counts: pages with no usable front-matter title, pages whose HTML comment
wraps a fenced code block, and pages with <!-- --> inside inline code.

Usage:
    uv run python scripts/shortcode_inventory.py manifests/kubernetes.yaml
Run from the repository root (manifest paths are resolved against the CWD).
"""

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from rag.configs.config import KubernetesSpec, load_manifest
from rag.loaders.kubernetes_loader import SUPPORTED_EXTENSIONS, _split_front_matter
from rag.utils.markdown import iter_code_fenced_lines

# {{< ... >}} or {{% ... %}} ; groups: open delim, inner, close delim.
_SHORTCODE_RE = re.compile(r"\{\{([<%])(.*?)([>%])\}\}", re.DOTALL)
_VALID_DELIMS = {("<", ">"), ("%", "%")}

# A fenced code block inside a single HTML comment (no intervening -->).
_FENCE_IN_COMMENT_RE = re.compile(r"<!--(?:(?!-->)[\s\S])*?```(?:(?!-->)[\s\S])*?-->")
# <!-- ... --> inside a single-backtick inline-code span on one line.
_INLINE_COMMENT_RE = re.compile(r"`[^`\n]*<!--.*?-->[^`\n]*`")

_DELIM_LABEL = {"<": "{{< >}}", "%": "{{% %}}"}


@dataclass
class ShortcodeStat:
    uses: int = 0
    pages: set[str] = field(default_factory=set)
    delims: set[str] = field(default_factory=set)
    closing: int = 0  # a closing tag ({{< /name >}}) proves paired usage
    in_code: int = 0
    out_code: int = 0


def _code_line_flags(body: str) -> list[bool]:
    return [in_code for _, in_code in iter_code_fenced_lines(body)]


def _in_code_at(body: str, flags: list[bool], offset: int) -> bool:
    line = body.count("\n", 0, offset)
    return flags[line] if line < len(flags) else False


def _scan_page(
    body: str,
    page: str,
    stats: dict[str, ShortcodeStat],
) -> int:
    """Update ``stats`` for one page's body; return the escaped-use count."""
    flags = _code_line_flags(body)
    escaped = 0

    for match in _SHORTCODE_RE.finditer(body):
        open_delim, inner, close_delim = match.groups()

        if (open_delim, close_delim) not in _VALID_DELIMS:
            continue

        stripped = inner.strip()

        # Escaped form {{</* name */>}} renders as text: not a real use.
        if stripped.startswith("/*") or stripped.endswith("*/"):
            escaped += 1
            continue

        is_closing = stripped.startswith("/")
        tokens = stripped.lstrip("/").split()

        if not tokens:
            continue

        name = tokens[0]
        stat = stats.setdefault(name, ShortcodeStat())
        stat.uses += 1
        stat.pages.add(page)
        stat.delims.add(open_delim)

        if is_closing:
            stat.closing += 1

        if _in_code_at(body, flags, match.start()):
            stat.in_code += 1
        else:
            stat.out_code += 1

    return escaped


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory Hugo shortcodes in a corpus manifest's raw pages.")
    parser.add_argument("manifest", type=Path, help="Path to a Kubernetes corpus manifest YAML file")
    args = parser.parse_args()

    try:
        spec = load_manifest(args.manifest).source
    except FileNotFoundError as exc:
        print(f"error: manifest not found: {exc}", file=sys.stderr)
        return 2

    if not isinstance(spec, KubernetesSpec):
        print(f"error: shortcode inventory only applies to Kubernetes corpora, got '{spec.corpus}'", file=sys.stderr)
        return 1

    files = sorted(
        {
            path
            for scope_dir in spec.scope_dirs()
            for path in scope_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        }
    )

    stats: dict[str, ShortcodeStat] = {}
    escaped_total = 0
    pages_scanned = 0
    pages_no_title = 0
    pages_comment_wraps_code = 0
    pages_inline_comment = 0

    for path in files:
        front_matter, body, fm_error = _split_front_matter(path.read_text(encoding="utf-8-sig"))

        if fm_error is not None:
            continue

        pages_scanned += 1
        page = path.relative_to(spec.content_dir).as_posix()

        title = front_matter.get("title")
        if not (isinstance(title, str) and title.strip()):
            pages_no_title += 1

        if _FENCE_IN_COMMENT_RE.search(body):
            pages_comment_wraps_code += 1

        if _INLINE_COMMENT_RE.search(body):
            pages_inline_comment += 1

        escaped_total += _scan_page(body, page, stats)

    _report(args.manifest, pages_scanned, stats, escaped_total)
    print()
    print("other signals:")
    print(f"  pages with no usable title:          {pages_no_title}")
    print(f"  pages: comment wraps a code block:   {pages_comment_wraps_code}")
    print(f"  pages: <!-- --> inside inline code:  {pages_inline_comment}")

    return 0


def _report(manifest: Path, pages_scanned: int, stats: dict[str, ShortcodeStat], escaped_total: int) -> None:
    print(f"manifest:  {manifest}")
    print(f"pages:     {pages_scanned}")
    print(f"shortcodes: {len(stats)} distinct, {sum(s.uses for s in stats.values())} uses")
    print(f"escaped (excluded): {escaped_total}")
    print()

    header = f"  {'name':<24} {'uses':>5} {'pages':>5}  {'delim':<16} {'kind':<10} {'in_code':>7} {'out_code':>8}"
    print(header)

    # Most-used first: the handlers worth writing first.
    for name, stat in sorted(stats.items(), key=lambda item: (-item[1].uses, item[0])):
        delim = ",".join(_DELIM_LABEL[d] for d in sorted(stat.delims))
        kind = "paired" if stat.closing else "standalone"
        print(
            f"  {name:<24} {stat.uses:>5} {len(stat.pages):>5}  "
            f"{delim:<16} {kind:<10} {stat.in_code:>7} {stat.out_code:>8}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
