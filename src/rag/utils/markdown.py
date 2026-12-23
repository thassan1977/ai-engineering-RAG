"""Markdown fenced-code-block helpers.

Shared so that comment cleaning (phase 1.2) and chunking (phase 1.4, "never
split inside a code block") agree on exactly what a code fence is.

Fence rules (close to CommonMark, with one deliberate simplification):
  - An opening fence is a run of >= 3 backticks or tildes at any indentation,
    optionally followed by an info string. For backtick fences the info string
    may not contain a backtick (so a one-liner like `````kubectl get`````
    is not a fence).
  - A closing fence uses the same character, is at least as long as the opening
    run, and has nothing but whitespace after it.
  - Indentation is NOT limited to 3 spaces. CommonMark measures that from the
    enclosing list item, which needs list tracking we don't do; code fences
    under numbered steps are common, so we accept any indentation and tolerate
    the rare case of a literal fence shown inside an indented code block.
"""

import re
from collections.abc import Iterator

_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _fence_open(line: str) -> tuple[str, int] | None:
    """Return (fence_char, run_length) if ``line`` opens a code fence."""
    match = _FENCE_OPEN_RE.match(line.rstrip("\r\n"))

    if match is None:
        return None

    run, info = match.group(1), match.group(2)
    char = run[0]

    # A backtick fence's opening line may not contain further backticks, so a
    # one-line span like ``` ```x``` ``` is inline code, not a fence open.
    if char == "`" and "`" in info:
        return None

    return char, len(run)


def _fence_closes(line: str, fence: tuple[str, int]) -> bool:
    """Whether ``line`` closes a fence opened with ``fence``.

    Same character, length >= the opening run, and only whitespace after it.
    """
    char, length = fence
    closing = re.compile(rf"^[ \t]*{re.escape(char)}{{{length},}}[ \t]*$")

    return closing.match(line.rstrip("\r\n")) is not None


def iter_code_fenced_lines(text: str) -> Iterator[tuple[str, bool]]:
    """Yield ``(line, in_code)`` for each line, with keepends.

    ``in_code`` is true for the fence delimiter lines themselves and everything
    between them. An unterminated fence runs to the end of the text.
    """
    fence: tuple[str, int] | None = None

    for line in text.splitlines(keepends=True):
        if fence is None:
            opening = _fence_open(line)

            if opening is not None:
                fence = opening
                yield line, True
            else:
                yield line, False
        else:
            yield line, True

            if _fence_closes(line, fence):
                fence = None


def strip_html_comments_outside_code(text: str) -> str:
    """Remove ``<!-- ... -->`` comments that lie outside fenced code blocks.

    Comments inside code fences are preserved, since there they are literal
    sample content.
    """
    out: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            out.append(_HTML_COMMENT_RE.sub("", "".join(buffer)))
            buffer.clear()

    for line, in_code in iter_code_fenced_lines(text):
        if in_code:
            flush()
            out.append(line)
        else:
            buffer.append(line)

    flush()

    return "".join(out)
