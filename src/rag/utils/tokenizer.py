import re
import string

punctuation = string.punctuation

_TOKEN_PATTERN = re.compile(rf"[^\s{re.escape(punctuation)}]+")


class Tokenizer:
    def __init__(self) -> None:
        pass

    @staticmethod
    def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
        return [(match.group().lower(), match.start(), match.end()) for match in _TOKEN_PATTERN.finditer(text)]

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return [token for token, _, _ in Tokenizer.tokenize_with_spans(text)]
