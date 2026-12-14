import datetime
import hashlib
from dataclasses import dataclass


def compute_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Document:
    id: str
    source: str
    title: str
    url: str | None
    metadata: dict[str, str]
    content_hash: str
    ingested_at: datetime.datetime
    content: str
