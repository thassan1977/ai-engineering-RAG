import datetime
from dataclasses import dataclass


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
