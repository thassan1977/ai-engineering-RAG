import datetime
from typing import Any

from rag.model.document import Document, compute_content_hash

FIXED_TIME = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


def make_document(id: str, content: str, **overrides: Any) -> Document:
    fields: dict[str, Any] = {
        "id": id,
        "source": "test",
        "title": id,
        "url": None,
        "metadata": {},
        "content_hash": compute_content_hash(content),
        "ingested_at": FIXED_TIME,
        "content": content,
    }
    fields.update(overrides)
    return Document(**fields)
