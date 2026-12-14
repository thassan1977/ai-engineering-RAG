from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    section_path: str
    character_offsets: Mapping[str, str]
    token_count: int
