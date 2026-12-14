"""Unit tests for StorageProvider."""

import pytest

from rag.model.chunk import Chunk
from rag.provider.storage_provider import StorageProvider


def make_chunk(doc_id: str, chunk_id: str, text: str) -> Chunk:
    return Chunk(
        id=chunk_id,
        doc_id=doc_id,
        text=text,
        section_path="",
        character_offsets=(0, len(text)),
        token_count=len(text.split()),
    )


class TestStorageProvider:
    def test_starts_empty(self):
        assert StorageProvider().data == {}

    def test_saves_chunks_in_order_under_same_key(self):
        storage = StorageProvider()
        first = make_chunk("doc", "doc_0", "a b")
        second = make_chunk("doc", "doc_1", "c d")

        storage.save_chunk("doc", first)
        storage.save_chunk("doc", second)

        assert storage.data["doc"] == [first, second]  # appended, not overwritten

    def test_keeps_keys_separate(self):
        storage = StorageProvider()
        storage.save_chunk("doc1", make_chunk("doc1", "doc1_0", "a"))
        storage.save_chunk("doc2", make_chunk("doc2", "doc2_0", "b"))

        assert set(storage.data) == {"doc1", "doc2"}
        assert len(storage.data["doc1"]) == 1

    def test_missing_key_raises(self):
        with pytest.raises(ValueError, match="Key must be provided"):
            StorageProvider().save_chunk("", make_chunk("doc", "doc_0", "a"))

    def test_missing_chunk_raises(self):
        with pytest.raises(ValueError, match="Chunk must be provided"):
            StorageProvider().save_chunk("doc", None)
