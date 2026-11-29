"""Unit tests for ChunkProvider."""

import pytest

from rag.model.document import Document
from rag.provider.chunk_provider import ChunkProvider


class TestChunkProvider:
    def test_splits_into_overlapping_chunks(self):
        # size 5, overlap 2
        provider = ChunkProvider(chunk_size=5, chunk_overlap=2)
        chunks = provider.get_chunks(Document("doc", "a b c d e f g h"))

        assert [c.text for c in chunks] == ["a b c d e", "d e f g h"]  # "d e" is the overlap

    def test_chunk_ids_and_document_id(self):
        provider = ChunkProvider(chunk_size=5, chunk_overlap=2)
        chunks = provider.get_chunks(Document("doc", "a b c d e f g h"))

        assert [c.chunk_id for c in chunks] == ["doc_0", "doc_1"]
        assert all(c.document_id == "doc" for c in chunks)

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("a b", ["a b"]),  # shorter than chunk_size -> one chunk
            ("a b c d e", ["a b c d e"]),  # exactly chunk_size -> one chunk, no empty tail
            ("Hello, World!", ["hello world"]),  # tokenizer lowercases and drops punctuation
        ],
        ids=["shorter-than-size", "exactly-size", "tokenized"],
    )
    def test_small_documents(self, text, expected):
        chunks = ChunkProvider(chunk_size=5, chunk_overlap=2).get_chunks(Document("doc", text))
        assert [c.text for c in chunks] == expected

    @pytest.mark.parametrize(
        "text",
        ["", "   ", "!!!"],
        ids=["empty", "whitespace", "punctuation-only"],
    )
    def test_document_without_tokens_raises(self, text):
        with pytest.raises(ValueError):
            ChunkProvider().get_chunks(Document("doc", text))

    @pytest.mark.parametrize(
        ("size", "overlap", "message"),
        [
            (0, 0, "chunk_size must be positive"),
            (5, -1, "chunk_overlap must be non-negative"),
            (5, 5, "chunk_overlap must be less than chunk_size"),
        ],
        ids=["zero-size", "negative-overlap", "overlap-equals-size"],
    )
    def test_invalid_config_raises(self, size, overlap, message):
        with pytest.raises(ValueError, match=message):
            ChunkProvider(chunk_size=size, chunk_overlap=overlap)
