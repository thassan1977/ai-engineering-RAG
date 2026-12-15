"""Unit tests for ChunkProvider."""

import pytest

from factories import make_document
from rag.provider.chunk_provider import ChunkProvider


class TestChunkProvider:
    def test_splits_into_overlapping_chunks(self):
        # size 5, overlap 2
        provider = ChunkProvider(chunk_size=5, chunk_overlap=2)
        chunks = provider.get_chunks(make_document("doc", "a b c d e f g h"))

        assert [c.text for c in chunks] == ["a b c d e", "d e f g h"]  # "d e" is the overlap

    def test_chunk_ids_and_document_id(self):
        provider = ChunkProvider(chunk_size=5, chunk_overlap=2)
        chunks = provider.get_chunks(make_document("doc", "a b c d e f g h"))

        assert [c.id for c in chunks] == ["doc_0", "doc_1"]
        assert all(c.doc_id == "doc" for c in chunks)

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("a b", ["a b"]),  # shorter than chunk_size -> one chunk
            ("a b c d e", ["a b c d e"]),  # exactly chunk_size -> one chunk, no empty tail
            ("Hello, World!", ["Hello, World"]),
        ],
        ids=["shorter-than-size", "exactly-size", "tokenized"],
    )
    def test_small_documents(self, text, expected):
        chunks = ChunkProvider(chunk_size=5, chunk_overlap=2).get_chunks(make_document("doc", text))
        assert [c.text for c in chunks] == expected

    @pytest.mark.parametrize(
        "text",
        ["", "   ", "!!!"],
        ids=["empty", "whitespace", "punctuation-only"],
    )
    def test_document_without_tokens_raises(self, text):
        with pytest.raises(ValueError):
            ChunkProvider().get_chunks(make_document("doc", text))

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

    def test_offsets_point_at_the_exact_source_text(self):
        content = "Pods are mortal. They are created, assigned a UID, and scheduled."
        document = make_document("doc", content)
        chunks = ChunkProvider(chunk_size=4, chunk_overlap=1).get_chunks(document)

        for chunk in chunks:
            start, end = chunk.character_offsets
            assert content[start:end] == chunk.text
            assert chunk.doc_id == document.id

        assert [c.text for c in chunks] == [
            "Pods are mortal. They",
            "They are created, assigned",
            "assigned a UID, and",
            "and scheduled",
        ]

    def test_token_count_matches_chunk_size(self):
        chunks = ChunkProvider(chunk_size=5, chunk_overlap=2).get_chunks(make_document("doc", "a b c d e f g h"))

        assert [c.token_count for c in chunks] == [5, 5]

    def test_offsets_skip_leading_whitespace_and_punctuation(self):
        chunks = ChunkProvider(chunk_size=5, chunk_overlap=2).get_chunks(make_document("doc", "  -- hello"))

        assert chunks[0].character_offsets == (5, 10)
        assert chunks[0].text == "hello"
