"""Tests for SentenceEmbedProvider. These load the real model (slow, first run downloads it)."""

import math

import pytest

from rag.provider.embedding.sentence_embed_provider import SentenceEmbedProvider


@pytest.fixture(scope="module")
def provider():
    # Load the model once for the whole file, not once per test.
    return SentenceEmbedProvider()


def cosine(a, b):
    # Vectors are normalized, so the dot product is the cosine similarity.
    return sum(x * y for x, y in zip(a, b))


class TestSentenceEmbedProvider:
    def test_vector_has_model_dimension(self, provider):
        assert provider.dimension == 384  # all-MiniLM-L6-v2
        assert len(provider.embed_document("pods run containers")) == 384

    @pytest.mark.parametrize("method", ["embed_document", "embed_query"])
    def test_vectors_are_normalized(self, provider, method):
        vector = getattr(provider, method)("pods run containers")
        assert math.sqrt(sum(v * v for v in vector)) == pytest.approx(1.0, abs=1e-5)

    def test_same_text_gives_same_vector(self, provider):
        assert provider.embed_query("what is a pod") == provider.embed_query("what is a pod")

    def test_similar_meaning_scores_higher(self, provider):
        query = provider.embed_query("how do I restart a pod")
        related = provider.embed_document("To restart a pod, delete it and let the deployment recreate it.")
        unrelated = provider.embed_document("Bananas are a good source of potassium.")

        assert cosine(query, related) > cosine(query, unrelated)

    @pytest.mark.parametrize("method", ["embed_document", "embed_query"])
    @pytest.mark.parametrize("text", ["", "   "], ids=["empty", "whitespace"])
    def test_empty_text_raises(self, provider, method, text):
        with pytest.raises(ValueError, match="text must not be empty"):
            getattr(provider, method)(text)
