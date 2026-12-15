"""Unit tests for Bm25Ranker."""

import pytest

from factories import make_document
from rag.model.query import Query
from rag.ranker.bm25ranker import Bm25Ranker

DOCUMENTS = [
    make_document("D1", "cats sit on the mat. the cat has sharp claws, and it is very agile."),
    make_document("D2", "dogs play in the garden. the dog loves a ball and is very playful."),
    make_document("D3", "cats and dogs are friendly. dogs have soft tails."),
    make_document("D4", "dogs chase balls outside. the puppies run across the yard."),
    make_document("D5", "the garden has flowers and trees. bees fly between the plants."),
    make_document("D6", "kittens sleep in a warm basket. the small cats enjoy soft blankets."),
    make_document("D7", "a black cat climbs the wooden fence. it watches birds in the garden."),
    make_document("D8", "the puppy plays with a red ball. its owner throws the ball across the yard."),
]


@pytest.fixture(scope="module")
def ranker():
    return Bm25Ranker(DOCUMENTS)


class TestBm25Ranking:
    # Golden tests: expected order was checked once by hand, then pinned.
    @pytest.mark.parametrize(
        ("text", "top_k", "expected"),
        [
            ("cats and kittens behavior", 1, ["D6"]),
            ("cats and kittens behavior", 3, ["D6", "D3", "D1"]),
            ("dogs playing with balls in the garden", 3, ["D4", "D2", "D7"]),
        ],
        ids=["q1-top1", "q1-top3", "q2-top3"],
    )
    def test_golden_rankings(self, ranker, text, top_k, expected):
        assert ranker.rank(Query("Q", text), top_k) == expected

    def test_top_k_is_a_prefix_of_larger_k(self, ranker):
        query = Query("Q", "cats and kittens behavior")
        assert ranker.rank(query, 2) == ranker.rank(query, 5)[:2]

    def test_no_matching_terms_returns_empty(self, ranker):
        assert ranker.rank(Query("Q", "quantum physics"), 5) == []  # score 0 docs are dropped

    def test_returns_fewer_than_k_when_few_docs_match(self, ranker):
        results = ranker.rank(Query("Q", "kittens"), 5)
        assert results == ["D6"]  # only D6 contains "kittens"

    def test_query_is_tokenized_like_documents(self, ranker):
        assert ranker.rank(Query("Q", "KITTENS!!!"), 5) == ["D6"]


class TestBm25Scoring:
    # Tiny corpora where the right answer follows from the formula, not from running the code.
    def test_rare_term_beats_common_term(self):
        # "apple" is in every doc (low IDF); "zebra" is in one (high IDF)
        ranker = Bm25Ranker(
            [
                make_document("A", "apple apple banana"),
                make_document("B", "apple zebra banana"),
                make_document("C", "apple banana cherry"),
            ]
        )
        assert ranker.rank(Query("Q", "apple zebra"), 1) == ["B"]

    def test_higher_term_frequency_ranks_higher(self):
        ranker = Bm25Ranker(
            [make_document("A", "cat dog bird"), make_document("B", "cat cat bird"), make_document("C", "fish")]
        )
        assert ranker.rank(Query("Q", "cat"), 2) == ["B", "A"]

    def test_shorter_document_ranks_higher_for_same_tf(self):
        # same tf, but B is longer -> length normalization lowers B
        ranker = Bm25Ranker(
            [make_document("A", "cat dog"), make_document("B", "cat dog bird fish lion"), make_document("C", "x")]
        )
        assert ranker.rank(Query("Q", "cat"), 2) == ["A", "B"]

    def test_ties_break_by_document_id(self):
        ranker = Bm25Ranker([make_document("B", "cat dog"), make_document("A", "cat dog"), make_document("C", "fish")])
        assert ranker.rank(Query("Q", "cat"), 2) == ["A", "B"]  # identical docs -> stable ID order

    def test_empty_corpus_returns_empty(self):
        assert Bm25Ranker([]).rank(Query("Q", "cat"), 3) == []


class TestBm25Validation:
    @pytest.mark.parametrize(
        ("k", "error", "message"),
        [
            (0, ValueError, "top_k must be positive"),
            (-1, ValueError, "top_k must be positive"),
            (2.5, TypeError, "top_k must be an integer"),
            ("3", TypeError, "top_k must be an integer"),
            (True, TypeError, "top_k must be an integer"),
        ],
        ids=["zero-k", "negative-k", "float-k", "string-k", "bool-k"],
    )
    def test_invalid_top_k_raises(self, ranker, k, error, message):
        with pytest.raises(error, match=message):
            ranker.rank(Query("Q", "cats"), k)

    @pytest.mark.parametrize("text", ["", "!!!"], ids=["empty", "punctuation-only"])
    def test_query_without_tokens_raises(self, ranker, text):
        with pytest.raises(ValueError, match="query must contain at least one token"):
            ranker.rank(Query("Q", text), 3)

    def test_duplicate_document_id_raises(self):
        with pytest.raises(ValueError, match="Duplicate document ID: D1"):
            Bm25Ranker([make_document("D1", "a"), make_document("D1", "b")])

    @pytest.mark.parametrize(
        ("k1", "b", "message"),
        [
            (-0.1, 0.75, "k1 must be non-negative"),
            (1.5, -0.1, "b must be between 0 and 1"),
            (1.5, 1.1, "b must be between 0 and 1"),
        ],
        ids=["negative-k1", "negative-b", "b-above-1"],
    )
    def test_invalid_parameters_raise(self, k1, b, message):
        with pytest.raises(ValueError, match=message):
            Bm25Ranker(DOCUMENTS, k1=k1, b=b)
