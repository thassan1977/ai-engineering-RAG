import pytest

from factories import make_document
from rag.model.evaluation_dataset import EvaluationDataset
from rag.model.query import Query

DOCUMENTS = [make_document("d1", "first"), make_document("d2", "second")]
QUERIES = [Query("q1", "query one"), Query("q2", "query two")]


def make_dataset(**overrides: object) -> EvaluationDataset:
    fields: dict[str, object] = {
        "name": "test",
        "documents": DOCUMENTS,
        "queries": QUERIES,
        "judgments": {"q1": {"d1": 1}},
    }
    fields.update(overrides)
    return EvaluationDataset(**fields)


def test_valid_dataset_passes() -> None:
    make_dataset().validate()


def test_lookups_by_id() -> None:
    dataset = make_dataset()

    assert dataset.documents_by_id["d2"] is DOCUMENTS[1]
    assert dataset.queries_by_id["q1"] is QUERIES[0]


def test_judged_queries_keeps_query_order() -> None:
    dataset = make_dataset(judgments={"q2": {"d1": 1}, "q1": {"d2": 1}})

    assert [q.id for q in dataset.judged_queries] == ["q1", "q2"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"documents": [DOCUMENTS[0], DOCUMENTS[0]]}, "duplicate document IDs"),
        ({"queries": [QUERIES[0], QUERIES[0]]}, "duplicate query IDs"),
        ({"judgments": {"q9": {"d1": 1}}}, "unknown queries"),
        ({"judgments": {"q1": {"d9": 1}}}, "unknown documents"),
        ({"judgments": {"q1": {"d1": 3}}}, "invalid relevance grade 3"),
    ],
    ids=["duplicate-doc", "duplicate-query", "unknown-query", "unknown-doc", "bad-grade"],
)
def test_invalid_dataset_raises(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_dataset(**overrides).validate()
