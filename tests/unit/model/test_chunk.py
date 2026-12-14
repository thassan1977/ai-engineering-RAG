import dataclasses

import pytest

from rag.model.chunk import Chunk
from rag.model.document import Document


def assert_traceable(doc: Document, chunk: Chunk) -> None:
    """Every chunk must trace back to an exact location in its source doc."""
    start, end = chunk.character_offsets
    assert chunk.doc_id == doc.id  # belong same doc
    assert 0 <= start < end <= len(doc.content)  # in bounds, ordered, non-empty
    assert doc.content[start:end]  # the span is not empty
    assert chunk.token_count > 0  # real chunk, not a default-0 ghost


# --- fixtures
@pytest.fixture
def doc() -> Document:
    return Document(
        id="k8s/pods/lifecycle",
        source="kubernetes",
        title="Pod Lifecycle",
        url="https://k8s.io/docs/concepts/pods/lifecycle/",
        metadata={"content_type": "concept"},
        content_hash="abc123",
        ingested_at=__import__("datetime").datetime.now(__import__("datetime").UTC),
        content="Pods are mortal. They are created, assigned a UID, and scheduled.",
    )


# --- the contract ----------------------------------------------------------


def test_offsets_round_trip_to_source(doc: Document) -> None:
    # offsets must select the real substring they claim to
    span = doc.content[0:17]
    chunk = Chunk(
        id="c1",
        doc_id=doc.id,
        text=span,
        section_path="Concepts > Pods > Lifecycle",
        character_offsets=(0, 17),
        token_count=4,
    )
    assert doc.content[slice(*chunk.character_offsets)] == "Pods are mortal. "
    assert_traceable(doc, chunk)


def test_prefixed_chunk_still_traces_to_source(doc: Document) -> None:
    # 1.4: text carries a display prefix, but offsets still point at the raw span
    body = doc.content[18:64]  # "They are created, ... scheduled."
    prefixed = f"Pod Lifecycle > Lifecycle\n{body}"
    chunk = Chunk(
        id="c2",
        doc_id=doc.id,
        text=prefixed,
        section_path="Concepts > Pods > Lifecycle",
        character_offsets=(18, 64),
        token_count=11,
    )
    # provenance is the offsets, not the prefixed text
    assert chunk.text.endswith(doc.content[slice(*chunk.character_offsets)])
    assert_traceable(doc, chunk)


# --- the dataclass guarantees


def test_chunk_is_immutable() -> None:
    chunk = Chunk(
        id="c",
        doc_id="d",
        text="t",
        section_path="s",
        character_offsets=(0, 1),
        token_count=1,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        chunk.text = "mutate"  # frozen=True must hold


def test_offsets_are_required() -> None:
    # after you drop the `= ()` default, this must be a TypeError, not a silent ()
    with pytest.raises(TypeError):
        Chunk(id="c", doc_id="d", text="t", section_path="s")  # type: ignore[call-arg]


@pytest.mark.parametrize("bad", [(5, 2), (-1, 3), (0, 999)])
def test_invalid_offsets_are_caught(doc: Document, bad: tuple[int, int]) -> None:
    chunk = Chunk(
        id="c",
        doc_id=doc.id,
        text="x",
        section_path="s",
        character_offsets=bad,
        token_count=1,
    )
    with pytest.raises(AssertionError):
        assert_traceable(doc, chunk)
