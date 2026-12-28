import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from confabulation.retrieval import (
    INDEX_FILE,
    VECTORS_FILE,
    CorpusRow,
    DirectionlessEmbeddingError,
    Index,
    MalformedVectorsError,
    MissingIndexError,
    PassageHit,
    StaleIndexError,
    Vectors,
    embedded,
    nearest,
    read_index,
    read_vectors,
    write_index,
    write_vectors,
)
from tests.helpers import built_index

DIRECTIONS = {
    "DNA": (1.0, 0.0, 0.0),
    "RNA": (0.0, 1.0, 0.0),
    "both": (3.0, 3.0, 0.0),
    "none": (0.0, 0.0, 2.0),
}
TEXTS = ("none x", "DNA x", "both x", "DNA y")


class Embedder:
    def __init__(self) -> None:
        self.batches: list[int] = []

    async def embed(self, texts: Sequence[str]) -> Vectors:
        self.batches.append(len(texts))
        return np.array([DIRECTIONS[text.split()[0]] for text in texts], dtype=np.float32)


def built(texts: Sequence[str], embedder: Embedder) -> Index:
    return built_index(texts, "fake-embedding", embedder.embed)


def test_passages_come_back_by_cosine_similarity_ties_in_corpus_order() -> None:
    embedder = Embedder()
    index = built(TEXTS, embedder)

    hits = nearest(index, asyncio.run(embedded(["DNA query"], embedder.embed)))

    assert [hit.passage for hit in hits] == [1, 3, 2, 0]
    assert hits[0] == PassageHit(passage=CorpusRow(1), score=1.0)
    assert hits[2].score == pytest.approx(2**-0.5)


def test_retrieval_returns_at_most_forty_passages() -> None:
    embedder = Embedder()
    index = built([f"RNA {number}" for number in range(130)], embedder)

    hits = nearest(index, asyncio.run(embedded(["RNA"], embedder.embed)))

    assert [hit.passage for hit in hits] == list(range(40))


def test_passages_are_embedded_in_batches_of_64() -> None:
    embedder = Embedder()

    _ = built([f"RNA {number}" for number in range(130)], embedder)

    assert embedder.batches == [64, 64, 2]


def test_an_all_zero_embedding_is_refused_with_its_row() -> None:
    async def zeros(texts: Sequence[str]) -> Vectors:
        return np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)[: len(texts)]

    with pytest.raises(DirectionlessEmbeddingError) as refusal:
        _ = asyncio.run(embedded(["DNA", "RNA"], zeros))

    assert refusal.value.rows == [1]


def test_a_written_index_reads_back_equal(tmp_path: Path) -> None:
    index = built(TEXTS, Embedder())

    write_index(tmp_path, index)

    read = read_index(tmp_path, TEXTS, "fake-embedding")
    assert read.source == index.source
    assert np.array_equal(read.vectors, index.vectors)


def test_writing_an_index_leaves_no_temporary_file(tmp_path: Path) -> None:
    write_index(tmp_path, built(TEXTS, Embedder()))

    assert sorted(path.name for path in tmp_path.iterdir()) == [VECTORS_FILE, INDEX_FILE]


@pytest.mark.parametrize(
    ("texts", "model", "reason"),
    [
        pytest.param(
            (*TEXTS, "DNA z"),
            "fake-embedding",
            "the passages changed since the index was built",
            id="the passages changed",
        ),
        pytest.param(
            TEXTS,
            "another-embedding",
            "built with fake-embedding, not another-embedding",
            id="another embedding model",
        ),
    ],
)
def test_an_index_built_from_other_inputs_is_refused(
    tmp_path: Path, texts: tuple[str, ...], model: str, reason: str
) -> None:
    write_index(tmp_path, built(TEXTS, Embedder()))

    with pytest.raises(StaleIndexError) as refusal:
        _ = read_index(tmp_path, texts, model)

    assert (refusal.value.path, refusal.value.reason) == (tmp_path / INDEX_FILE, reason)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"rows": 0}, id="no rows"),
        pytest.param({"dimensions": 0}, id="no dimensions"),
        pytest.param({"passages_sha256": "not a digest"}, id="a digest that is not hex"),
        pytest.param({"version": 1}, id="the version before the vectors digest"),
    ],
)
def test_a_malformed_index_description_is_refused_naming_its_field(
    tmp_path: Path, change: dict[str, object]
) -> None:
    write_index(tmp_path, built(TEXTS, Embedder()))
    path = tmp_path / INDEX_FILE
    source: dict[str, object] = {**json.loads(path.read_text(encoding="utf-8")), **change}
    _ = path.write_text(json.dumps(source), encoding="utf-8")

    with pytest.raises(StaleIndexError) as refusal:
        _ = read_index(tmp_path, TEXTS, "fake-embedding")

    assert refusal.value.path == path
    assert isinstance(refusal.value.__cause__, ValidationError)
    assert [error["loc"] for error in refusal.value.__cause__.errors()] == [tuple(change)]


def test_vectors_of_another_width_are_refused(tmp_path: Path) -> None:
    write_index(tmp_path, built(TEXTS, Embedder()))
    write_vectors(tmp_path / VECTORS_FILE, np.zeros((len(TEXTS), 2), dtype=np.float32))

    with pytest.raises(StaleIndexError) as refusal:
        _ = read_index(tmp_path, TEXTS, "fake-embedding")

    assert (refusal.value.path, refusal.value.reason) == (
        tmp_path / VECTORS_FILE,
        "32 bytes, but 4 rows of 3 floats",
    )


@pytest.mark.parametrize(
    "name", [pytest.param(INDEX_FILE, id="description"), pytest.param(VECTORS_FILE, id="vectors")]
)
def test_an_index_with_a_missing_file_is_refused(tmp_path: Path, name: str) -> None:
    write_index(tmp_path, built(TEXTS, Embedder()))
    (tmp_path / name).unlink()

    with pytest.raises(MissingIndexError) as refusal:
        _ = read_index(tmp_path, TEXTS, "fake-embedding")

    assert refusal.value.path == tmp_path / name


def test_vectors_that_do_not_split_into_rows_are_refused(tmp_path: Path) -> None:
    path = tmp_path / VECTORS_FILE
    write_vectors(path, np.zeros((1, 5), dtype=np.float32))

    with pytest.raises(MalformedVectorsError) as refusal:
        _ = read_vectors(path, 2)

    assert (refusal.value.path, refusal.value.floats, refusal.value.rows) == (path, 5, 2)


def test_a_failed_vectors_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    taken = tmp_path / VECTORS_FILE
    taken.mkdir()

    with pytest.raises((IsADirectoryError, PermissionError)):
        write_vectors(taken, np.zeros((1, 2), dtype=np.float32))

    assert sorted(path.name for path in tmp_path.iterdir()) == [VECTORS_FILE]


def test_vectors_rewritten_after_their_description_are_refused(tmp_path: Path) -> None:
    write_index(tmp_path, built(TEXTS, Embedder()))
    write_vectors(tmp_path / VECTORS_FILE, np.ones((len(TEXTS), 3), dtype=np.float32))

    with pytest.raises(StaleIndexError) as refusal:
        _ = read_index(tmp_path, TEXTS, "fake-embedding")

    assert (refusal.value.path, refusal.value.reason) == (
        tmp_path / VECTORS_FILE,
        "the vectors changed since the index was described",
    )
