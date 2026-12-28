import hashlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, NewType, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from confabulation.files import write_atomically

PASSAGES_RETRIEVED: Final = 40
EMBED_BATCH_MAX: Final = 64
EMBEDDING_SIZE_MAX: Final = 16_384
INDEX_ROWS_MAX: Final = 50_000_000
MATRIX_DIMENSIONS: Final = 2
VECTORS_FILE: Final = "index.f32"
INDEX_FILE: Final = "index.json"
SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"
STORED: Final = np.dtype("<f4")

type Vectors = NDArray[np.float32]
type Embed = Callable[[Sequence[str]], Awaitable[Vectors]]
CorpusRow = NewType("CorpusRow", int)


class IndexSource(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    version: Literal[2]
    embedding_model: Annotated[str, Field(min_length=1)]
    passages_sha256: Annotated[str, Field(pattern=SHA256_PATTERN)]
    vectors_sha256: Annotated[str, Field(pattern=SHA256_PATTERN)]
    rows: Annotated[int, Field(ge=1, le=INDEX_ROWS_MAX)]
    dimensions: Annotated[int, Field(ge=1, le=EMBEDDING_SIZE_MAX)]

    @property
    def vector_bytes(self) -> int:
        return self.rows * self.dimensions * STORED.itemsize


@dataclass(frozen=True, slots=True, kw_only=True)
class Index:
    source: IndexSource
    vectors: Vectors

    @classmethod
    def built(cls, texts: Sequence[str], *, embedding_model: str, vectors: Vectors) -> Self:
        assert len(vectors) == len(texts), f"{len(vectors)} vectors for {len(texts)} texts"
        source = IndexSource(
            version=2,
            embedding_model=embedding_model,
            passages_sha256=passages_sha256(texts),
            vectors_sha256=hashlib.sha256(stored_bytes(vectors)).hexdigest(),
            rows=len(vectors),
            dimensions=np.size(vectors, axis=1),
        )
        return cls(source=source, vectors=vectors)


@dataclass(frozen=True, slots=True, kw_only=True)
class PassageHit:
    passage: CorpusRow
    score: float


def passages_sha256(texts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


async def embedded(texts: Sequence[str], embed: Embed) -> Vectors:
    batches = [
        unit_rows(await embed(texts[start : start + EMBED_BATCH_MAX]))
        for start in range(0, len(texts), EMBED_BATCH_MAX)
    ]
    vectors: Vectors = np.concatenate(batches).astype(np.float32)
    assert len(vectors) == len(texts), f"{len(vectors)} vectors for {len(texts)} texts"
    return vectors


def unit_rows(vectors: Vectors) -> Vectors:
    assert vectors.ndim == MATRIX_DIMENSIONS, f"embeddings have {vectors.ndim} dimensions"
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    directionless = np.flatnonzero(np.logical_not(0 < norms.reshape(-1)))
    if 0 < len(directionless):
        raise DirectionlessEmbeddingError(list(map(int, directionless)))
    return (vectors / norms).astype(np.float32)


class DirectionlessEmbeddingError(Exception):
    def __init__(self, rows: list[int]) -> None:
        super().__init__(f"the embeddings at rows {rows} are all zeros or not numbers")
        self.rows: list[int] = rows


def nearest(index: Index, query: Vectors) -> list[PassageHit]:
    query_vector = query.reshape(-1)
    assert len(query_vector) == np.size(index.vectors, axis=1), "query and passages differ in size"
    scores: Vectors = np.asarray(index.vectors @ query_vector, dtype=np.float32)
    count = min(PASSAGES_RETRIEVED, len(index.vectors))
    order = np.argsort(-scores, kind="stable")[:count]
    return [
        PassageHit(passage=CorpusRow(position), score=float(scores.item(position)))
        for position in map(int, order)
    ]


def write_index(directory: Path, index: Index) -> None:
    (directory / INDEX_FILE).unlink(missing_ok=True)
    write_vectors(directory / VECTORS_FILE, index.vectors)
    source = f"{index.source.model_dump_json()}\n".encode()
    write_atomically(directory / INDEX_FILE, source)


def write_vectors(path: Path, vectors: Vectors) -> None:
    write_atomically(path, stored_bytes(vectors))


def stored_bytes(vectors: Vectors) -> bytes:
    return np.ascontiguousarray(vectors, dtype=STORED).tobytes()


def read_vectors(path: Path, rows: int) -> Vectors:
    return parsed_vectors(path, path.read_bytes(), rows)


def parsed_vectors(path: Path, raw: bytes, rows: int) -> Vectors:
    assert 0 < rows, f"{rows} rows"
    flat = np.frombuffer(raw, dtype=STORED)
    if len(flat) % rows != 0:
        raise MalformedVectorsError(path, floats=len(flat), rows=rows)
    return flat.reshape(rows, len(flat) // rows).astype(np.float32)


class MalformedVectorsError(Exception):
    def __init__(self, path: Path, *, floats: int, rows: int) -> None:
        super().__init__(f"{path}: {floats} floats do not split into {rows} rows")
        self.path: Path = path
        self.floats: int = floats
        self.rows: int = rows


def read_index(directory: Path, texts: Sequence[str], embedding_model: str) -> Index:
    path = directory / INDEX_FILE
    try:
        source = IndexSource.model_validate_json(_read_index_file(path))
    except ValidationError as error:
        raise StaleIndexError(path, str(error)) from error
    if source.passages_sha256 != passages_sha256(texts):
        raise StaleIndexError(path, "the passages changed since the index was built")
    if source.embedding_model != embedding_model:
        raise StaleIndexError(path, f"built with {source.embedding_model}, not {embedding_model}")
    vectors_path = directory / VECTORS_FILE
    size_bytes = _index_file_bytes(vectors_path)
    if size_bytes != source.vector_bytes:
        reason = f"{size_bytes} bytes, but {source.rows} rows of {source.dimensions} floats"
        raise StaleIndexError(vectors_path, reason)
    raw = vectors_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source.vectors_sha256:
        raise StaleIndexError(vectors_path, "the vectors changed since the index was described")
    return Index(source=source, vectors=parsed_vectors(vectors_path, raw, source.rows))


def _read_index_file(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError as error:
        raise MissingIndexError(path) from error


def _index_file_bytes(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError as error:
        raise MissingIndexError(path) from error


class MissingIndexError(Exception):
    def __init__(self, path: Path) -> None:
        super().__init__(f"{path}: no index file; build the index first")
        self.path: Path = path


class StaleIndexError(Exception):
    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path}: rebuild the index: {reason}")
        self.path: Path = path
        self.reason: str = reason
