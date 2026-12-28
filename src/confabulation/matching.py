import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, NewType

TILE_CHARS: Final = 6
TILE_COUNT_MAX: Final = 3
MATCHES_PER_STATEMENT: Final = 5
LN_10: Final = math.log(10)

PassagePosition = NewType("PassagePosition", int)


@dataclass(frozen=True, slots=True, kw_only=True)
class PassageMatch:
    passage: PassagePosition
    score: float


@dataclass(frozen=True, slots=True, kw_only=True)
class TiledPassages:
    texts: tuple[str, ...]
    weights: tuple[dict[str, float], ...]


def tiled_passages(passages: Sequence[str]) -> TiledPassages:
    assert 0 < len(passages), "tiling needs passages"
    texts = tuple(passage.strip() for passage in passages)
    counts = [Counter(_tiles(text)) for text in texts]
    documents = Counter(tile for count in counts for tile in count)
    idf = {
        tile: math.log((1 + len(texts)) / (1 + containing)) / LN_10
        for tile, containing in documents.items()
    }
    return TiledPassages(texts=texts, weights=tuple(_weights(count, idf) for count in counts))


def _tiles(text: str) -> list[str]:
    return [text[start : start + TILE_CHARS] for start in range(len(text) - TILE_CHARS + 1)]


def _weights(count: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    capped = {tile: min(occurrences, TILE_COUNT_MAX) for tile, occurrences in count.items()}
    total = sum(capped.values())
    return {tile: occurrences / total * idf[tile] for tile, occurrences in capped.items()}


def matched_passages(statement: str, passages: TiledPassages) -> list[PassageMatch]:
    statement_tiles = list(dict.fromkeys(_tiles(statement)))
    shared = [[tile for tile in statement_tiles if tile in weights] for weights in passages.weights]
    overlaps = [
        sum(weights[tile] for tile in tiles)
        for weights, tiles in zip(passages.weights, shared, strict=True)
    ]
    ranked = sorted(enumerate(overlaps), key=lambda overlap: overlap[1], reverse=True)
    matches = [
        PassageMatch(
            passage=PassagePosition(position),
            score=_contiguity_score(
                passages.texts[position], frozenset(shared[position]), passages.weights[position]
            ),
        )
        for position, _ in ranked[:MATCHES_PER_STATEMENT]
    ]
    return sorted(matches, key=lambda match: match.score, reverse=True)


def _contiguity_score(passage: str, shared: frozenset[str], weights: dict[str, float]) -> float:
    starts = {start: tile for start, tile in enumerate(_tiles(passage)) if tile in shared}
    covered = {position for start in starts for position in range(start, start + TILE_CHARS)}
    gain = 0.0
    score = 0.0
    for position in range(len(passage)):
        if position in covered:
            gain += 1 / TILE_CHARS
        elif 0 < gain:
            gain -= 1 / TILE_CHARS
        else:
            gain = 0.0
        tile = starts.get(position - TILE_CHARS + 1)
        if tile is not None:
            score += gain * weights[tile]
    return score
