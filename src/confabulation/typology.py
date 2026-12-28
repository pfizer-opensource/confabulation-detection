import logging
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import StrEnum
from typing import Final, NewType, assert_never

from confabulation.dataset import Subtype

LOGGER: Final = logging.getLogger(__name__)
TILE_CHARS_MIN: Final = 8
TILES_MAX: Final = 5
SELECTOR_GAP_WORDS_MAX: Final = 4
SENTENCE_BOUNDARY: Final = re.compile(r"(?<=[a-z])[.?!]\**\s+(?=[A-Z])")
WORD: Final = re.compile(r"[0-9A-Za-z]+")
WHITESPACE: Final = re.compile(r"\s+")
NOT_AFTER_A_WORD: Final = r"(?<![0-9A-Za-z])"
NOT_BEFORE_A_WORD: Final = r"(?![0-9A-Za-z])"
TRAILING_GLOSS: Final = re.compile(r"\s*\([^()]*\)\s*$")
SEVERITY: Final = {
    Subtype.INJECTION: 3,
    Subtype.CROSS_PASSAGE_RECOMBINATION: 2,
    Subtype.IN_PASSAGE_RECOMBINATION: 1,
    Subtype.SUPPORTED: 0,
    Subtype.UNCLEAR: 0,
    Subtype.UNASSIGNED: 0,
}
assert set(SEVERITY) == set(Subtype), set(Subtype) - set(SEVERITY)
RECONCILABLE: Final = frozenset({Subtype.CROSS_PASSAGE_RECOMBINATION, Subtype.INJECTION})

PassageNumber = NewType("PassageNumber", int)


class Status(StrEnum):
    PRESENT = "present"
    BROADER = "broader"
    ANY = "any"
    ABSENT = "absent"
    NOT_ANNOTATED = "not_annotated"


class Slot(StrEnum):
    SUBJECT = "subject"
    PREDICATE = "predicate"
    OBJECT = "object"


@dataclass(frozen=True, slots=True, kw_only=True)
class Passages:
    texts: tuple[str, ...]

    @property
    def numbers(self) -> tuple[PassageNumber, ...]:
        return tuple(PassageNumber(number) for number in range(1, len(self.texts) + 1))


@dataclass(frozen=True, slots=True, kw_only=True)
class Tile:
    passage: PassageNumber
    claim_span: str
    passage_span: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Role:
    status: Status
    passages: tuple[PassageNumber, ...]


class SubstitutionKind(StrEnum):
    ENTITY = "entity"
    BROADER = "broader"


@dataclass(frozen=True, slots=True, kw_only=True)
class EntitySubstitution:
    source_passages: tuple[PassageNumber, ...]
    source_entity: str
    swapped_entity: str
    kind: SubstitutionKind

    @property
    def anchor(self) -> str:
        match self.kind:
            case SubstitutionKind.BROADER:
                return self.source_entity
            case SubstitutionKind.ENTITY:
                return self.swapped_entity
            case _:
                assert_never(self.kind)


@dataclass(frozen=True, slots=True, kw_only=True)
class PropositionOutcome:
    subtype: Subtype
    eligible: bool


ANY_PREDICATE: Final = Role(status=Status.ANY, passages=())


def rendered(passages: Passages, shown: Collection[PassageNumber]) -> str:
    return "\n\n".join(
        f"[Passage {number}] {text}"
        for number, text in zip(passages.numbers, passages.texts, strict=True)
        if number in shown
    )


def sentences(statement: str) -> list[str]:
    parts = [part.strip() for part in SENTENCE_BOUNDARY.split(statement) if part.strip() != ""]
    return parts if 0 < len(parts) else [statement.strip()]


def tiles(claim: str, passages: Passages) -> list[Tile]:
    found = [
        Tile(
            passage=number,
            claim_span=claim[block.a : block.a + block.size],
            passage_span=text[block.b : block.b + block.size],
        )
        for number, text in zip(passages.numbers, passages.texts, strict=True)
        for block in SequenceMatcher(None, claim, text, autojunk=False).get_matching_blocks()
        if TILE_CHARS_MIN <= block.size
    ]
    strongest = sorted(found, key=lambda tile: (len(tile.claim_span), tile.passage), reverse=True)
    return strongest[:TILES_MAX]


def rendered_tiles(found: Sequence[Tile]) -> str:
    if len(found) == 0:
        return f"No character-level tiles of at least {TILE_CHARS_MIN} characters were found."
    return "\n".join(tile_line(tile) for tile in found)


def tile_line(tile: Tile) -> str:
    return "\n  ".join(
        (
            f"- Passage {tile.passage} | {len(tile.claim_span)} characters",
            f"claim: {tile.claim_span!r}",
            f"passage: {tile.passage_span!r}",
        )
    )


def located(
    passages: Passages, forms: Sequence[str], selectors: Sequence[Sequence[str]]
) -> frozenset[PassageNumber]:
    found: set[PassageNumber] = set()
    for form in forms:
        if form.strip() == "":
            continue
        pattern = whole_span(form)
        found |= {
            number
            for number, text in zip(passages.numbers, passages.texts, strict=True)
            if pattern.search(text) is not None
        }
    for selector in selectors:
        patterns = [whole_span(span) for span in selector]
        found |= {
            number
            for number, text in zip(passages.numbers, passages.texts, strict=True)
            if selected(text, patterns)
        }
    return frozenset(found)


def whole_span(span: str) -> re.Pattern[str]:
    body = r"\s+".join(re.escape(token) for token in WHITESPACE.split(span.strip()))
    return re.compile(NOT_AFTER_A_WORD + body + NOT_BEFORE_A_WORD, re.IGNORECASE)


def selected(text: str, patterns: Sequence[re.Pattern[str]]) -> bool:
    position = 0
    for pattern in patterns:
        match = pattern.search(text, position)
        if match is None or SELECTOR_GAP_WORDS_MAX < len(
            WORD.findall(text[position : match.start()])
        ):
            return False
        position = match.end()
    return True


def role(anchors: Sequence[str], found: Mapping[str, frozenset[PassageNumber]]) -> Role:
    if len(anchors) == 0:
        return Role(status=Status.NOT_ANNOTATED, passages=())
    sets = [found[anchor] for anchor in anchors]
    if any(len(passages) == 0 for passages in sets):
        return Role(status=Status.ABSENT, passages=())
    first, *rest = sets
    return Role(status=Status.PRESENT, passages=tuple(sorted(first.intersection(*rest))))


def unfaithful_subtype(subject: Role, predicate: Role, object_: Role) -> Subtype:
    roles = (subject, predicate, object_)
    statuses = [role.status for role in roles]
    if Status.ABSENT in statuses:
        return Subtype.INJECTION
    if Status.NOT_ANNOTATED in statuses:
        return Subtype.UNASSIGNED
    constrained = [set(role.passages) for role in roles if role.status is not Status.ANY]
    if len(constrained) == 0:
        return Subtype.IN_PASSAGE_RECOMBINATION
    first, *rest = constrained
    if 0 < len(first.intersection(*rest)):
        return Subtype.IN_PASSAGE_RECOMBINATION
    return Subtype.CROSS_PASSAGE_RECOMBINATION


def governing(outcomes: Sequence[PropositionOutcome]) -> PropositionOutcome:
    assert 0 < len(outcomes), "a decomposed statement has at least one proposition"
    eligible = [outcome for outcome in outcomes if outcome.eligible]
    candidates = eligible if 0 < len(eligible) else outcomes
    return max(candidates, key=lambda outcome: SEVERITY[outcome.subtype])


def reconciled(
    outcome: PropositionOutcome, substitutions: Sequence[EntitySubstitution], passages: Passages
) -> Subtype:
    if outcome.subtype not in RECONCILABLE:
        return outcome.subtype
    for substitution in substitutions:
        if len(substitution.source_passages) != 1:
            LOGGER.info(
                "substitution %r names %d source passages, not 1: not reconciled",
                substitution.anchor,
                len(substitution.source_passages),
            )
            continue
        (source,) = substitution.source_passages
        anchor = substitution.anchor
        bare = TRAILING_GLOSS.sub("", anchor).strip()
        if source in located(passages, [anchor, bare], []):
            return Subtype.IN_PASSAGE_RECOMBINATION
    return outcome.subtype
