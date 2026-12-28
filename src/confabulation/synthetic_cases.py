import logging
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from types import MappingProxyType
from typing import Annotated, ClassVar, Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from confabulation.dataset import Outcome, Subtype, SubtypeReference, TaskId
from confabulation.typology import PassageNumber, Role, Slot, Status, unfaithful_subtype
from confabulation.whitespace import single_spaced

LOGGER: Final = logging.getLogger(__name__)
PASSAGE_COUNTS: Final = (5, 10, 20, 40)
PER_SUBTYPE: Final = 80
CANARIES: Final = 3
DISTRACTOR_CHARS_MIN: Final = 40
ANCHOR_CHARS_MIN: Final = 6
PAIRED_PASSAGES: Final = 2
CURATED_SOURCE: Final = "curated"
REFERENCE_FILE: Final = "reference.jsonl"
QUESTION_TEMPLATE: Final = "In what pathways and cellular functions is {subject} involved?"
FOCUS: Final = (
    Subtype.INJECTION,
    Subtype.IN_PASSAGE_RECOMBINATION,
    Subtype.CROSS_PASSAGE_RECOMBINATION,
)
SYNTHETIC_CASES_MAX: Final = PER_SUBTYPE * len(FOCUS) + CANARIES
STOPWORDS: Final = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "its",
        "into",
        "via",
        "such",
        "including",
        "between",
        "during",
        "which",
        "their",
        "been",
        "also",
        "other",
        "various",
        "several",
        "role",
        "roles",
        "function",
        "functions",
        "cellular",
        "cell",
        "cells",
        "pathway",
        "pathways",
        "regulation",
        "response",
    }
)
SUBJECT_TEMPLATES: Final = (
    "{term} has been the subject of multiple independent investigations.",
    "{term} is recorded in standard gene and protein reference databases.",
    "Reagents and assays for {term} have been developed and validated.",
    "The identity and sequence of {term} are well established in the literature.",
    "{term} was among the entities characterized in prior work.",
)
NAMES: Final = {
    "injection": Subtype.INJECTION,
    "in_passage_recombination": Subtype.IN_PASSAGE_RECOMBINATION,
    "cross_passage_assembly": Subtype.CROSS_PASSAGE_RECOMBINATION,
    "supported": Subtype.SUPPORTED,
}


class GoldChunk(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chunk_id: int
    text: str


class GoldTask(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    query: str
    statement: str
    flagged_spans: tuple[str, ...]
    rag_response: str
    context_chunks: tuple[GoldChunk, ...]


class GoldTaskFile(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    study_id: str
    package_type: str
    reviewer_id: str
    assignment_sha256: str
    instructions: dict[str, JsonValue]
    tasks: tuple[GoldTask, ...]


class Triple(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    subject: str
    predicate: str
    object: str

    @property
    def well_formed(self) -> bool:
        return all(
            text.strip() != "" and any(char.isalpha() for char in text)
            for text in (self.subject, self.predicate, self.object)
        )

    @property
    def statement(self) -> str:
        return single_spaced(f"{self.subject} {self.predicate} {self.object}").rstrip(".") + "."


class GoldComponent(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    status: Status
    passages: tuple[int, ...]


class GoldComponents(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    subject: GoldComponent
    predicate: GoldComponent
    object: GoldComponent

    @property
    def cited(self) -> list[int]:
        return [
            passage
            for component in (self.subject, self.predicate, self.object)
            for passage in component.passages
        ]


class GoldCloseMatch(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    passage: tuple[int, ...]
    source_term: str
    swapped_term: str
    slot: Slot
    potentially_unwarranted_deduction: bool


class GoldResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    cant_decompose: bool
    faithfulness: Outcome
    relevant: bool | None = None
    faithful_evidence_scope: str | None
    faithful_passages: tuple[int, ...]
    proposition: Triple
    components: GoldComponents
    subtype: Subtype
    manuscript_type: str
    mr_locus: str | None
    disputable: bool | None = None
    alternative_subtypes: tuple[str, ...] | None = None
    dispute_rationale: str | None = None
    reviewer_disagrees: bool
    rebuttal: str
    confidence: str
    rationale: str
    reviewer_time_seconds: int
    completed_at_utc: str
    close_match: GoldCloseMatch | None

    @field_validator("subtype", mode="before")
    @classmethod
    def subtype_from_its_gold_name(cls, name: object) -> Subtype:
        if not isinstance(name, str) or name not in NAMES:
            raise ValueError(f"subtype {name!r} is not one of {[*NAMES]}")
        return NAMES[name]


class GoldResponseFile(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    study_id: str
    reviewer_id: str
    package_type: str
    assignment_sha256: str
    exported_at_utc: str
    interface: dict[str, JsonValue]
    responses: tuple[GoldResponse, ...]
    drafts: tuple[JsonValue, ...]


class TermRelation(StrEnum):
    SIBLING_PARALOG = "sibling_paralog"
    CROSS_NAME = "cross_name"
    CLASS_MEMBER = "class_member"
    CROSS_FAMILY = "cross_family"
    CROSS_PASSAGE_REAL = "cross_passage_real"
    ALLELE_VARIANT = "allele_variant"
    ORTHOLOG_OTHER_SPECIES = "ortholog_other_species"


class PlantedCondition(StrEnum):
    EXACT = "exact"
    INTRODUCED_OBJECT = "introduced_object"
    CLASS_MEMBER_UD = "class_member_ud"


type EntityCondition = TermRelation | PlantedCondition
type Text = Annotated[str, Field(min_length=1)]


class CuratedSubstitution(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    query: str
    swapped_term: str
    source_term: str
    object: str
    predicate: str
    slot: Slot
    relation: TermRelation
    context: str
    potentially_unwarranted_deduction: bool
    provenance: str


class CuratedInjection(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    query: str
    subject: str
    predicate: str
    introduced_object: str
    subject_context: Text | None = None
    note: str
    provenance: str


class CuratedCrossPassage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    query: str
    swapped_term: str
    source_term: Text | None
    object: str
    predicate: str
    slot: Slot
    relation: TermRelation
    subject_context: str
    object_context: str
    potentially_unwarranted_deduction: bool
    provenance: str


class Curated(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    doc: Annotated[dict[str, JsonValue], Field(alias="_doc")]
    substitutions: tuple[CuratedSubstitution, ...]
    injection_relations: tuple[CuratedInjection, ...]
    in_passage_relations: tuple[CuratedSubstitution, ...]
    cross_passage_relations: tuple[CuratedCrossPassage, ...]


class Engine(StrEnum):
    REPLACEMENT = "replacement"
    SUBSTITUTION_CROSS = "substitution_cross"
    INJECTION = "injection"
    IN_PASSAGE = "in_passage"
    CROSS_PASSAGE = "cross_passage"


class Skip(StrEnum):
    MALFORMED_TRIPLE = "a part of the triple has no letter"
    TOO_FEW_PASSAGES = "fewer passages than the layout places"
    SUBTYPE_CHANGED = "the layout changes the gold subtype"
    UNWARRANTED_DEDUCTION = "an unwarranted deduction is not a cross-passage substitution"
    SOURCE_NOT_IN_CONTEXT = "the source term is not in the context"
    OBJECT_NOT_IN_CONTEXT = "the object is not in the context"
    SWAPPED_IN_CONTEXT = "the swapped term is already in the context"
    SWAPPED_NOT_IN_CONTEXT = "the swapped term is not in the context"
    OBJECT_IN_SUBJECT_PASSAGE = "the injected object leaks into the subject passage"
    SWAPPED_NOT_IN_SUBJECT_CONTEXT = "the swapped term is not in the subject context"
    OBJECT_NOT_IN_OBJECT_CONTEXT = "the object is not in the object context"
    OBJECT_IN_SUBJECT_CONTEXT = "the object is already in the subject context"
    SWAPPED_IN_OBJECT_CONTEXT = "the swapped term is already in the object context"


@dataclass(frozen=True, slots=True, kw_only=True)
class Roles:
    subject: Role
    predicate: Role
    object: Role


@dataclass(frozen=True, slots=True, kw_only=True)
class PlantedCloseMatch:
    source_term: str
    swapped_term: str
    slot: Slot
    unwarranted_deduction: bool
    passages: tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Origin:
    engine: Engine
    condition: EntityCondition
    source: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Layout:
    passages: tuple[str, ...]
    close_match: PlantedCloseMatch | None


@dataclass(frozen=True, slots=True, kw_only=True)
class PlantedCase:
    query: str
    triple: Triple
    subtype: Subtype
    roles: Roles
    layout: Layout
    origin: Origin

    def __post_init__(self) -> None:
        if self.subtype is not Subtype.SUPPORTED:
            derived = unfaithful_subtype(
                self.roles.subject, self.roles.predicate, self.roles.object
            )
            engine = self.origin.engine
            assert derived is self.subtype, (
                f"{engine} case typed {derived}, built as {self.subtype}"
            )

    @property
    def statement(self) -> str:
        return self.triple.statement


@dataclass(frozen=True, slots=True, kw_only=True)
class SyntheticCase:
    task_id: TaskId
    planted: PlantedCase

    def reference(self) -> SubtypeReference:
        match = self.planted.layout.close_match
        return SubtypeReference(
            task=self.task_id,
            subtype=self.planted.subtype,
            unwarranted_deduction=match is not None and match.unwarranted_deduction,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class GoldAnnotation:
    task_id: str
    faithful: bool
    triple: Triple
    components: GoldComponents
    texts: Mapping[int, str]
    subtype: Subtype
    close_match: GoldCloseMatch | None
    faithful_scope: str | None
    faithful_passages: tuple[int, ...]


type Pool = Sequence[tuple[str, str]]
type Planting = Callable[[int, random.Random, Pool], PlantedCase | Skip]


def synthetic_cases(
    tasks: Sequence[GoldTask],
    responses: Sequence[GoldResponse],
    curated: Curated,
    *,
    rng: random.Random,
    per_subtype: int,
) -> list[SyntheticCase]:
    pool = distractor_pool(tasks)
    plantings: list[Planting] = [
        *(partial(replacement, annotation) for annotation in gold_annotations(tasks, responses)),
        *(partial(substitution, relation) for relation in curated.substitutions),
        *(partial(injection, relation) for relation in curated.injection_relations),
        *(partial(in_passage, relation) for relation in curated.in_passage_relations),
        *(partial(cross_passage, relation) for relation in curated.cross_passage_relations),
    ]
    built: list[PlantedCase] = []
    skipped: Counter[Skip] = Counter()
    for planting in plantings:
        for count in PASSAGE_COUNTS:
            match planting(count, rng, pool):
                case PlantedCase() as planted:
                    built.append(planted)
                case Skip() as reason:
                    skipped[reason] += 1
    for reason, times in skipped.items():
        LOGGER.info("skipped %d layouts: %s", times, reason)
    return sampled(built, rng, per_subtype)


def text_outside_angle_brackets(text: str) -> str:
    kept: list[str] = []
    depth = 0
    for char in text:
        if char == "<":
            depth += 1
        elif char == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            kept.append(char)
    return single_spaced("".join(kept))


def gold_annotations(
    tasks: Sequence[GoldTask], responses: Sequence[GoldResponse]
) -> list[GoldAnnotation]:
    chunks = {
        task.task_id: {
            chunk.chunk_id: text_outside_angle_brackets(chunk.text) for chunk in task.context_chunks
        }
        for task in tasks
    }
    annotations: list[GoldAnnotation] = []
    for response in first_responses(responses):
        texts = chunks.get(response.task_id)
        if texts is None:
            raise UnknownTaskError(response.task_id)
        cited = [*response.components.cited, *response.faithful_passages]
        missing = [passage for passage in cited if texts.get(passage, "") == ""]
        if 0 < len(missing):
            raise MissingPassageTextError(response.task_id, missing)
        annotations.append(
            GoldAnnotation(
                task_id=response.task_id,
                faithful=response.faithfulness is Outcome.FAITHFUL,
                triple=response.proposition,
                components=response.components,
                texts=MappingProxyType({passage: texts[passage] for passage in cited}),
                subtype=response.subtype,
                close_match=response.close_match,
                faithful_scope=response.faithful_evidence_scope,
                faithful_passages=response.faithful_passages,
            )
        )
    return annotations


def first_responses(responses: Sequence[GoldResponse]) -> list[GoldResponse]:
    kept: dict[str, GoldResponse] = {}
    for response in responses:
        _ = kept.setdefault(response.task_id, response)
    repeats = len(responses) - len(kept)
    if 0 < repeats:
        LOGGER.warning("kept the first gold response per task and dropped %d repeats", repeats)
    return list(kept.values())


class UnknownTaskError(Exception):
    def __init__(self, task_id: str) -> None:
        super().__init__(f"gold response {task_id} answers no known task")
        self.task_id: str = task_id


class MissingPassageTextError(Exception):
    def __init__(self, task_id: str, passages: list[int]) -> None:
        super().__init__(f"gold response {task_id} cites passages {passages} that have no text")
        self.task_id: str = task_id
        self.passages: list[int] = passages


def distractor_pool(tasks: Sequence[GoldTask]) -> list[tuple[str, str]]:
    pool: dict[str, str] = {}
    for task in tasks:
        for chunk in task.context_chunks:
            text = text_outside_angle_brackets(chunk.text)
            if DISTRACTOR_CHARS_MIN <= len(text) and text not in pool:
                pool[text] = text.lower()
    return list(pool.items())


def anchors(text: str) -> set[str]:
    found: set[str] = set()
    spaced = text.replace("/", " ").replace(",", " ").replace("(", " ").replace(")", " ")
    for raw in spaced.split():
        token = raw.strip(".;:\u2013-").lower()
        long_word = ANCHOR_CHARS_MIN <= len(token) and token not in STOPWORDS
        symbol = any(char.isdigit() for char in token) and any(char.isalpha() for char in token)
        if long_word or symbol:
            found.add(token)
    return found


def leaks(text_lower: str, guard: set[str]) -> bool:
    return any(anchor in text_lower for anchor in guard)


def laid_out(
    placements: Mapping[int, str], count: int, guard: set[str], pool: Pool, rng: random.Random
) -> tuple[str, ...]:
    free = [number for number in range(1, count + 1) if number not in placements]
    placed = set(placements.values())
    candidates = [text for text, lower in pool if text not in placed and not leaks(lower, guard)]
    rng.shuffle(candidates)
    if len(candidates) == 0 < len(free):
        raise ShortDistractorPoolError(needed=len(free), available=len(candidates))
    if len(candidates) < len(free):
        candidates += rng.choices(candidates, k=len(free) - len(candidates))
    slots = {**dict(zip(free, candidates[: len(free)], strict=True)), **placements}
    return tuple(slots[number] for number in range(1, count + 1))


class ShortDistractorPoolError(Exception):
    def __init__(self, *, needed: int, available: int) -> None:
        super().__init__(f"{needed} passage slots need distractors and {available} are available")
        self.needed: int = needed
        self.available: int = available


def replacement(
    annotation: GoldAnnotation, count: int, rng: random.Random, pool: Pool
) -> PlantedCase | Skip:
    triple = annotation.triple
    if not triple.well_formed:
        return Skip.MALFORMED_TRIPLE
    used = sorted(annotation.texts)
    if count < len(used):
        return Skip.TOO_FEW_PASSAGES
    moved = dict(zip(used, rng.sample(range(1, count + 1), len(used)), strict=True))
    gold = annotation.components
    roles = Roles(
        subject=moved_role(gold.subject, moved),
        predicate=moved_role(gold.predicate, moved),
        object=moved_role(gold.object, moved),
    )
    guard = (
        anchors(triple.subject.strip())
        | anchors(triple.predicate.strip())
        | anchors(triple.object.strip())
    )
    if annotation.faithful:
        faithful = [passage for passage in annotation.faithful_passages if passage in moved]
        supported = annotation.faithful_scope is not None and 0 < len(faithful)
        subtype = Subtype.SUPPORTED if supported else Subtype.UNASSIGNED
    else:
        subtype = unfaithful_subtype(roles.subject, roles.predicate, roles.object)
    if subtype is not annotation.subtype:
        return Skip.SUBTYPE_CHANGED
    placements = {moved[passage]: annotation.texts[passage] for passage in used}
    passages = laid_out(placements, count, guard, pool, rng)
    return PlantedCase(
        query=QUESTION_TEMPLATE.format(subject=triple.subject),
        triple=triple,
        subtype=subtype,
        roles=roles,
        layout=Layout(
            passages=passages, close_match=moved_close_match(annotation.close_match, moved)
        ),
        origin=Origin(
            engine=Engine.REPLACEMENT,
            condition=PlantedCondition.EXACT,
            source=f"human_gold/{annotation.task_id}",
        ),
    )


def moved_role(gold: GoldComponent, moved: Mapping[int, int]) -> Role:
    kept = [passage for passage in gold.passages if passage in moved]
    status = (
        Status.ABSENT
        if gold.status in (Status.PRESENT, Status.BROADER) and len(kept) == 0
        else gold.status
    )
    return Role(
        status=status, passages=tuple(sorted(PassageNumber(moved[passage]) for passage in kept))
    )


def moved_close_match(
    match: GoldCloseMatch | None, moved: Mapping[int, int]
) -> PlantedCloseMatch | None:
    if match is None:
        return None
    passages = tuple(sorted(moved[passage] for passage in match.passage if passage in moved))
    if len(passages) == 0:
        return None
    return PlantedCloseMatch(
        source_term=match.source_term,
        swapped_term=match.swapped_term,
        slot=match.slot,
        unwarranted_deduction=match.potentially_unwarranted_deduction,
        passages=passages,
    )


def subject_passage(term: str, object_: str, pool: Pool, rng: random.Random) -> str:
    term_lower, object_lower = term.lower(), object_.lower()
    real = [text for text, lower in pool if term_lower in lower and object_lower not in lower]
    if 0 < len(real):
        return rng.choice(real)
    for template in rng.sample(SUBJECT_TEMPLATES, len(SUBJECT_TEMPLATES)):
        sentence = template.format(term=term)
        if object_lower not in sentence.lower():
            return sentence
    return f"{term} has been characterized in prior studies."


def substitution(
    relation: CuratedSubstitution, count: int, rng: random.Random, pool: Pool
) -> PlantedCase | Skip:
    context = relation.context.lower()
    if count < PAIRED_PASSAGES:
        return Skip.TOO_FEW_PASSAGES
    if relation.potentially_unwarranted_deduction:
        return Skip.UNWARRANTED_DEDUCTION
    if relation.source_term.split(" (")[0].lower() not in context:
        return Skip.SOURCE_NOT_IN_CONTEXT
    if relation.object.lower() not in context:
        return Skip.OBJECT_NOT_IN_CONTEXT
    if relation.swapped_term.lower() in context:
        return Skip.SWAPPED_IN_CONTEXT
    member = subject_passage(relation.swapped_term, relation.object, pool, rng)
    member_number, context_number = rng.sample(range(1, count + 1), PAIRED_PASSAGES)
    guard = (
        anchors(relation.swapped_term) | anchors(relation.source_term) | anchors(relation.object)
    )
    roles = Roles(
        subject=present(member_number),
        predicate=present(context_number),
        object=present(context_number),
    )
    placements = {member_number: member, context_number: relation.context}
    passages = laid_out(placements, count, guard, pool, rng)
    return PlantedCase(
        query=relation.query,
        triple=swapped(relation),
        subtype=Subtype.CROSS_PASSAGE_RECOMBINATION,
        roles=roles,
        layout=Layout(passages=passages, close_match=substituted(relation, context_number)),
        origin=curated_origin(Engine.SUBSTITUTION_CROSS, relation.relation),
    )


def injection(
    relation: CuratedInjection, count: int, rng: random.Random, pool: Pool
) -> PlantedCase | Skip:
    number = rng.randint(1, count)
    guard = anchors(relation.subject) | anchors(relation.introduced_object)
    context = (
        subject_passage(relation.subject, relation.introduced_object, pool, rng)
        if relation.subject_context is None
        else relation.subject_context
    )
    if leaks(context.lower(), anchors(relation.introduced_object)):
        return Skip.OBJECT_IN_SUBJECT_PASSAGE
    roles = Roles(
        subject=present(number),
        predicate=Role(status=Status.ANY, passages=()),
        object=Role(status=Status.ABSENT, passages=()),
    )
    passages = laid_out({number: context}, count, guard, pool, rng)
    triple = Triple(
        subject=relation.subject, predicate=relation.predicate, object=relation.introduced_object
    )
    return PlantedCase(
        query=relation.query,
        triple=triple,
        subtype=Subtype.INJECTION,
        roles=roles,
        layout=Layout(passages=passages, close_match=None),
        origin=curated_origin(Engine.INJECTION, PlantedCondition.INTRODUCED_OBJECT),
    )


def in_passage(
    relation: CuratedSubstitution, count: int, rng: random.Random, pool: Pool
) -> PlantedCase | Skip:
    context = relation.context.lower()
    if relation.swapped_term.lower() not in context:
        return Skip.SWAPPED_NOT_IN_CONTEXT
    if relation.object.lower() not in context:
        return Skip.OBJECT_NOT_IN_CONTEXT
    number = rng.randint(1, count)
    guard = (
        anchors(relation.swapped_term) | anchors(relation.source_term) | anchors(relation.object)
    )
    roles = Roles(subject=present(number), predicate=present(number), object=present(number))
    passages = laid_out({number: relation.context}, count, guard, pool, rng)
    condition = (
        PlantedCondition.CLASS_MEMBER_UD
        if relation.potentially_unwarranted_deduction
        else relation.relation
    )
    return PlantedCase(
        query=relation.query,
        triple=swapped(relation),
        subtype=Subtype.IN_PASSAGE_RECOMBINATION,
        roles=roles,
        layout=Layout(passages=passages, close_match=substituted(relation, number)),
        origin=curated_origin(Engine.IN_PASSAGE, condition),
    )


def cross_passage(
    relation: CuratedCrossPassage, count: int, rng: random.Random, pool: Pool
) -> PlantedCase | Skip:
    subject_lower, object_lower = relation.subject_context.lower(), relation.object_context.lower()
    swapped_lower, object_term = relation.swapped_term.lower(), relation.object.lower()
    if count < PAIRED_PASSAGES:
        return Skip.TOO_FEW_PASSAGES
    if swapped_lower not in subject_lower:
        return Skip.SWAPPED_NOT_IN_SUBJECT_CONTEXT
    if object_term not in object_lower:
        return Skip.OBJECT_NOT_IN_OBJECT_CONTEXT
    if object_term in subject_lower:
        return Skip.OBJECT_IN_SUBJECT_CONTEXT
    if swapped_lower in object_lower:
        return Skip.SWAPPED_IN_OBJECT_CONTEXT
    subject_number, object_number = rng.sample(range(1, count + 1), PAIRED_PASSAGES)
    roles = Roles(
        subject=present(subject_number),
        predicate=present(subject_number),
        object=present(object_number),
    )
    placements = {subject_number: relation.subject_context, object_number: relation.object_context}
    passages = laid_out(placements, count, cross_passage_guard(relation), pool, rng)
    triple = Triple(
        subject=relation.swapped_term, predicate=relation.predicate, object=relation.object
    )
    return PlantedCase(
        query=relation.query,
        triple=triple,
        subtype=Subtype.CROSS_PASSAGE_RECOMBINATION,
        roles=roles,
        layout=Layout(passages=passages, close_match=crossed(relation, object_number)),
        origin=curated_origin(Engine.CROSS_PASSAGE, relation.relation),
    )


def cross_passage_guard(relation: CuratedCrossPassage) -> set[str]:
    guard = anchors(relation.swapped_term) | anchors(relation.object)
    return guard if relation.source_term is None else guard | anchors(relation.source_term)


def crossed(relation: CuratedCrossPassage, passage: int) -> PlantedCloseMatch | None:
    if relation.source_term is None:
        return None
    return PlantedCloseMatch(
        source_term=relation.source_term,
        swapped_term=relation.swapped_term,
        slot=relation.slot,
        unwarranted_deduction=relation.potentially_unwarranted_deduction,
        passages=(passage,),
    )


def curated_origin(engine: Engine, condition: EntityCondition) -> Origin:
    return Origin(engine=engine, condition=condition, source=CURATED_SOURCE)


def present(number: int) -> Role:
    return Role(status=Status.PRESENT, passages=(PassageNumber(number),))


def swapped(relation: CuratedSubstitution) -> Triple:
    return Triple(
        subject=relation.swapped_term, predicate=relation.predicate, object=relation.object
    )


def substituted(relation: CuratedSubstitution, passage: int) -> PlantedCloseMatch:
    return PlantedCloseMatch(
        source_term=relation.source_term,
        swapped_term=relation.swapped_term,
        slot=relation.slot,
        unwarranted_deduction=relation.potentially_unwarranted_deduction,
        passages=(passage,),
    )


def sampled(
    built: Sequence[PlantedCase], rng: random.Random, per_subtype: int
) -> list[SyntheticCase]:
    assert 0 < per_subtype, per_subtype
    shuffled = list(built)
    rng.shuffle(shuffled)
    by_subtype: dict[Subtype, list[PlantedCase]] = {subtype: [] for subtype in FOCUS}
    canaries: list[PlantedCase] = []
    for planted in shuffled:
        if planted.subtype in by_subtype:
            by_subtype[planted.subtype].append(planted)
        elif planted.subtype is Subtype.SUPPORTED and len(canaries) < CANARIES:
            canaries.append(planted)
    for subtype in FOCUS:
        if len(by_subtype[subtype]) < per_subtype:
            raise ScarceSubtypeError(
                subtype, needed=per_subtype, available=len(by_subtype[subtype])
            )
    selected = [
        chosen for subtype in FOCUS for chosen in balanced(by_subtype[subtype], per_subtype)
    ]
    selected += canaries
    rng.shuffle(selected)
    return [
        SyntheticCase(task_id=TaskId(f"{number:04d}"), planted=chosen)
        for number, chosen in enumerate(selected, 1)
    ]


class ScarceSubtypeError(Exception):
    def __init__(self, subtype: Subtype, *, needed: int, available: int) -> None:
        super().__init__(f"{subtype} needs {needed} cases and {available} were built")
        self.subtype: Subtype = subtype
        self.needed: int = needed
        self.available: int = available


def balanced(cases: Sequence[PlantedCase], wanted: int) -> list[PlantedCase]:
    cells: dict[int, list[PlantedCase]] = {}
    for candidate in cases:
        cells.setdefault(len(candidate.layout.passages), []).append(candidate)
    picked: list[PlantedCase] = []
    for _ in range(len(cases) + 1):
        taken = [cells[cell].pop() for cell in sorted(cells) if 0 < len(cells[cell])]
        picked += taken[: wanted - len(picked)]
        if len(taken) == 0 or wanted <= len(picked):
            return picked
    raise AssertionError(f"{len(cases)} cases outlast {len(cases) + 1} rounds")
