import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, ClassVar, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    TypeAdapter,
)

from confabulation.dataset import SPAN_TAG, Subtype
from confabulation.replies import (
    REPLY_CONFIG,
    Complete,
    MalformedReplyError,
    ReplyText,
    filled,
    json_reply,
    read_prompt,
    read_repair_prompt,
    validated,
)
from confabulation.typology import (
    ANY_PREDICATE,
    EntitySubstitution,
    PassageNumber,
    Passages,
    PropositionOutcome,
    Slot,
    SubstitutionKind,
    governing,
    located,
    reconciled,
    rendered,
    rendered_tiles,
    role,
    sentences,
    tiles,
    unfaithful_subtype,
)

NO_FLAGGED_CONTENT: Final = "None."
SELECTOR_SPANS_MIN: Final = 2
SELECTOR_SPANS_MAX: Final = 8
PROPOSITIONS_MAX: Final = 32
ANCHORS_MAX: Final = 64
FORMS_MAX: Final = 32
PASSAGES_CITED_MAX: Final = 64
SHARED_RULES: Final = "{shared_rules}"
SUBTYPING_FOLDER: Final = "subtyping"
UNNAMED_SLOT: Final = "None"

type Anchors = Annotated[tuple[ReplyText, ...], Field(max_length=ANCHORS_MAX)]
type Propositions = Annotated[tuple[Proposition, ...], Field(max_length=PROPOSITIONS_MAX)]
type Selector = Annotated[tuple[ReplyText, ...], Field(max_length=SELECTOR_SPANS_MAX)]
type CitedPassages = Annotated[
    tuple[StrictInt | ReplyText | None, ...], Field(max_length=PASSAGES_CITED_MAX)
]


@dataclass(frozen=True, slots=True, kw_only=True)
class SubtypingPrompts:
    decompose: str
    ground: str
    relation: str
    close_match: str
    reconsider: str
    repair: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Models:
    main: Complete
    grounding: Complete


@dataclass(frozen=True, slots=True, kw_only=True)
class Task:
    question: str
    answer: str
    statement: str
    flagged_spans: tuple[str, ...]
    passages: Passages


@dataclass(frozen=True, slots=True, kw_only=True)
class Inquiry:
    task: Task
    prompts: SubtypingPrompts
    models: Models


@dataclass(frozen=True, slots=True, kw_only=True)
class Assignment:
    subtype: Subtype
    unwarranted_deduction: bool


class CloseMatch(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    close_copy: JsonValue = False
    entity_substitution: JsonValue = False
    broader_substitution: JsonValue = False
    broader_substitution_reason: ReplyText = ""
    source_passage: CitedPassages | None = None
    source_entity: ReplyText = ""
    swapped_entity: ReplyText = ""
    swapped_slot: Slot | Literal[""] = ""
    explanation: ReplyText = ""

    @property
    def swaps_entity(self) -> bool:
        return bool(self.entity_substitution)

    @property
    def swaps_broader(self) -> bool:
        return bool(self.broader_substitution)


class Proposition(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    subject: ReplyText | None = ""
    predicate: ReplyText | None = ""
    object: ReplyText | None = ""
    subject_anchors: Anchors | None = None
    object_anchors: Anchors | None = None
    background: JsonValue = False
    depends_on: JsonValue = None

    @property
    def eligible(self) -> bool:
        return self.depends_on is None and not bool(self.background)

    @property
    def named_subject_anchors(self) -> list[str]:
        return named_anchors(self.subject_anchors)

    @property
    def named_object_anchors(self) -> list[str]:
        return named_anchors(self.object_anchors)


class Decomposition(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    cant_decompose: JsonValue = False
    propositions: Propositions | None = None
    reasoning: ReplyText = ""

    @property
    def stated(self) -> tuple[Proposition, ...]:
        return () if self.propositions is None else self.propositions

    @property
    def decomposed(self) -> bool:
        return not bool(self.cant_decompose) and 0 < len(self.stated)


class Grounding(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    anchor: ReplyText | None = None
    attested_forms: Annotated[tuple[ReplyText, ...], Field(max_length=FORMS_MAX)] | None = None
    attested_selectors: Annotated[tuple[Selector, ...], Field(max_length=FORMS_MAX)] | None = None
    reasoning: ReplyText | None = None

    @property
    def forms(self) -> tuple[str, ...]:
        return () if self.attested_forms is None else self.attested_forms

    @property
    def selectors(self) -> tuple[Selector, ...]:
        attested = () if self.attested_selectors is None else self.attested_selectors
        return tuple(
            selector
            for selector in attested
            if SELECTOR_SPANS_MIN <= len(selector) and all(span.strip() for span in selector)
        )


GROUNDINGS: Final = TypeAdapter(list[Grounding])
JSON_REPLY: Final = TypeAdapter[JsonValue](JsonValue)


@dataclass(frozen=True, slots=True, kw_only=True)
class ShownCloseMatch:
    match: CloseMatch
    source_passages: tuple[PassageNumber, ...]
    previous_json: str


class Relation(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    asserts_relation: JsonValue = False
    passages: CitedPassages | None = None
    quote: ReplyText = ""
    explanation: ReplyText = ""


def named_anchors(anchors: Sequence[str] | None) -> list[str]:
    if anchors is None:
        return []
    return [anchor for anchor in anchors if anchor.strip() != ""]


def flagged_spans(span: str, statement: str) -> tuple[str, ...]:
    pieces = (piece.strip() for piece in span.split(SPAN_TAG)[1::2])
    return tuple(piece for piece in pieces if piece != "" and piece in statement)


def read_subtyping_prompts() -> SubtypingPrompts:
    rules = read_prompt(SUBTYPING_FOLDER, "grounding-rules.md")
    ground = read_prompt(SUBTYPING_FOLDER, "ground.txt")
    assert ground.count(SHARED_RULES) == 1, f"{SHARED_RULES} occurs {ground.count(SHARED_RULES)}"
    return SubtypingPrompts(
        decompose=read_prompt(SUBTYPING_FOLDER, "decompose.txt"),
        ground=ground.replace(SHARED_RULES, rules),
        relation=read_prompt(SUBTYPING_FOLDER, "relation-check.txt"),
        close_match=read_prompt(SUBTYPING_FOLDER, "close-match.txt"),
        reconsider=read_prompt(SUBTYPING_FOLDER, "close-match-reconsider.txt"),
        repair=read_repair_prompt(),
    )


async def assignment(task: Task, prompts: SubtypingPrompts, models: Models) -> Assignment:
    inquiry = Inquiry(task=task, prompts=prompts, models=models)
    substitutions = [
        substitution
        for sentence in sentences(task.statement)
        if (substitution := await close_match(sentence, inquiry)) is not None
    ]
    deduction = any(substitution.kind is SubstitutionKind.BROADER for substitution in substitutions)
    decomposition = await json_reply(
        filled(
            prompts.decompose,
            {"query": task.question, "response": task.answer, "statement": task.statement},
        ),
        lambda text: typed(Decomposition, text),
        models.main,
        repair=prompts.repair,
    )
    if not decomposition.decomposed:
        return Assignment(subtype=Subtype.UNCLEAR, unwarranted_deduction=deduction)
    grounded: dict[str, frozenset[PassageNumber]] = {}
    outcomes: list[PropositionOutcome] = []
    for proposition in decomposition.stated:
        anchors = [*proposition.named_subject_anchors, *proposition.named_object_anchors]
        grounded |= await ground(anchors, grounded, inquiry)
        outcomes.append(await proposition_outcome(proposition, grounded, inquiry))
    subtype = reconciled(governing(outcomes), substitutions, task.passages)
    return Assignment(subtype=subtype, unwarranted_deduction=deduction)


async def close_match(sentence: str, inquiry: Inquiry) -> EntitySubstitution | None:
    passages, prompts, main = inquiry.task.passages, inquiry.prompts, inquiry.models.main
    found = tiles(sentence, passages)
    numbers = list(dict.fromkeys(tile.passage for tile in found))
    shown = {"tiles": rendered_tiles(found), "passages": rendered(passages, numbers)}
    first = await json_reply(
        filled(prompts.close_match, {"statement": sentence, **shown}),
        shown_close_match,
        main,
        repair=prompts.repair,
    )
    inconsistency = close_match_inconsistency(first.match)
    if inconsistency is None:
        return substitution(first)
    values = {
        "statement": sentence,
        "previous_json": first.previous_json,
        "inconsistency_note": inconsistency,
        **shown,
    }
    reconsidered = await json_reply(
        filled(prompts.reconsider, values), shown_close_match, main, repair=prompts.repair
    )
    return substitution(reconsidered)


def shown_close_match(text: str) -> ShownCloseMatch:
    match = typed(CloseMatch, text)
    return ShownCloseMatch(
        match=match,
        source_passages=passage_numbers(text, match.source_passage),
        previous_json=json.dumps(JSON_REPLY.validate_json(text)),
    )


def passage_numbers(
    text: str, cited: Sequence[int | str | None] | None
) -> tuple[PassageNumber, ...]:
    if cited is None:
        return ()
    numbers: list[PassageNumber] = []
    for written in (str(number) for number in cited):
        if not written.lstrip("-").isdigit():
            continue
        try:
            numbers.append(PassageNumber(int(written)))
        except ValueError as error:
            reason = f"source passage {written!r} is not a number"
            raise MalformedReplyError(text, reason) from error
    return tuple(numbers)


def substitution(shown: ShownCloseMatch) -> EntitySubstitution | None:
    match = shown.match
    if not (match.swaps_entity or match.swaps_broader):
        return None
    return EntitySubstitution(
        source_passages=shown.source_passages,
        source_entity=match.source_entity,
        swapped_entity=match.swapped_entity,
        kind=SubstitutionKind.BROADER if match.swaps_broader else SubstitutionKind.ENTITY,
    )


def close_match_inconsistency(reply: CloseMatch) -> str | None:
    named = reply.source_entity.strip() != "" or reply.swapped_entity.strip() != ""
    entity, broader = reply.swaps_entity, reply.swaps_broader
    if entity and broader:
        return "both entity_substitution and broader_substitution are true; exactly one must be."
    if named and not (entity or broader):
        return (
            "source_entity/swapped_entity are populated but both entity_substitution and "
            "broader_substitution are false."
        )
    if (entity or broader) and not named:
        return "a substitution flag is true but source_entity/swapped_entity are empty."
    return None


async def proposition_outcome(
    proposition: Proposition, grounded: Mapping[str, frozenset[PassageNumber]], inquiry: Inquiry
) -> PropositionOutcome:
    subject = role(proposition.named_subject_anchors, grounded)
    object_ = role(proposition.named_object_anchors, grounded)
    eligible = proposition.eligible
    overlap = sorted(set(subject.passages) & set(object_.passages))
    if 0 < len(overlap) and await relation_asserted(proposition, overlap, inquiry):
        return PropositionOutcome(subtype=Subtype.SUPPORTED, eligible=eligible)
    return PropositionOutcome(
        subtype=unfaithful_subtype(subject, ANY_PREDICATE, object_),
        eligible=eligible,
    )


async def ground(
    anchors: Sequence[str], grounded: Mapping[str, frozenset[PassageNumber]], inquiry: Inquiry
) -> dict[str, frozenset[PassageNumber]]:
    task = inquiry.task
    new = [anchor for anchor in anchors if anchor not in grounded]
    if len(new) == 0:
        return {}
    values = {
        "query": task.question,
        "anchors": "\n".join(f"- {anchor}" for anchor in new),
        "flagged_content": (
            NO_FLAGGED_CONTENT if len(task.flagged_spans) == 0 else "\n".join(task.flagged_spans)
        ),
        "passages": rendered(task.passages, task.passages.numbers),
    }
    replies = await json_reply(
        filled(inquiry.prompts.ground, values),
        groundings,
        inquiry.models.grounding,
        repair=inquiry.prompts.repair,
    )
    return {anchor: anchor_passages(anchor, replies, task.passages) for anchor in new}


def groundings(text: str) -> dict[str, Grounding]:
    reply = validated(text, JSON_REPLY.validate_json, refusal="not JSON")
    if not isinstance(reply, list):
        return {}
    replies = validated(text, GROUNDINGS.validate_json, refusal="not a list of groundings")
    return {grounding.anchor: grounding for grounding in replies if grounding.anchor is not None}


def anchor_passages(
    anchor: str, replies: Mapping[str, Grounding], passages: Passages
) -> frozenset[PassageNumber]:
    reply = replies.get(anchor)
    if reply is None:
        return located(passages, [anchor], [])
    return located(passages, [anchor, *reply.forms], reply.selectors)


async def relation_asserted(
    proposition: Proposition, overlap: Sequence[PassageNumber], inquiry: Inquiry
) -> bool:
    values = {
        "query": inquiry.task.question,
        "subject": slot_text(proposition.subject),
        "predicate": slot_text(proposition.predicate),
        "object": slot_text(proposition.object),
        "passages": rendered(inquiry.task.passages, overlap),
    }
    return await json_reply(
        filled(inquiry.prompts.relation, values),
        lambda text: bool(typed(Relation, text).asserts_relation),
        inquiry.models.main,
        repair=inquiry.prompts.repair,
    )


def slot_text(slot: str | None) -> str:
    return UNNAMED_SLOT if slot is None else slot


def typed[Parsed: BaseModel](reply_type: type[Parsed], text: str) -> Parsed:
    return validated(text, reply_type.model_validate_json, refusal=f"not a {reply_type.__name__}")
