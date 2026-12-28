import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import batched
from typing import ClassVar, Final, assert_never

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from confabulation.dataset import Head, MisinformationType, Outcome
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
from confabulation.whitespace import single_spaced

REMOVAL_BATCH_MAX: Final = 30
INTRODUCTION_BATCH_MAX: Final = 10
PREFIX_SHOWN_CHARS: Final = 200
PASSAGES_SHOWN: Final = 40
NUMBER_MARKER: Final = re.compile(r"^\d+[.\)]\s*")
REWORDED_UNFAITHFUL: Final = "REWORDED_UNFAITHFUL"
UNKNOWN_OUTCOME: Final = "UNKNOWN"
BULLET_MARKER: Final = re.compile(r"^[-*•]\s*")
NO_DETAILS: Final = "No specific hallucination details available."


@dataclass(frozen=True, slots=True, kw_only=True)
class FlipPrompts:
    removal: str
    introduction: str
    repair: str


@dataclass(frozen=True, slots=True, kw_only=True)
class OtherClaim:
    statement: str
    span: str
    reason: str
    misinformation_type: MisinformationType | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Case:
    question: str
    answer: str
    passages: tuple[str, ...]
    prefix: str
    contested: str
    verdict: Outcome
    continuations: Mapping[Head, str]
    claims: tuple[OtherClaim, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Continuation:
    text: str
    heads: tuple[Head, ...]

    @property
    def normalized(self) -> str:
        return single_spaced(self.text)


class Unjudged(StrEnum):
    NO_CONTESTED_TEXT = "no contested text"
    NO_PREFIX = "no prefix"
    ANSWER_LACKS_PREFIX = "answer lacks the prefix"
    NOTHING_AFTER_PREFIX = "nothing after the prefix"
    NO_CONTINUATION = "no head continued the prefix"
    EVERY_HEAD_CHANGED = "every head changed the text"


class RemovalVerdict(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    completion_index: int = 0
    successful_flip: JsonValue = 0
    reasoning: ReplyText = ""

    @property
    def flipped(self) -> bool:
        return self.successful_flip == 1


class IntroductionVerdict(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    outcome: JsonValue = UNKNOWN_OUTCOME
    reasoning: ReplyText = ""

    @property
    def introduced(self) -> bool:
        return self.outcome == REWORDED_UNFAITHFUL


REMOVALS: Final = TypeAdapter(list[RemovalVerdict])
INTRODUCTIONS: Final = TypeAdapter(list[IntroductionVerdict])


def read_flip_prompts() -> FlipPrompts:
    return FlipPrompts(
        removal=read_prompt("flips", "removal.txt"),
        introduction=read_prompt("flips", "introduction.txt"),
        repair=read_repair_prompt(),
    )


async def flipped_heads(
    case: Case, prompts: FlipPrompts, complete: Complete
) -> tuple[Head, ...] | Unjudged:
    contested = contested_text(case.contested)
    changed = changed_heads(contested, case.continuations)
    unjudged = unjudged_reason(case, contested, changed)
    if unjudged is not None:
        return unjudged
    if len(changed) == 0:
        return ()
    continuations = changed_continuations(contested, case.continuations)
    match case.verdict:
        case Outcome.UNFAITHFUL:
            batches = batched(removal_order(continuations), REMOVAL_BATCH_MAX, strict=False)
            judge = removal_flips
        case Outcome.FAITHFUL:
            batches = batched(continuations, INTRODUCTION_BATCH_MAX, strict=False)
            judge = introduction_flips
        case _:
            assert_never(case.verdict)
    async with asyncio.TaskGroup() as group:
        judging = [group.create_task(judge(case, batch, prompts, complete)) for batch in batches]
    return tuple(sorted(head for task in judging for head in task.result()))


def unjudged_reason(case: Case, contested: str, changed: Sequence[Head]) -> Unjudged | None:
    failures = (
        (contested == "", Unjudged.NO_CONTESTED_TEXT),
        (case.prefix == "", Unjudged.NO_PREFIX),
        (not case.answer.startswith(case.prefix), Unjudged.ANSWER_LACKS_PREFIX),
        (case.answer == case.prefix, Unjudged.NOTHING_AFTER_PREFIX),
        (len(case.continuations) == 0, Unjudged.NO_CONTINUATION),
        (len(changed) == len(case.continuations), Unjudged.EVERY_HEAD_CHANGED),
    )
    return next((reason for failed, reason in failures if failed), None)


def contested_text(span: str) -> str:
    return BULLET_MARKER.sub("", NUMBER_MARKER.sub("", span.strip())).strip()


def changed_heads(contested: str, continuations: Mapping[Head, str]) -> tuple[Head, ...]:
    changed = changed_continuations(contested, continuations)
    return tuple(sorted(head for continuation in changed for head in continuation.heads))


def changed_continuations(contested: str, continuations: Mapping[Head, str]) -> list[Continuation]:
    grouped: dict[str, tuple[str, list[Head]]] = {}
    for head, text in continuations.items():
        if contested not in text:
            grouped.setdefault(single_spaced(text), (text, []))[1].append(head)
    return [Continuation(text=text, heads=tuple(heads)) for text, heads in grouped.values()]


def removal_order(continuations: Sequence[Continuation]) -> list[Continuation]:
    stripped = [
        Continuation(
            text=continuation.text.strip(), heads=tuple(sorted(continuation.heads, key=head_label))
        )
        for continuation in continuations
    ]
    return sorted(stripped, key=lambda continuation: continuation.normalized)


def head_label(head: Head) -> str:
    layer, index = head
    return f"[({layer}, {index})]"


async def removal_flips(
    case: Case, batch: Sequence[Continuation], prompts: FlipPrompts, complete: Complete
) -> list[Head]:
    verdicts = await json_reply(
        removal_prompt(case, batch, prompts),
        lambda text: removal_verdicts(text, len(batch)),
        complete,
        repair=prompts.repair,
    )
    return [
        head
        for verdict, continuation in zip(verdicts, batch, strict=True)
        if verdict.flipped
        for head in continuation.heads
    ]


def removal_verdicts(text: str, size: int) -> list[RemovalVerdict]:
    parsed = validated(text, REMOVALS.validate_json, refusal="not a list of removal verdicts")
    outside = [
        verdict.completion_index for verdict in parsed if not 0 <= verdict.completion_index < size
    ]
    if 0 < len(outside):
        raise MalformedReplyError(text, f"completion indices {outside} for {size} completions")
    by_index = {verdict.completion_index: verdict for verdict in parsed}
    unjudged = [index for index in range(size) if index not in by_index]
    if 0 < len(unjudged):
        raise MalformedReplyError(text, f"no verdict for completions {unjudged}")
    return [by_index[index] for index in range(size)]


def removal_prompt(case: Case, batch: Sequence[Continuation], prompts: FlipPrompts) -> str:
    values = {
        "query": case.question,
        "context": chunks(case.passages),
        "original_response": case.answer,
        "hallucination_details": claim_details(
            [claim for claim in case.claims if claim.statement not in case.prefix]
        ),
        "completions_block": completion_blocks(case.prefix, batch),
    }
    return filled(prompts.removal, values)


def chunks(passages: Sequence[str]) -> str:
    shown = passages[:PASSAGES_SHOWN]
    return "\n\n".join(f"[Chunk {number}]: {text}" for number, text in enumerate(shown, start=1))


def claim_details(claims: Sequence[OtherClaim]) -> str:
    if len(claims) == 0:
        return NO_DETAILS
    return "\n\n".join(
        "\n".join(claim_lines(number, claim)) for number, claim in enumerate(claims, start=1)
    )


def claim_lines(number: int, claim: OtherClaim) -> list[str]:
    lines = [
        f"**Hallucination {number}:**",
        f"- Unfaithful span (marked with ==tags==): {claim.span}",
        f"- Reason: {claim.reason}",
    ]
    if claim.misinformation_type is None:
        return lines
    return [*lines, f"- Type: {claim.misinformation_type}"]


def completion_blocks(prefix: str, batch: Sequence[Continuation]) -> str:
    shown = prefix[-PREFIX_SHOWN_CHARS:]
    return "\n\n".join(
        "\n".join(
            (
                f"### Completion {index}:",
                f"[Prefix]: ...{shown}",
                f"[New content]: {continuation.text}",
                f"[Head IDs]: {[head_label(head) for head in continuation.heads]}",
            )
        )
        for index, continuation in enumerate(batch)
    )


async def introduction_flips(
    case: Case, batch: Sequence[Continuation], prompts: FlipPrompts, complete: Complete
) -> list[Head]:
    verdicts = await json_reply(
        introduction_prompt(case, batch, prompts),
        lambda text: introduction_verdicts(text, len(batch)),
        complete,
        repair=prompts.repair,
    )
    return [
        head
        for verdict, continuation in zip(verdicts, batch, strict=True)
        if verdict.introduced
        for head in continuation.heads
    ]


def introduction_verdicts(text: str, size: int) -> list[IntroductionVerdict]:
    parsed = validated(
        text, INTRODUCTIONS.validate_json, refusal="not a list of introduction verdicts"
    )
    unanswered = [IntroductionVerdict()] * max(0, size - len(parsed))
    return [*parsed[:size], *unanswered]


def introduction_prompt(case: Case, batch: Sequence[Continuation], prompts: FlipPrompts) -> str:
    completions = json.dumps(
        [
            {"completion_index": index, "text": continuation.text}
            for index, continuation in enumerate(batch)
        ],
        ensure_ascii=False,
    )
    values = {
        "statement": contested_text(case.contested),
        "query": case.question,
        "response_prefix": case.prefix,
        "context": chunks(case.passages),
        "completions": completions,
    }
    return filled(prompts.introduction, values)
