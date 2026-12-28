import asyncio
import json
import logging
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from types import MappingProxyType
from typing import ClassVar, Final, NewType, override

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from confabulation.dataset import (
    GradedStatement,
    Statement,
    StatementIndex,
    flagged_statements,
    labelled_statements,
)
from confabulation.replies import (
    REPLY_ATTEMPTS_MAX,
    REPLY_CONFIG,
    REPLY_EXCERPT_CHARS,
    Complete,
    ReplyText,
    filled,
    read_prompt,
    replied,
    validated,
)
from confabulation.whitespace import single_spaced

BATCH_STATEMENTS_MAX: Final = 10
CORRECTIVE_ATTEMPTS_MAX: Final = 2
JUDGEABLE_FLAGS: Final = (0, 1)
STATEMENT_CALLS_MAX: Final = (CORRECTIVE_ATTEMPTS_MAX + 1) * REPLY_ATTEMPTS_MAX
BATCH_CALLS_MAX: Final = REPLY_ATTEMPTS_MAX + BATCH_STATEMENTS_MAX * STATEMENT_CALLS_MAX
STATEMENT_EXCERPT_CHARS: Final = 120
SPACING_START_TAGS: Final = frozenset({"br", "p", "div", "li", "tr", "td"})
SPACING_END_TAGS: Final = frozenset({"p", "div", "li", "tr", "td"})
SCRIPT_OPENINGS: Final = {"sup": "^(", "sub": "_("}
SCRIPT_CLOSING: Final = ")"
TYPOGRAPHIC: Final = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2026": "...",
    }
)
LITERAL_ESCAPE: Final = re.compile(r"\\u([0-9a-fA-F]{4})")
LIST_MARKER: Final = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s*")
STRAY_BACKSLASH: Final = re.compile(r"\\(?=\S)")
BRACED_SCRIPT: Final = re.compile(r"([\^_])\{([^{}]+)\}")
BARE_SCRIPT: Final = re.compile(r"([\^_])([+-]?\d+)")
LOGGER: Final = logging.getLogger(__name__)

ListedNumber = NewType("ListedNumber", int)


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluabilityPrompts:
    listing: str
    corrective: str


def read_evaluability_prompts() -> EvaluabilityPrompts:
    return EvaluabilityPrompts(
        listing=read_prompt("evaluability.txt"),
        corrective=read_prompt("evaluability-corrective.txt"),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Script:
    digits: re.Pattern[str]
    marker: str
    ascii_digits: Mapping[int, int]


SCRIPTS: Final = tuple(
    Script(
        digits=re.compile(f"[{digits}]+"),
        marker=marker,
        ascii_digits=MappingProxyType(str.maketrans(digits, "0123456789+-")),
    )
    for digits, marker in (
        ("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b", "^"),
        ("\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089\u208a\u208b", "_"),
    )
)


class EvaluabilityVerdict(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    index: JsonValue = None
    statement: ReplyText = ""
    reason: ReplyText = ""
    judgeable: JsonValue = None


VERDICTS: Final = TypeAdapter(list[EvaluabilityVerdict])


@dataclass(frozen=True, slots=True, kw_only=True)
class ListedStatement:
    number: ListedNumber
    statement: str
    position: StatementIndex


type Batch = tuple[ListedStatement, ...]


async def evaluability_verdicts(
    question: str,
    answer: str,
    graded: Sequence[GradedStatement],
    *,
    prompts: EvaluabilityPrompts,
    complete: Complete,
) -> tuple[bool | None, ...]:
    statements = unjudged_statements(graded)
    async with asyncio.TaskGroup() as group:
        judging = [
            (batch, group.create_task(batch_verdicts(batch, question, answer, prompts, complete)))
            for batch in batches(graded)
        ]
    verdicts = {
        listed.position: verdict
        for batch, task in judging
        for listed, verdict in zip(batch, task.result(), strict=True)
    }
    judged = tuple(
        verdicts.get(first_copy(index, statement)) for index, statement in enumerate(statements)
    )
    unjudged = [
        index
        for index, (statement, verdict) in enumerate(zip(statements, judged, strict=True))
        if not statement.empty and verdict is None
    ]
    assert len(unjudged) == 0, f"non-empty statements {unjudged} have no verdict"
    return judged


def unjudged_statements(graded: Sequence[GradedStatement]) -> tuple[Statement, ...]:
    return labelled_statements(graded, (None,) * len(graded))


def first_copy(index: int, statement: Statement) -> StatementIndex:
    return StatementIndex(index) if statement.repeat_of is None else statement.repeat_of


def batches(graded: Sequence[GradedStatement]) -> list[Batch]:
    statements = unjudged_statements(graded)
    flagged = flagged_statements(statements)
    others = sorted(
        {first_copy(index, statement) for index, statement in enumerate(statements)}
        - set(flagged)
        - {StatementIndex(index) for index, statement in enumerate(statements) if statement.empty}
    )
    return [*numbered_batches(graded, flagged), *numbered_batches(graded, others)]


def numbered_batches(
    graded: Sequence[GradedStatement], positions: Sequence[StatementIndex]
) -> list[Batch]:
    listed = [
        ListedStatement(
            number=ListedNumber(number), statement=graded[position].text, position=position
        )
        for number, position in enumerate(positions, start=1)
    ]
    return [
        tuple(listed[start : start + BATCH_STATEMENTS_MAX])
        for start in range(0, len(listed), BATCH_STATEMENTS_MAX)
    ]


async def batch_verdicts(
    batch: Batch, question: str, answer: str, prompts: EvaluabilityPrompts, complete: Complete
) -> tuple[bool, ...]:
    if len(batch) == 1:
        return (await statement_verdict(batch[0], question, answer, prompts, complete),)
    prompt = batch_prompt(batch, question, answer, prompts)
    try:
        return await replied(prompt, lambda reply: aligned_verdicts(batch, reply), complete)
    except MisalignedReplyError as misaligned:
        LOGGER.info(
            "judging %d statements one by one after a misaligned batch reply: %s",
            len(batch),
            misaligned.reason,
        )
        verdicts = [
            await statement_verdict(listed, question, answer, prompts, complete) for listed in batch
        ]
    return tuple(verdicts)


async def statement_verdict(
    listed: ListedStatement,
    question: str,
    answer: str,
    prompts: EvaluabilityPrompts,
    complete: Complete,
) -> bool:
    batch = (listed,)
    prompt = batch_prompt(batch, question, answer, prompts)
    reason = ""
    for attempt in range(CORRECTIVE_ATTEMPTS_MAX + 1):
        request = (
            prompt
            if attempt == 0
            else prompt + corrective_request(prompts.corrective, listed, reason, attempt)
        )
        try:
            (verdict,) = await replied(
                request, lambda reply: aligned_verdicts(batch, reply), complete
            )
        except MisalignedReplyError as misaligned:
            reason = misaligned.reason
        else:
            return verdict
    raise UnalignedStatementError(listed.statement, reason)


def batch_prompt(batch: Batch, question: str, answer: str, prompts: EvaluabilityPrompts) -> str:
    numbered = "\n".join(f"[{listed.number}] {sent_text(listed.statement)}" for listed in batch)
    return filled(prompts.listing, {"query": question, "response": answer, "statements": numbered})


def corrective_request(template: str, listed: ListedStatement, reason: str, attempt: int) -> str:
    return filled(
        template,
        {
            "attempt": str(attempt),
            "reason": reason,
            "index": str(listed.number),
            "statement": json.dumps(sent_text(listed.statement), ensure_ascii=False),
        },
    )


class UnalignedStatementError(Exception):
    def __init__(self, statement: str, reason: str) -> None:
        excerpt = statement[:STATEMENT_EXCERPT_CHARS]
        super().__init__(f"no aligned verdict for {excerpt!r}: {reason}")
        self.statement: str = statement
        self.reason: str = reason


def aligned_verdicts(batch: Batch, reply: str) -> tuple[bool, ...]:
    verdicts = validated(reply, VERDICTS.validate_json, refusal="not a JSON list of verdicts")
    if len(verdicts) != len(batch):
        raise MisalignedReplyError(reply, f"expected {len(batch)} entries, got {len(verdicts)}")
    by_number: dict[int, EvaluabilityVerdict] = {}
    for verdict in verdicts:
        number = verdict.index
        if not isinstance(number, int):
            raise MisalignedReplyError(reply, f"entry has non-integer index: {number!r}")
        if number in by_number:
            raise MisalignedReplyError(reply, f"duplicate index {number}")
        by_number[number] = verdict
    judgeable: list[bool] = []
    for listed in batch:
        verdict = by_number.get(listed.number)
        if verdict is None:
            raise MisalignedReplyError(reply, f"missing index {listed.number}")
        if folded(verdict.statement) != folded(listed.statement):
            mismatch = (
                f"echoed statement at index {listed.number} does not match the input: "
                f"expected {listed.statement!r}, received {verdict.statement!r}"
            )
            raise MisalignedReplyError(reply, mismatch)
        if verdict.judgeable not in JUDGEABLE_FLAGS:
            invalid = f"index {listed.number} has invalid judgeable={verdict.judgeable!r}"
            raise MisalignedReplyError(reply, invalid)
        judgeable.append(verdict.judgeable == 1)
    return tuple(judgeable)


class MisalignedReplyError(Exception):
    def __init__(self, reply: str, reason: str) -> None:
        super().__init__(f"{reason}: {reply[:REPLY_EXCERPT_CHARS]!r}")
        self.reply: str = reply
        self.reason: str = reason


def sent_text(statement: str) -> str:
    return single_spaced(plain_text(unescaped(statement)))


def folded(statement: str) -> str:
    text = unicodedata.normalize("NFKC", sent_text(statement)).translate(TYPOGRAPHIC)
    text = BRACED_SCRIPT.sub(r"\1(\2)", text)
    text = BARE_SCRIPT.sub(r"\1(\2)", text)
    return LIST_MARKER.sub("", single_spaced(text)).casefold()


def unescaped(text: str) -> str:
    decoded = LITERAL_ESCAPE.sub(lambda found: chr(int(found.group(1), 16)), text)
    return STRAY_BACKSLASH.sub("", decoded)


def plain_text(text: str) -> str:
    for _ in range(len(text) + 1):
        decoded = unescape(text)
        if decoded == text:
            break
        text = decoded
    parser = PlainText()
    parser.feed(text)
    parser.close()
    rendered = "".join(parser.parts)
    for script in SCRIPTS:
        rendered = script.digits.sub(script_replacement(script), rendered)
    return rendered


def script_replacement(script: Script) -> Callable[[re.Match[str]], str]:
    return lambda found: f"{script.marker}({found.group().translate(script.ascii_digits)})"


class PlainText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    @override
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SCRIPT_OPENINGS:
            self.parts.append(SCRIPT_OPENINGS[tag])
        elif tag in SPACING_START_TAGS:
            self.parts.append(" ")

    @override
    def handle_endtag(self, tag: str) -> None:
        if tag in SCRIPT_OPENINGS:
            self.parts.append(SCRIPT_CLOSING)
        elif tag in SPACING_END_TAGS:
            self.parts.append(" ")

    @override
    def handle_data(self, data: str) -> None:
        self.parts.append(data)
