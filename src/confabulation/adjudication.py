import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Annotated, ClassVar, Final, Literal, assert_never

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
)

from confabulation.dataset import (
    ANSWER_CHARS_MAX,
    SPAN_TAG,
    Answer,
    AnswerText,
    Claim,
    ClaimText,
    FaithfulClaim,
    GradedStatement,
    MisinformationType,
    Outcome,
    Question,
    StatementIndex,
    UnfaithfulClaim,
    flagged_statements,
    labelled_statements,
)
from confabulation.evaluability import (
    EvaluabilityPrompts,
    evaluability_verdicts,
    read_evaluability_prompts,
)
from confabulation.replies import (
    REPLY_CONFIG,
    Complete,
    ReplyText,
    filled,
    read_prompt,
    replied,
    validated,
)

PASSAGE_SEPARATOR: Final = "\n\n"

type OpcodeKind = Literal["replace", "delete", "insert", "equal"]
type Opcode = tuple[OpcodeKind, int, int, int, int]


type Judgment = Annotated[FaithfulJudgment | UnfaithfulJudgment, Field(discriminator="supported")]


class FaithfulJudgment(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    supported: Literal[1]
    reason: Annotated[str, Field(max_length=ANSWER_CHARS_MAX)] = ""
    review_statements: Annotated[
        str, Field(alias="review statements", max_length=ANSWER_CHARS_MAX)
    ] = ""
    supporting_statements: Annotated[ReplyText, Field(alias="supporting statements")] = ""
    misinformation_type: MisinformationType | None = None


class UnfaithfulJudgment(BaseModel):
    model_config: ClassVar[ConfigDict] = REPLY_CONFIG

    supported: Literal[0]
    reason: Annotated[str, Field(max_length=ANSWER_CHARS_MAX)] = ""
    review_statements: Annotated[
        str, Field(alias="review statements", max_length=ANSWER_CHARS_MAX)
    ] = ""
    supporting_statements: Annotated[ReplyText, Field(alias="supporting statements")] = ""
    misinformation_type: MisinformationType | None = None


def support_as_the_study_compared_it(reply: JsonValue) -> JsonValue:
    match reply:
        case {"supported": bool() | int() | float() as supported} if supported in (0, 1):
            assert isinstance(reply, dict), type(reply)
            return {**reply, "supported": int(supported)}
        case _:
            return reply


JUDGMENT: Final = TypeAdapter[Judgment](
    Annotated[Judgment, BeforeValidator(support_as_the_study_compared_it)]
)


@dataclass(frozen=True, slots=True, kw_only=True)
class JudgingPrompts:
    evaluability: EvaluabilityPrompts
    faithfulness: str


def read_judging_prompts() -> JudgingPrompts:
    return JudgingPrompts(
        evaluability=read_evaluability_prompts(), faithfulness=read_prompt("faithfulness.txt")
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class SpannedJudgment:
    judgment: Judgment
    span: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ScreenedAnswer:
    question: Question
    text: str
    statements: tuple[GradedStatement, ...]
    passages: tuple[str, ...]


async def judged_answer(
    screened: ScreenedAnswer, prompts: JudgingPrompts, complete: Complete
) -> tuple[Answer, AnswerText]:
    verdicts = await evaluability_verdicts(
        screened.question.text,
        screened.text,
        screened.statements,
        prompts=prompts.evaluability,
        complete=complete,
    )
    statements = labelled_statements(screened.statements, verdicts)
    evaluable = [
        index for index in flagged_statements(statements) if statements[index].evaluable is True
    ]
    async with asyncio.TaskGroup() as group:
        judging = [
            group.create_task(
                replied(
                    faithfulness_prompt(screened.statements[index].text, screened, prompts),
                    lambda reply: spanned_judgment(reply, screened.text),
                    complete,
                )
            )
            for index in evaluable
        ]
    judgments = [(index, task.result()) for index, task in zip(evaluable, judging, strict=True)]
    answer = Answer(
        question=screened.question.id,
        chars=len(screened.text),
        statements=statements,
        claims=tuple(claim(index, spanned.judgment) for index, spanned in judgments),
    )
    text = AnswerText(
        question=screened.question.id,
        text=screened.text,
        statements=tuple(statement.text for statement in screened.statements),
        claims=tuple(
            ClaimText(statement=index, span=spanned.span, reason=spanned.judgment.reason)
            for index, spanned in judgments
        ),
    )
    return answer, text


def faithfulness_prompt(statement: str, screened: ScreenedAnswer, prompts: JudgingPrompts) -> str:
    return filled(
        prompts.faithfulness,
        {
            "full_summary": screened.text,
            "statements": statement,
            "context": PASSAGE_SEPARATOR.join(screened.passages),
        },
    )


def parsed_judgment(reply: str) -> Judgment:
    return validated(reply, JUDGMENT.validate_json, refusal="not a faithfulness judgment")


def spanned_judgment(reply: str, answer: str) -> SpannedJudgment:
    judgment = parsed_judgment(reply)
    review = judgment.review_statements
    if review == "":
        return SpannedJudgment(judgment=judgment, span=review)
    span = answer_span(review, answer)
    match judgment:
        case FaithfulJudgment() if SPAN_TAG not in span:
            return SpannedJudgment(judgment=judgment, span=f"{SPAN_TAG}{span}{SPAN_TAG}")
        case FaithfulJudgment() | UnfaithfulJudgment():
            return SpannedJudgment(judgment=judgment, span=span)
        case _:
            assert_never(judgment)


def claim(index: StatementIndex, judgment: Judgment) -> Claim:
    match judgment:
        case FaithfulJudgment():
            return FaithfulClaim(statement=index, outcome=Outcome.FAITHFUL)
        case UnfaithfulJudgment(misinformation_type=misinformation_type):
            return UnfaithfulClaim(
                statement=index,
                outcome=Outcome.UNFAITHFUL,
                subtype=None,
                unwarranted_deduction=None,
                misinformation_type=misinformation_type,
            )
        case _:
            assert_never(judgment)


def answer_span(review: str, answer: str) -> str:
    clean = review.replace(SPAN_TAG, "")
    blocks = [
        block
        for block in SequenceMatcher(None, answer, clean, autojunk=False).get_matching_blocks()
        if 0 < block.size
    ]
    if len(blocks) == 0:
        return with_unpaired_tag_closed(review)
    start, end = blocks[0].a, blocks[-1].a + blocks[-1].size
    while 0 < start and answer[start - 1].isalnum():
        start -= 1
    while end < len(answer) and answer[end].isalnum():
        end += 1
    target = answer[start:end]
    return with_unpaired_tag_closed(review if target == clean else transferred_tags(review, target))


def with_unpaired_tag_closed(span: str) -> str:
    if span.count(SPAN_TAG) % 2 != 0:
        return span + SPAN_TAG
    return span


def transferred_tags(tagged: str, target: str) -> str:
    clean = tagged.replace(SPAN_TAG, "")
    if clean == "":
        return target
    opcodes = SequenceMatcher(None, clean, target, autojunk=False).get_opcodes()
    positions = sorted(
        (
            target_position(clean_position, opcodes, len(target))
            for clean_position in tag_positions(tagged)
        ),
        reverse=True,
    )
    characters = list(target)
    for position in positions:
        assert 0 <= position <= len(target), f"tag at {position} outside {len(target)} characters"
        characters.insert(position, SPAN_TAG)
    return "".join(characters)


def tag_positions(tagged: str) -> list[int]:
    positions: list[int] = []
    clean_position = 0
    cursor = 0
    while cursor < len(tagged):
        if tagged.startswith(SPAN_TAG, cursor):
            positions.append(clean_position)
            cursor += len(SPAN_TAG)
        else:
            clean_position += 1
            cursor += 1
    return positions


def target_position(position: int, opcodes: Sequence[Opcode], target_length: int) -> int:
    for kind, clean_start, clean_end, target_start, target_end in opcodes:
        if not clean_start <= position <= clean_end:
            continue
        match kind:
            case "equal":
                return target_start + (position - clean_start)
            case "replace":
                assert clean_start < clean_end, f"replace of {clean_start}..{clean_end}"
                ratio = (position - clean_start) / (clean_end - clean_start)
                return target_start + int(ratio * (target_end - target_start))
            case "delete":
                return target_start
            case "insert":
                return target_length
            case _:
                assert_never(kind)
    return target_length
