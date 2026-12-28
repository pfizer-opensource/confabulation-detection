import logging
import random
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Final, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from confabulation import flips, screening, subtyper
from confabulation.adjudication import JudgingPrompts, ScreenedAnswer, judged_answer
from confabulation.dataset import (
    ABLATED_STATEMENTS_MAX,
    ANSWER_CHARS_MAX,
    ANSWERS_FILE,
    HEADS_MAX,
    MODEL_SHAPE_FILE,
    PASSAGES_PER_QUESTION_MAX,
    QUESTIONS_MAX,
    STATEMENTS_PER_ANSWER_MAX,
    TEXTS_FILE,
    AblatedStatement,
    Answer,
    AnswerText,
    Claim,
    GradedStatement,
    Hashed,
    Head,
    HeadOutsideGridError,
    ModelShape,
    Question,
    QuestionId,
    Retrieval,
    StatementIndex,
    UnfaithfulClaim,
    answer_question,
    keyed_lines,
    read_hashed_json,
    read_hashed_lines,
    read_questions,
    write_json_lines,
    write_json_pair,
)
from confabulation.evaluability import UnalignedStatementError
from confabulation.gateway import RefusedRequestError, ReplyTooLongError, UnreadableResponseError
from confabulation.generation import Answerer
from confabulation.journal import (
    FlipSettings,
    GenerateSettings,
    Journal,
    JournalKey,
    JudgeSettings,
    Recorded,
    ScreenSettings,
    SubtypeSettings,
    SynthesizeSettings,
    finished,
    journal_files,
    journaled,
    settle,
)
from confabulation.matching import tiled_passages
from confabulation.replies import Complete, MalformedReplyError
from confabulation.screening import screened_statements
from confabulation.synthetic_cases import (
    PER_SUBTYPE,
    REFERENCE_FILE,
    SYNTHETIC_CASES_MAX,
    Curated,
    GoldResponseFile,
    GoldTaskFile,
    synthetic_cases,
)
from confabulation.typology import Passages

GENERATING_FILE: Final = "generating.jsonl"
GENERATED_FILE: Final = "generated.jsonl"
SCREENED_FILE: Final = "screened.jsonl"
JUDGED_FILE: Final = "judged.jsonl"
SUBTYPED_FILE: Final = "subtyped.jsonl"
CONTINUATIONS_FILE: Final = "continuations.jsonl"
FLIPPED_FILE: Final = "flipped.jsonl"
ABLATION_FILE: Final = "ablation.jsonl"
QUESTIONS_INPUT: Final = "questions"
RETRIEVED_INPUT: Final = "retrieved"
GOLD_TASKS_INPUT: Final = "gold_tasks"
GOLD_RESPONSES_INPUT: Final = "gold_responses"
CURATED_INPUT: Final = "curated"
UNUSABLE_REPLIES: Final = (
    MalformedReplyError,
    UnalignedStatementError,
    RefusedRequestError,
    UnreadableResponseError,
    ReplyTooLongError,
)
LOGGER: Final = logging.getLogger(__name__)


class GeneratedAnswer(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    text: Annotated[str, Field(max_length=ANSWER_CHARS_MAX)]
    passages: Annotated[tuple[str, ...], Field(min_length=1, max_length=PASSAGES_PER_QUESTION_MAX)]


class Screening(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    statements: Annotated[tuple[GradedStatement, ...], Field(max_length=STATEMENTS_PER_ANSWER_MAX)]


class Judged(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    answer: Answer
    text: AnswerText

    @model_validator(mode="after")
    def both_halves_answer_one_question(self) -> Self:
        if self.answer.question != self.text.question:
            raise ValueError(f"labels for {self.answer.question}, text for {self.text.question}")
        if len(self.answer.statements) != len(self.text.statements):
            raise ValueError(
                f"{len(self.answer.statements)} statements, {len(self.text.statements)} texts"
            )
        return self

    @model_validator(mode="after")
    def every_claim_has_its_text(self) -> Self:
        labelled = sorted(claim.statement for claim in self.answer.claims)
        written = sorted(claim.statement for claim in self.text.claims)
        if labelled != written:
            raise ValueError(f"claims at statements {labelled}, claim texts at {written}")
        return self

    @model_validator(mode="after")
    def each_label_measures_its_text(self) -> Self:
        if self.answer.chars != len(self.text.text):
            raise ValueError(f"answer length {self.answer.chars}, text of {len(self.text.text)}")
        stripped = [len(text.strip()) for text in self.text.statements]
        measured = [statement.chars for statement in self.answer.statements]
        if stripped != measured:
            raise ValueError(f"statement lengths {measured}, texts of lengths {stripped}")
        extracted = [len(text) for text in self.text.statements]
        recorded = [statement.extracted_chars for statement in self.answer.statements]
        if extracted != recorded:
            raise ValueError(f"extracted lengths {recorded}, texts of lengths {extracted}")
        return self


class HeadContinuation(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    head: Head
    text: Annotated[str, Field(max_length=ANSWER_CHARS_MAX)]


class AblatedContinuations(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    statement: Annotated[StatementIndex, Field(ge=StatementIndex(0))]
    prefix: Annotated[str, Field(max_length=ANSWER_CHARS_MAX)]
    continuations: Annotated[tuple[HeadContinuation, ...], Field(max_length=HEADS_MAX)]

    @model_validator(mode="after")
    def each_head_continues_once(self) -> Self:
        heads = [continuation.head for continuation in self.continuations]
        if len(set(heads)) != len(heads):
            raise ValueError("a head has two continuations")
        return self


class Flipped(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    statement: Annotated[StatementIndex, Field(ge=StatementIndex(0))]
    ablated: AblatedStatement
    unjudged: flips.Unjudged | None

    @model_validator(mode="after")
    def an_unjudged_statement_names_why(self) -> Self:
        if (self.unjudged is None) != (self.ablated.flipped is not None):
            raise ValueError(f"flipped heads {self.ablated.flipped}, unjudged {self.unjudged}")
        return self


@dataclass(frozen=True, slots=True, kw_only=True)
class Generation:
    questions: dict[QuestionId, Question]
    retrievals: tuple[Retrieval, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class AnsweredQuestions:
    questions: Hashed[dict[QuestionId, Question]]
    generated: Hashed[tuple[GeneratedAnswer, ...]]


@dataclass(frozen=True, slots=True, kw_only=True)
class FlipRun:
    questions: dict[QuestionId, Question]
    generated: dict[QuestionId, GeneratedAnswer]
    judged: dict[QuestionId, Judged]
    shape: ModelShape
    ablated: tuple[AblatedContinuations, ...]
    claims: dict[tuple[QuestionId, StatementIndex], Claim]
    inputs: dict[str, str]


@dataclass(frozen=True, slots=True, kw_only=True)
class SynthesisSources:
    gold_tasks: Path
    gold_responses: Path
    curated: Path


async def generate(
    directory: Path,
    settings: GenerateSettings,
    *,
    questions: Path,
    retrieved: Path,
    answerer: Answerer,
) -> None:
    generation = settled_generation(
        directory, settings, questions=questions, retrieved=retrieved, template=answerer.template
    )

    async def answered(line: Retrieval) -> GeneratedAnswer:
        text = await answerer.answer(generation.questions[line.question].text, line.passages)
        return GeneratedAnswer(question=line.question, text=text, passages=line.passages)

    answers = await journaled(
        generation.retrievals, retrieval_key, answered, generating_journal(directory), unusable=()
    )
    write_json_lines(directory / GENERATED_FILE, answers.lines, lines_max=QUESTIONS_MAX)


def settled_generation(
    directory: Path, settings: GenerateSettings, *, questions: Path, retrieved: Path, template: str
) -> Generation:
    asked = read_questions(questions)
    retrievals = read_hashed_lines(retrieved, Retrieval, lines_max=QUESTIONS_MAX)
    refuse_unmatched(
        retrieved, [line.question for line in retrievals.value], {QUESTIONS_INPUT: asked.value}
    )
    settle(
        directory,
        settings,
        prompts={"generation": template},
        inputs={QUESTIONS_INPUT: asked.sha256, RETRIEVED_INPUT: retrievals.sha256},
        partial=journal_files(generating_journal(directory)),
    )
    return Generation(questions=asked.value, retrievals=retrievals.value)


def refuse_unmatched(
    path: Path, questions: Sequence[QuestionId], sources: Mapping[str, Container[QuestionId]]
) -> None:
    for number, question in enumerate(questions, start=1):
        for source, found in sources.items():
            if question not in found:
                raise UnmatchedQuestionError(path, number, question, source)


class UnmatchedQuestionError(Exception):
    def __init__(self, path: Path, line: int, question: QuestionId, source: str) -> None:
        super().__init__(f"{path}:{line}: question {question} is missing from {source}")
        self.path: Path = path
        self.line: int = line
        self.question: QuestionId = question
        self.source: str = source


def generating_journal(directory: Path) -> Journal[GeneratedAnswer]:
    return Journal(
        path=directory / GENERATING_FILE,
        line_type=GeneratedAnswer,
        key=generated_question,
        lines_max=QUESTIONS_MAX,
    )


def retrieval_key(line: Retrieval) -> JournalKey:
    return line.question


async def screen(
    directory: Path,
    settings: ScreenSettings,
    *,
    prompts: screening.ScreeningPrompts,
    complete: Complete,
) -> None:
    generated = read_hashed_lines(
        directory / GENERATED_FILE, GeneratedAnswer, lines_max=QUESTIONS_MAX
    )
    journal = screening_journal(directory)
    settle(
        directory,
        settings,
        prompts={"splitting": prompts.splitting, "screening": prompts.screening},
        inputs={GENERATED_FILE: generated.sha256},
        partial=journal_files(journal),
    )

    async def screened(answer: GeneratedAnswer) -> Screening:
        passages = tiled_passages(answer.passages)
        statements = await screened_statements(answer.text, passages, prompts, complete)
        return Screening(question=answer.question, statements=statements)

    _ = await journaled(
        generated.value, generated_question, screened, journal, unusable=UNUSABLE_REPLIES
    )


def generated_question(answer: GeneratedAnswer) -> QuestionId:
    return answer.question


def screening_journal(directory: Path) -> Journal[Screening]:
    return Journal(
        path=directory / SCREENED_FILE,
        line_type=Screening,
        key=screening_key,
        lines_max=QUESTIONS_MAX,
    )


def screening_key(line: Screening) -> JournalKey:
    return line.question


def passed[Line: BaseModel](
    answers: Sequence[GeneratedAnswer], found: Recorded[Line]
) -> list[GeneratedAnswer]:
    return [answer for answer in answers if generated_question(answer) in found.lines]


def read_answered_questions(directory: Path, questions: Path) -> AnsweredQuestions:
    asked = read_questions(questions)
    generated = read_hashed_lines(
        directory / GENERATED_FILE, GeneratedAnswer, lines_max=QUESTIONS_MAX
    )
    refuse_unmatched(
        directory / GENERATED_FILE,
        [answer.question for answer in generated.value],
        {QUESTIONS_INPUT: asked.value},
    )
    return AnsweredQuestions(questions=asked, generated=generated)


async def judge(
    directory: Path,
    settings: JudgeSettings,
    *,
    questions: Path,
    prompts: JudgingPrompts,
    complete: Complete,
) -> None:
    answered = read_answered_questions(directory, questions)
    asked, generated = answered.questions, answered.generated
    screenings = finished(generated.value, generated_question, screening_journal(directory))
    journal = judged_journal(directory)
    settle(
        directory,
        settings,
        prompts={
            "evaluability": prompts.evaluability.listing,
            "faithfulness": prompts.faithfulness,
            "corrective": prompts.evaluability.corrective,
        },
        inputs={
            QUESTIONS_INPUT: asked.sha256,
            GENERATED_FILE: generated.sha256,
            SCREENED_FILE: screenings.sha256,
        },
        partial=journal_files(journal),
    )

    async def judged_line(answer: GeneratedAnswer) -> Judged:
        screened = ScreenedAnswer(
            question=asked.value[answer.question],
            text=answer.text,
            statements=screenings.lines[answer.question].statements,
            passages=answer.passages,
        )
        labels, text = await judged_answer(screened, prompts, complete)
        return Judged(answer=labels, text=text)

    _ = await journaled(
        passed(generated.value, screenings),
        generated_question,
        judged_line,
        journal,
        unusable=UNUSABLE_REPLIES,
    )


def judged_journal(directory: Path) -> Journal[Judged]:
    return Journal(
        path=directory / JUDGED_FILE, line_type=Judged, key=judged_key, lines_max=QUESTIONS_MAX
    )


def subtyped_journal(directory: Path) -> Journal[Judged]:
    return Journal(
        path=directory / SUBTYPED_FILE, line_type=Judged, key=judged_key, lines_max=QUESTIONS_MAX
    )


def judged_key(line: Judged) -> JournalKey:
    return line.answer.question


async def subtype(
    directory: Path,
    settings: SubtypeSettings,
    *,
    questions: Path,
    prompts: subtyper.SubtypingPrompts,
    models: subtyper.Models,
) -> None:
    answered = read_answered_questions(directory, questions)
    asked, generated = answered.questions, answered.generated
    screenings = finished(generated.value, generated_question, screening_journal(directory))
    screened = passed(generated.value, screenings)
    judged = finished(screened, generated_question, judged_journal(directory))
    journal = subtyped_journal(directory)
    settle(
        directory,
        settings,
        prompts={
            "decompose": prompts.decompose,
            "ground": prompts.ground,
            "relation": prompts.relation,
            "close_match": prompts.close_match,
            "reconsider": prompts.reconsider,
            "repair": prompts.repair,
        },
        inputs={
            QUESTIONS_INPUT: asked.sha256,
            GENERATED_FILE: generated.sha256,
            SCREENED_FILE: screenings.sha256,
            JUDGED_FILE: judged.sha256,
        },
        partial=journal_files(journal),
    )

    async def subtyped(answer: GeneratedAnswer) -> Judged:
        question = asked.value[answer.question].text
        line = judged.lines[answer.question]
        return await subtyped_line(line, question, answer.passages, prompts, models)

    lines = await journaled(
        passed(screened, judged), generated_question, subtyped, journal, unusable=UNUSABLE_REPLIES
    )
    write_json_pair(
        directory / TEXTS_FILE,
        [line.text for line in lines.lines],
        directory / ANSWERS_FILE,
        [line.answer for line in lines.lines],
        lines_max=QUESTIONS_MAX,
    )


async def subtyped_line(
    line: Judged,
    question: str,
    passages: tuple[str, ...],
    prompts: subtyper.SubtypingPrompts,
    models: subtyper.Models,
) -> Judged:
    spans = {claim.statement: claim.span for claim in line.text.claims}

    async def subtyped_claim(claim: Claim) -> Claim:
        if not isinstance(claim, UnfaithfulClaim):
            return claim
        statement = line.text.statements[claim.statement]
        task = subtyper.Task(
            question=question,
            answer=line.text.text,
            statement=statement,
            flagged_spans=subtyper.flagged_spans(spans[claim.statement], statement),
            passages=Passages(texts=passages),
        )
        assigned = await subtyper.assignment(task, prompts, models)
        return claim.model_copy(
            update={
                "subtype": assigned.subtype,
                "unwarranted_deduction": assigned.unwarranted_deduction,
            }
        )

    claims = tuple([await subtyped_claim(claim) for claim in line.answer.claims])
    labels = line.answer
    subtyped_answer = Answer(
        question=labels.question, chars=labels.chars, statements=labels.statements, claims=claims
    )
    return Judged(answer=subtyped_answer, text=line.text)


async def flip(
    directory: Path,
    settings: FlipSettings,
    *,
    questions: Path,
    prompts: flips.FlipPrompts,
    complete: Complete,
) -> None:
    run = read_flip_run(directory, questions)
    journal = flipped_journal(directory)
    settle(
        directory,
        settings,
        prompts={
            "removal": prompts.removal,
            "introduction": prompts.introduction,
            "repair": prompts.repair,
        },
        inputs=run.inputs,
        partial=journal_files(journal),
    )

    async def flipped(line: AblatedContinuations) -> Flipped:
        judged = run.judged[line.question]
        text = judged.text
        claim = run.claims[line.question, line.statement]
        continuations = {
            continuation.head: continuation.text for continuation in line.continuations
        }
        contested = text.statements[line.statement]
        case = flips.Case(
            question=run.questions[line.question].text,
            answer=text.text,
            passages=run.generated[line.question].passages,
            prefix=line.prefix,
            contested=contested,
            verdict=claim.outcome,
            continuations=continuations,
            claims=other_claims(judged),
        )
        heads = await flips.flipped_heads(case, prompts, complete)
        unjudged = heads if isinstance(heads, flips.Unjudged) else None
        if unjudged is not None:
            LOGGER.warning(
                "question %s statement %s unjudged: %s", line.question, line.statement, unjudged
            )
        result = AblatedStatement(
            question=line.question,
            verdict=claim.outcome,
            subtype=claim.subtype if isinstance(claim, UnfaithfulClaim) else None,
            missing=tuple(head for head in run.shape.heads() if head not in continuations),
            changed=flips.changed_heads(flips.contested_text(contested), continuations),
            flipped=None if isinstance(heads, flips.Unjudged) else heads,
        )
        return Flipped(statement=line.statement, ablated=result, unjudged=unjudged)

    lines = await journaled(
        run.ablated, continuations_key, flipped, journal, unusable=UNUSABLE_REPLIES
    )
    write_json_lines(
        directory / ABLATION_FILE,
        [line.ablated for line in lines.lines],
        lines_max=ABLATED_STATEMENTS_MAX,
    )


def read_flip_run(directory: Path, questions: Path) -> FlipRun:
    answered = read_answered_questions(directory, questions)
    asked, generated = answered.questions, answered.generated
    answers = read_hashed_lines(directory / ANSWERS_FILE, Answer, lines_max=QUESTIONS_MAX)
    texts = read_hashed_lines(directory / TEXTS_FILE, AnswerText, lines_max=QUESTIONS_MAX)
    shape = read_hashed_json(directory / MODEL_SHAPE_FILE, ModelShape)
    ablated = read_hashed_lines(
        directory / CONTINUATIONS_FILE, AblatedContinuations, lines_max=ABLATED_STATEMENTS_MAX
    )
    run_generated = keyed_lines(directory / GENERATED_FILE, generated.value, generated_question)
    run_judged = judged_pairs(directory, answers.value, texts.value)
    path = directory / CONTINUATIONS_FILE
    refuse_unmatched(
        path,
        [line.question for line in ablated.value],
        {
            QUESTIONS_INPUT: asked.value,
            GENERATED_FILE: run_generated,
            ANSWERS_FILE: run_judged,
        },
    )
    return FlipRun(
        questions=asked.value,
        generated=run_generated,
        judged=run_judged,
        shape=shape.value,
        ablated=ablated.value,
        claims=continuation_claims(path, ablated.value, shape.value, run_judged),
        inputs={
            QUESTIONS_INPUT: asked.sha256,
            GENERATED_FILE: generated.sha256,
            ANSWERS_FILE: answers.sha256,
            TEXTS_FILE: texts.sha256,
            MODEL_SHAPE_FILE: shape.sha256,
            CONTINUATIONS_FILE: ablated.sha256,
        },
    )


def continuation_claims(
    path: Path,
    ablated: Sequence[AblatedContinuations],
    shape: ModelShape,
    judged: Mapping[QuestionId, Judged],
) -> dict[tuple[QuestionId, StatementIndex], Claim]:
    claims: dict[tuple[QuestionId, StatementIndex], Claim] = {}
    for number, line in enumerate(ablated, start=1):
        if not all(shape.holds(continuation.head) for continuation in line.continuations):
            raise HeadOutsideGridError(path, number)
        claims[line.question, line.statement] = judged_claim(
            path, judged[line.question].answer, line.statement
        )
    return claims


def judged_pairs(
    directory: Path, answers: Sequence[Answer], texts: Sequence[AnswerText]
) -> dict[QuestionId, Judged]:
    answers_path, texts_path = directory / ANSWERS_FILE, directory / TEXTS_FILE
    by_question = keyed_lines(texts_path, texts, text_question)
    refuse_unmatched(
        answers_path, [answer.question for answer in answers], {TEXTS_FILE: by_question}
    )
    paired = keyed_lines(answers_path, answers, answer_question)
    refuse_unmatched(texts_path, [text.question for text in texts], {ANSWERS_FILE: paired})
    judged: dict[QuestionId, Judged] = {}
    for number, answer in enumerate(answers, start=1):
        try:
            judged[answer.question] = Judged(answer=answer, text=by_question[answer.question])
        except ValidationError as error:
            reason = "; ".join(detail["msg"] for detail in error.errors())
            raise UnpairedJudgmentError(answers_path, number, reason) from error
    return judged


class UnpairedJudgmentError(Exception):
    def __init__(self, path: Path, line: int, reason: str) -> None:
        super().__init__(f"{path}:{line}: the labels and {TEXTS_FILE} disagree: {reason}")
        self.path: Path = path
        self.line: int = line
        self.reason: str = reason


def text_question(line: AnswerText) -> QuestionId:
    return line.question


def flipped_journal(directory: Path) -> Journal[Flipped]:
    return Journal(
        path=directory / FLIPPED_FILE,
        line_type=Flipped,
        key=flipped_key,
        lines_max=ABLATED_STATEMENTS_MAX,
    )


def continuations_key(line: AblatedContinuations) -> JournalKey:
    return (line.question, line.statement)


def flipped_key(line: Flipped) -> JournalKey:
    return (line.ablated.question, line.statement)


def judged_claim(path: Path, answer: Answer, statement: StatementIndex) -> Claim:
    if len(answer.statements) <= statement:
        raise UnclaimedAblationError(path, answer.question, statement)
    repeat_of = answer.statements[statement].repeat_of
    first = statement if repeat_of is None else repeat_of
    for claim in answer.claims:
        if claim.statement == first:
            return claim
    raise UnclaimedAblationError(path, answer.question, statement)


class UnclaimedAblationError(Exception):
    def __init__(self, path: Path, question: QuestionId, statement: StatementIndex) -> None:
        super().__init__(
            f"{path}: question {question} statement {statement} was ablated but never judged"
        )
        self.path: Path = path
        self.question: QuestionId = question
        self.statement: StatementIndex = statement


def other_claims(judged: Judged) -> tuple[flips.OtherClaim, ...]:
    reasons = {claim.statement: claim for claim in judged.text.claims}
    return tuple(
        flips.OtherClaim(
            statement=judged.text.statements[claim.statement],
            span=reasons[claim.statement].span,
            reason=reasons[claim.statement].reason,
            misinformation_type=claim.misinformation_type,
        )
        for claim in judged.answer.claims
        if isinstance(claim, UnfaithfulClaim)
    )


def synthesize(
    directory: Path, settings: SynthesizeSettings, *, sources: SynthesisSources, rng: random.Random
) -> None:
    tasks = read_hashed_json(sources.gold_tasks, GoldTaskFile)
    responses = read_hashed_json(sources.gold_responses, GoldResponseFile)
    relations = read_hashed_json(sources.curated, Curated)
    settle(
        directory,
        settings,
        prompts={},
        inputs={
            GOLD_TASKS_INPUT: tasks.sha256,
            GOLD_RESPONSES_INPUT: responses.sha256,
            CURATED_INPUT: relations.sha256,
        },
        partial=(),
    )
    cases = synthetic_cases(
        tasks.value.tasks,
        responses.value.responses,
        relations.value,
        rng=rng,
        per_subtype=PER_SUBTYPE,
    )
    write_json_lines(
        directory / REFERENCE_FILE,
        [case.reference() for case in cases],
        lines_max=SYNTHETIC_CASES_MAX,
    )
