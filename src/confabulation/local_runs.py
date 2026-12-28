from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Final

import torch
from pydantic import BaseModel, ConfigDict, Field

from confabulation.dataset import (
    ABLATED_STATEMENTS_MAX,
    ANSWER_CHARS_MAX,
    ANSWERS_FILE,
    HEADS_MAX,
    MODEL_SHAPE_FILE,
    QUESTIONS_MAX,
    TEXTS_FILE,
    Answer,
    AnswerText,
    Head,
    ModelShape,
    QuestionId,
    Retrieval,
    StatementIndex,
    keyed_lines,
    read_hashed_lines,
    write_json,
    write_json_lines,
)
from confabulation.generation import generation_prompt, read_generation_prompt
from confabulation.head_ablation import (
    Unprefixed,
    ablated_continuation,
    ablation_prefix,
    attention_outputs,
    head_means,
    head_width,
    heads_per_layer,
    mean_ablation,
    means_as_rows,
    means_from_rows,
)
from confabulation.journal import (
    AblateSettings,
    GenerateSettings,
    Journal,
    JournalKey,
    journal_files,
    journaled_serially,
    refuse_oversized,
    settle,
)
from confabulation.local_model import LocalModel, prefilled_answer
from confabulation.retrieval import read_vectors, write_vectors
from confabulation.runs import (
    CONTINUATIONS_FILE,
    GENERATED_FILE,
    QUESTIONS_INPUT,
    AblatedContinuations,
    GeneratedAnswer,
    HeadContinuation,
    generated_question,
    generating_journal,
    judged_pairs,
    read_answered_questions,
    refuse_unmatched,
    retrieval_key,
    settled_generation,
)

ABLATING_FILE: Final = "ablating.jsonl"
UNABLATED_FILE: Final = "unablated.jsonl"
HEAD_MEANS_FILE: Final = "head-means.f32"
ABLATING_LINES_MAX: Final = ABLATED_STATEMENTS_MAX * HEADS_MAX
MEANS_WIDTH_AXIS: Final = 2


class Unablated(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    statement: Annotated[StatementIndex, Field(ge=StatementIndex(0))]
    reason: Unprefixed


class HeadText(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    statement: Annotated[StatementIndex, Field(ge=StatementIndex(0))]
    head: Head
    text: Annotated[str, Field(max_length=ANSWER_CHARS_MAX)]


@dataclass(frozen=True, slots=True, kw_only=True)
class LocalAnswerer:
    template: str
    local: LocalModel
    new_tokens_max: int

    def answer(self, question: str, passages: Sequence[str]) -> str:
        prompt = generation_prompt(self.template, question, passages)
        return prefilled_answer(self.local, prompt, self.new_tokens_max)


@dataclass(frozen=True, slots=True, kw_only=True)
class AblationTarget:
    question: QuestionId
    statement: StatementIndex
    prompt: str
    prefix: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Ablator:
    local: LocalModel
    reference: Callable[[], Sequence[str]]


@dataclass(frozen=True, slots=True, kw_only=True)
class AblationTargets:
    targets: tuple[AblationTarget, ...]
    unablated: tuple[Unablated, ...]
    inputs: dict[str, str]


def generate_locally(
    directory: Path,
    settings: GenerateSettings,
    *,
    questions: Path,
    retrieved: Path,
    answerer: LocalAnswerer,
) -> None:
    generation = settled_generation(
        directory, settings, questions=questions, retrieved=retrieved, template=answerer.template
    )

    def answered(line: Retrieval) -> GeneratedAnswer:
        text = answerer.answer(generation.questions[line.question].text, line.passages)
        return GeneratedAnswer(question=line.question, text=text, passages=line.passages)

    answers = journaled_serially(
        generation.retrievals, retrieval_key, answered, generating_journal(directory)
    )
    write_json_lines(directory / GENERATED_FILE, answers.lines, lines_max=QUESTIONS_MAX)


def ablate(directory: Path, settings: AblateSettings, *, questions: Path, ablator: Ablator) -> None:
    template = read_generation_prompt(settings.condition)
    found = ablation_targets(directory, questions, template)
    local = ablator.local
    shape = ModelShape(
        version=1,
        model=settings.model_id,
        layers=len(attention_outputs(local)),
        heads_per_layer=heads_per_layer(local),
    )
    refuse_oversized(directory / CONTINUATIONS_FILE, found.targets, ABLATED_STATEMENTS_MAX)
    journal = Journal(
        path=directory / ABLATING_FILE,
        line_type=HeadText,
        key=head_text_key,
        lines_max=ABLATING_LINES_MAX,
    )
    pairs = [(target, head) for target in found.targets for head in shape.heads()]
    refuse_oversized(journal.path, pairs, journal.lines_max)
    means_path = directory / HEAD_MEANS_FILE
    settle(
        directory,
        settings,
        prompts={"generation": template},
        inputs=found.inputs,
        partial=(*journal_files(journal), means_path),
    )
    write_json(directory / MODEL_SHAPE_FILE, shape)
    write_json_lines(directory / UNABLATED_FILE, found.unablated, lines_max=ABLATED_STATEMENTS_MAX)
    means = stored_head_means(means_path, shape, ablator)
    ablation = mean_ablation(local, means)

    def ablated(pair: tuple[AblationTarget, Head]) -> HeadText:
        target, head = pair
        text = ablated_continuation(local, ablation, head, target.prompt, target.prefix)
        return HeadText(question=target.question, statement=target.statement, head=head, text=text)

    texts = journaled_serially(pairs, pair_key, ablated, journal)
    write_json_lines(
        directory / CONTINUATIONS_FILE,
        assembled(found.targets, texts.lines),
        lines_max=ABLATED_STATEMENTS_MAX,
    )


def ablation_targets(directory: Path, questions: Path, template: str) -> AblationTargets:
    answered = read_answered_questions(directory, questions)
    asked, generated = answered.questions, answered.generated
    answers = read_hashed_lines(directory / ANSWERS_FILE, Answer, lines_max=QUESTIONS_MAX)
    texts = read_hashed_lines(directory / TEXTS_FILE, AnswerText, lines_max=QUESTIONS_MAX)
    passages = keyed_lines(directory / GENERATED_FILE, generated.value, generated_question)
    judged = judged_pairs(directory, answers.value, texts.value)
    refuse_unmatched(
        directory / ANSWERS_FILE,
        list(judged),
        {QUESTIONS_INPUT: asked.value, GENERATED_FILE: passages},
    )
    targets: list[AblationTarget] = []
    unablated: list[Unablated] = []
    for question, line in judged.items():
        prompt = generation_prompt(
            template, asked.value[question].text, passages[question].passages
        )
        spans = {claim.statement: claim.span for claim in line.text.claims}
        for claim in line.answer.claims:
            found = ablation_prefix(line.text.text, spans[claim.statement])
            if isinstance(found, Unprefixed):
                unablated.append(
                    Unablated(question=question, statement=claim.statement, reason=found)
                )
                continue
            targets.append(
                AblationTarget(
                    question=question, statement=claim.statement, prompt=prompt, prefix=found.text
                )
            )
    inputs = {
        QUESTIONS_INPUT: asked.sha256,
        GENERATED_FILE: generated.sha256,
        ANSWERS_FILE: answers.sha256,
        TEXTS_FILE: texts.sha256,
    }
    return AblationTargets(targets=tuple(targets), unablated=tuple(unablated), inputs=inputs)


def stored_head_means(path: Path, shape: ModelShape, ablator: Ablator) -> torch.Tensor:
    local = ablator.local
    if not path.exists():
        means = head_means(local, ablator.reference())
        write_vectors(path, means_as_rows(means))
        return means
    rows = read_vectors(path, shape.layers * shape.heads_per_layer)
    means = means_from_rows(rows, shape.layers, shape.heads_per_layer, local.device)
    width = head_width(local)
    if means.shape[MEANS_WIDTH_AXIS] != width:
        raise StaleHeadMeansError(path, means.shape[MEANS_WIDTH_AXIS], width)
    return means


class StaleHeadMeansError(Exception):
    def __init__(self, path: Path, stored: int, width: int) -> None:
        super().__init__(f"{path}: stored means are {stored} wide, the model's heads {width}")
        self.path: Path = path
        self.stored: int = stored
        self.width: int = width


def assembled(
    targets: Sequence[AblationTarget], texts: Sequence[HeadText]
) -> list[AblatedContinuations]:
    by_target: dict[tuple[QuestionId, StatementIndex], list[HeadContinuation]] = {}
    for line in texts:
        continuation = HeadContinuation(head=line.head, text=line.text)
        by_target.setdefault((line.question, line.statement), []).append(continuation)
    return [
        AblatedContinuations(
            question=target.question,
            statement=target.statement,
            prefix=target.prefix,
            continuations=tuple(by_target[target.question, target.statement]),
        )
        for target in targets
    ]


def pair_key(pair: tuple[AblationTarget, Head]) -> JournalKey:
    target, head = pair
    return (target.question, target.statement, head)


def head_text_key(line: HeadText) -> JournalKey:
    return (line.question, line.statement, line.head)
