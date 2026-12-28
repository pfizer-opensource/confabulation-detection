from collections.abc import Sequence
from pathlib import Path
from statistics import fmean
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict

from confabulation.dataset import Answer, Grade, QuestionId, answer_question, keyed_lines
from confabulation.detection import PipelineCounts, pipeline_counts
from confabulation.statistics import Proportion, cohen_kappa, proportion

AGREEMENT_FILE: Final = "agreement.json"


class Agreement(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    answers: int
    same_statement_count: Proportion
    statements_per_answer: float
    reference_statements_per_answer: float
    grades_compared: int
    grade_kappa: float
    flags_compared: int
    flag_agreement: Proportion
    flag_kappa: float
    counts: PipelineCounts
    reference_counts: PipelineCounts


def agreement(
    *,
    answers: Sequence[Answer],
    answers_path: Path,
    reference: Sequence[Answer],
    reference_path: Path,
) -> Agreement:
    if len(answers) == 0:
        raise NoAnswersError(answers_path)
    ours = keyed_lines(answers_path, answers, answer_question)
    theirs = keyed_lines(reference_path, reference, answer_question)
    missing = [question for question in ours if question not in theirs]
    if 0 < len(missing):
        raise UnreferencedAnswerError(reference_path, missing)
    paired = [(answer, theirs[question]) for question, answer in ours.items()]
    split_alike = [
        (answer, matched)
        for answer, matched in paired
        if len(answer.statements) == len(matched.statements)
    ]
    aligned = [
        pair
        for answer, matched in split_alike
        for pair in zip(answer.statements, matched.statements, strict=True)
    ]
    grades: list[tuple[Grade, Grade]] = [
        pair for ours, theirs in aligned for pair in zip(ours.grades, theirs.grades, strict=True)
    ]
    flags = [(ours.flagged, theirs.flagged) for ours, theirs in aligned]
    return Agreement(
        answers=len(paired),
        same_statement_count=proportion(len(split_alike), len(paired)),
        statements_per_answer=fmean(len(answer.statements) for answer, _ in paired),
        reference_statements_per_answer=fmean(len(matched.statements) for _, matched in paired),
        grades_compared=len(grades),
        grade_kappa=cohen_kappa(grades),
        flags_compared=len(flags),
        flag_agreement=proportion(sum(ours == theirs for ours, theirs in flags), len(flags)),
        flag_kappa=cohen_kappa(flags),
        counts=pipeline_counts([answer for answer, _ in paired]),
        reference_counts=pipeline_counts([matched for _, matched in paired]),
    )


class UnreferencedAnswerError(Exception):
    def __init__(self, reference_path: Path, questions: list[QuestionId]) -> None:
        super().__init__(f"{reference_path}: questions {questions} have no reference answer")
        self.reference_path: Path = reference_path
        self.questions: list[QuestionId] = questions


class NoAnswersError(Exception):
    def __init__(self, answers_path: Path) -> None:
        super().__init__(f"{answers_path} holds no answers to compare")
        self.answers_path: Path = answers_path
