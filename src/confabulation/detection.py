from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from pydantic import computed_field

from confabulation.dataset import (
    Answer,
    Outcome,
    QuestionId,
    StatementIndex,
    UnfaithfulClaim,
    flagged_statements,
)
from confabulation.statistics import Counts, QuestionRate


@dataclass(frozen=True, slots=True, kw_only=True)
class PipelineCounts:
    responses: int
    statements: int
    flagged: int
    faithful: int
    unfaithful: int

    @computed_field
    @property
    def evaluable(self) -> int:
        return self.faithful + self.unfaithful

    @computed_field
    @property
    def rejected(self) -> int:
        return self.flagged - self.evaluable


def pipeline_counts(answers: Sequence[Answer]) -> PipelineCounts:
    outcomes = Counter(claim.outcome for answer in answers for claim in answer.claims)
    return PipelineCounts(
        responses=len(answers),
        statements=sum(len(answer.statements) for answer in answers),
        flagged=sum(len(flagged_statements(answer.statements)) for answer in answers),
        faithful=outcomes[Outcome.FAITHFUL],
        unfaithful=outcomes[Outcome.UNFAITHFUL],
    )


def statement_counts(answers: Sequence[Answer], order: Sequence[QuestionId]) -> Counts:
    return np.array(
        [len(answer.statements) for answer in ordered_answers(answers, order)], dtype=np.int64
    )


def nonempty_statement_counts(answers: Sequence[Answer], order: Sequence[QuestionId]) -> Counts:
    return np.array(
        [
            sum(1 for statement in answer.statements if not statement.empty)
            for answer in ordered_answers(answers, order)
        ],
        dtype=np.int64,
    )


def answer_lengths(answers: Sequence[Answer], order: Sequence[QuestionId]) -> Counts:
    return np.array([answer.chars for answer in ordered_answers(answers, order)], dtype=np.int64)


def extracted_statement_lengths(answers: Sequence[Answer]) -> Counts:
    return np.array(
        [
            statement.extracted_chars
            for answer in answers
            for statement in answer.statements
            if not statement.empty
        ],
        dtype=np.int64,
    )


def unfaithful_counts(
    answers: Sequence[Answer], order: Sequence[QuestionId], *, limits: Counts
) -> Counts:
    ordered = ordered_answers(answers, order)
    assert len(limits) == len(ordered), f"{len(limits)} limits for {len(ordered)} answers"
    return np.array(
        [
            sum(
                claim.statement < limits.item(index)
                for claim in answer.claims
                if isinstance(claim, UnfaithfulClaim)
            )
            for index, answer in enumerate(ordered)
        ],
        dtype=np.int64,
    )


def ordered_answers(answers: Sequence[Answer], order: Sequence[QuestionId]) -> list[Answer]:
    unpaired = Counter(order)
    unpaired.subtract(answer.question for answer in answers)
    mismatched = sorted(question for question, count in unpaired.items() if count != 0)
    if 0 < len(mismatched):
        raise UnpairedQuestionsError(mismatched)
    by_question = {answer.question: answer for answer in answers}
    return [by_question[question] for question in order]


class UnpairedQuestionsError(Exception):
    def __init__(self, questions: list[QuestionId]) -> None:
        super().__init__(f"questions not answered exactly once in the given order: {questions}")
        self.questions: list[QuestionId] = questions


def not_evaluable_rate(answers: Sequence[Answer], order: Sequence[QuestionId]) -> QuestionRate:
    verdicts = [nonempty_verdicts(answer) for answer in ordered_answers(answers, order)]
    return QuestionRate(
        numerator=np.array([judged.count(False) for judged in verdicts], dtype=np.int64),
        denominator=np.array([len(judged) for judged in verdicts], dtype=np.int64),
    )


def nonempty_verdicts(answer: Answer) -> list[bool]:
    verdicts: list[bool] = []
    for index, statement in enumerate(answer.statements):
        if statement.empty:
            continue
        if statement.evaluable is None:
            raise UnjudgedStatementError(answer.question, StatementIndex(index))
        verdicts.append(statement.evaluable)
    return verdicts


class UnjudgedStatementError(Exception):
    def __init__(self, question: QuestionId, statement: StatementIndex) -> None:
        super().__init__(f"question {question}, statement {statement}: nonempty and unjudged")
        self.question: QuestionId = question
        self.statement: StatementIndex = statement
