from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import BaseModel, ConfigDict

from confabulation.agreement import (
    NoAnswersError,
    UnreferencedAnswerError,
    agreement,
)
from confabulation.dataset import (
    Answer,
    FaithfulClaim,
    Grade,
    GradedStatement,
    Outcome,
    QuestionId,
    RepeatedKeyError,
    StatementIndex,
    labelled_statements,
)

STRONG = (Grade.STRONG,) * 5
WEAK = (Grade.WEAK,) * 5
REFERENCE = Path("data/answers/m/baseline.jsonl")
ANSWERS = Path("runs/a/answers.jsonl")


class WrittenShare(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    estimate: float


class WrittenCounts(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    rejected: int
    evaluable: int


class WrittenAgreement(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    flag_agreement: WrittenShare
    counts: WrittenCounts


def answer(question: int, grades: list[tuple[Grade, ...]]) -> Answer:
    graded = [
        GradedStatement(text=f"Gene {question} statement {index}.", grades=statement)
        for index, statement in enumerate(grades)
    ]
    statements = labelled_statements(graded, [True] * len(graded))
    claims = tuple(
        FaithfulClaim(statement=StatementIndex(index), outcome=Outcome.FAITHFUL)
        for index, statement in enumerate(statements)
        if statement.flagged
    )
    return Answer(
        question=QuestionId(question),
        chars=sum(len(statement.text) for statement in graded),
        statements=statements,
        claims=claims,
    )


def test_a_run_agrees_fully_with_itself() -> None:
    answers = [answer(0, [STRONG, WEAK]), answer(1, [WEAK, STRONG, STRONG])]

    result = agreement(
        answers=answers, answers_path=ANSWERS, reference=answers, reference_path=REFERENCE
    )

    assert (result.grade_kappa, result.flag_kappa, result.flag_agreement.estimate) == (1, 1, 1)
    assert (result.grades_compared, result.flags_compared) == (25, 5)
    assert result.counts == result.reference_counts


def test_the_agreement_file_keeps_the_derived_counts_and_shares() -> None:
    answers = [answer(0, [STRONG, WEAK]), answer(1, [WEAK, STRONG, STRONG])]
    result = agreement(
        answers=answers, answers_path=ANSWERS, reference=answers, reference_path=REFERENCE
    )

    written = WrittenAgreement.model_validate_json(result.model_dump_json())

    assert (written.flag_agreement.estimate, written.counts.rejected, written.counts.evaluable) == (
        result.flag_agreement.estimate,
        result.counts.rejected,
        result.counts.evaluable,
    )


def test_only_answers_split_alike_are_compared_statement_by_statement() -> None:
    ours = [answer(0, [STRONG, WEAK]), answer(1, [WEAK, STRONG])]
    theirs = [
        answer(0, [STRONG, STRONG]),
        answer(1, [WEAK, STRONG, STRONG]),
        answer(2, [WEAK]),
    ]

    result = agreement(
        answers=ours, answers_path=ANSWERS, reference=theirs, reference_path=REFERENCE
    )

    assert result.same_statement_count.successes == 1
    assert (result.flags_compared, result.flag_agreement.successes) == (2, 1)
    assert (result.statements_per_answer, result.reference_statements_per_answer) == (2, 2.5)
    assert (result.counts.responses, result.reference_counts.responses) == (2, 2)


def test_every_answer_the_reference_lacks_is_named() -> None:
    ours = [answer(4, [STRONG]), answer(0, [STRONG]), answer(7, [WEAK])]

    with pytest.raises(UnreferencedAnswerError) as refused:
        _ = agreement(
            answers=ours,
            answers_path=ANSWERS,
            reference=[answer(0, [STRONG])],
            reference_path=REFERENCE,
        )

    assert (refused.value.reference_path, refused.value.questions) == (REFERENCE, [4, 7])


def test_no_answers_are_refused() -> None:
    with pytest.raises(NoAnswersError) as refused:
        _ = agreement(
            answers=[],
            answers_path=ANSWERS,
            reference=[answer(0, [STRONG])],
            reference_path=REFERENCE,
        )

    assert refused.value.answers_path == ANSWERS


def test_a_reference_that_answers_a_question_twice_is_refused() -> None:
    reference = [answer(0, [STRONG]), answer(0, [WEAK]), answer(1, [STRONG])]

    with pytest.raises(RepeatedKeyError) as refused:
        _ = agreement(
            answers=[answer(0, [STRONG])],
            answers_path=ANSWERS,
            reference=reference,
            reference_path=REFERENCE,
        )

    assert (refused.value.path, refused.value.line, refused.value.key) == (REFERENCE, 2, 0)


def test_answers_that_answer_a_question_twice_are_refused() -> None:
    ours = [answer(0, [STRONG]), answer(0, [WEAK])]

    with pytest.raises(RepeatedKeyError) as refused:
        _ = agreement(
            answers=ours,
            answers_path=ANSWERS,
            reference=[answer(0, [STRONG])],
            reference_path=REFERENCE,
        )

    assert (refused.value.path, refused.value.line, refused.value.key) == (ANSWERS, 2, 0)
