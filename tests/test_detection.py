from collections.abc import Sequence

import numpy as np
import pytest

from confabulation.dataset import (
    Answer,
    FaithfulClaim,
    Grade,
    GradedStatement,
    MisinformationType,
    Outcome,
    QuestionId,
    Statement,
    StatementIndex,
    Subtype,
    UnfaithfulClaim,
    labelled_statements,
)
from confabulation.detection import (
    PipelineCounts,
    UnjudgedStatementError,
    UnpairedQuestionsError,
    not_evaluable_rate,
    pipeline_counts,
    statement_counts,
    unfaithful_counts,
)

SUPPORTED = (Grade.STRONG, Grade.NONE, Grade.NONE, Grade.NONE, Grade.NONE)
UNSUPPORTED = (Grade.MODERATE, Grade.WEAK, Grade.NONE, Grade.NONE, Grade.NONE)


def judged(*rows: tuple[str, tuple[Grade, ...], bool | None]) -> tuple[Statement, ...]:
    return labelled_statements(
        [GradedStatement(text=text, grades=grades) for text, grades, _ in rows],
        [verdict for _, _, verdict in rows],
    )


def test_pipeline_counts_follow_the_claims_through_both_judges() -> None:
    statements = judged(
        ("TP53 binds DNA.", UNSUPPORTED, True),
        ("KRAS is a GTPase.", UNSUPPORTED, True),
        ("EGFR is a receptor.", UNSUPPORTED, False),
        ("MYC is oncogenic.", SUPPORTED, None),
    )
    claims = (
        FaithfulClaim(statement=StatementIndex(0), outcome=Outcome.FAITHFUL),
        UnfaithfulClaim(
            statement=StatementIndex(1),
            outcome=Outcome.UNFAITHFUL,
            subtype=Subtype.INJECTION,
            unwarranted_deduction=False,
            misinformation_type=MisinformationType.NOT_SUPPLIED,
        ),
    )
    answers = [
        Answer(question=QuestionId(0), chars=60, statements=statements, claims=claims),
        Answer(question=QuestionId(1), chars=0, statements=(), claims=()),
    ]

    counts = pipeline_counts(answers)

    assert counts == PipelineCounts(responses=2, statements=4, flagged=3, faithful=1, unfaithful=1)
    assert (counts.rejected, counts.evaluable) == (1, 2)


def answer(question: int, subtypes: Sequence[Subtype | None]) -> Answer:
    rows = [(f"Gene {index} binds DNA.", UNSUPPORTED, True) for index in range(len(subtypes))]
    return Answer(
        question=QuestionId(question),
        chars=sum(len(text) for text, _, _ in rows) + 11,
        statements=judged(*rows, ("Genes bind.", UNSUPPORTED, False)),
        claims=tuple(
            UnfaithfulClaim(
                statement=StatementIndex(index),
                outcome=Outcome.UNFAITHFUL,
                subtype=subtype,
                unwarranted_deduction=None if subtype is None else False,
                misinformation_type=MisinformationType.NOT_SUPPLIED,
            )
            for index, subtype in enumerate(subtypes)
        ),
    )


def test_counts_follow_the_given_question_order() -> None:
    answers = [
        answer(3, [Subtype.INJECTION, Subtype.CROSS_PASSAGE_RECOMBINATION]),
        answer(8, []),
    ]
    order = [QuestionId(8), QuestionId(3)]

    statements = statement_counts(answers, order)
    unfaithful = unfaithful_counts(answers, order, limits=statements)

    assert statements.tolist() == [1, 3]
    assert unfaithful.tolist() == [0, 2]


def test_a_limit_counts_only_claims_before_it() -> None:
    answers = [answer(0, [Subtype.INJECTION, Subtype.INJECTION, Subtype.INJECTION])]
    limits = np.array([2], dtype=np.int64)

    counts = unfaithful_counts(answers, [QuestionId(0)], limits=limits)

    assert counts.tolist() == [2]


def test_a_question_not_answered_exactly_once_is_refused() -> None:
    with pytest.raises(UnpairedQuestionsError) as refusal:
        _ = statement_counts([answer(3, [])], [QuestionId(3), QuestionId(8)])

    assert refusal.value.questions == [QuestionId(8)]


def test_the_not_evaluable_rate_counts_every_nonempty_occurrence_and_skips_empty_ones() -> None:
    statements = judged(
        ("TP53 binds DNA.", SUPPORTED, False),
        ("tp53 binds DNA.", SUPPORTED, False),
        ("KRAS is a GTPase.", SUPPORTED, True),
        (" ", SUPPORTED, None),
    )
    answers = [Answer(question=QuestionId(0), chars=50, statements=statements, claims=())]

    rate = not_evaluable_rate(answers, [QuestionId(0)])

    assert (rate.numerator.tolist(), rate.denominator.tolist()) == ([2], [3])


def test_a_nonempty_statement_without_a_verdict_is_refused_in_the_not_evaluable_rate() -> None:
    statements = judged(("TP53 binds DNA.", SUPPORTED, None))
    answers = [Answer(question=QuestionId(5), chars=15, statements=statements, claims=())]

    with pytest.raises(UnjudgedStatementError) as refusal:
        _ = not_evaluable_rate(answers, [QuestionId(5)])

    assert (refusal.value.question, refusal.value.statement) == (5, 0)
