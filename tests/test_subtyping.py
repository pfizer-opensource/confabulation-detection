from collections import Counter

import pytest

from confabulation.dataset import (
    QuestionId,
    Subtype,
    SubtypeAssignment,
    SubtypeReference,
    TaskId,
)
from confabulation.detection import statement_counts
from confabulation.statistics import Statistic, UndefinedStatisticError
from confabulation.subtyping import (
    Category,
    Matches,
    RelabelledTaskError,
    SubtypingAgreement,
    UnlabelledTaskError,
    UnsubtypedClaimError,
    category_counts,
    category_of,
    subtype_distribution,
    subtyping_agreement,
)
from tests.helpers import subtyped_answer


def test_recombination_holds_both_recombination_subtypes() -> None:
    categories = {subtype: category_of(subtype) for subtype in Subtype}

    assert categories == {
        Subtype.INJECTION: Category.INJECTION,
        Subtype.IN_PASSAGE_RECOMBINATION: Category.RECOMBINATION,
        Subtype.CROSS_PASSAGE_RECOMBINATION: Category.RECOMBINATION,
        Subtype.SUPPORTED: None,
        Subtype.UNCLEAR: None,
        Subtype.UNASSIGNED: None,
    }


def test_the_distribution_counts_each_unfaithful_claim_by_its_subtype() -> None:
    subtypes = [Subtype.INJECTION, Subtype.INJECTION, Subtype.UNCLEAR]
    answers = [subtyped_answer(0, subtypes)]

    assert subtype_distribution(answers) == Counter({Subtype.INJECTION: 2, Subtype.UNCLEAR: 1})


def test_an_unsubtyped_claim_is_refused_in_the_distribution() -> None:
    with pytest.raises(UnsubtypedClaimError) as refusal:
        _ = subtype_distribution([subtyped_answer(4, [Subtype.INJECTION, None])])

    assert (refusal.value.question, refusal.value.statement) == (4, 1)


def test_a_category_counts_only_its_subtypes() -> None:
    subtypes = [
        Subtype.INJECTION,
        Subtype.IN_PASSAGE_RECOMBINATION,
        Subtype.CROSS_PASSAGE_RECOMBINATION,
        Subtype.SUPPORTED,
    ]
    answers = [subtyped_answer(0, subtypes)]
    order = [QuestionId(0)]
    limits = statement_counts(answers, order)

    injection = category_counts(answers, order, limits=limits, category=Category.INJECTION)
    recombination = category_counts(answers, order, limits=limits, category=Category.RECOMBINATION)

    assert (injection.tolist(), recombination.tolist()) == ([1], [2])


def test_an_unsubtyped_claim_is_refused_when_counting_a_category() -> None:
    answers = [subtyped_answer(4, [Subtype.INJECTION, None])]
    order = [QuestionId(4)]

    with pytest.raises(UnsubtypedClaimError) as refusal:
        _ = category_counts(
            answers,
            order,
            limits=statement_counts(answers, order),
            category=Category.INJECTION,
        )

    assert (refusal.value.question, refusal.value.statement) == (4, 1)


def reference(task: str, subtype: Subtype, *, unwarranted_deduction: bool) -> SubtypeReference:
    return SubtypeReference(
        task=TaskId(task), subtype=subtype, unwarranted_deduction=unwarranted_deduction
    )


def assignment(
    task: str, repeat: int, subtype: Subtype, *, unwarranted_deduction: bool
) -> SubtypeAssignment:
    return SubtypeAssignment(
        task=TaskId(task),
        repeat=repeat,
        subtype=subtype,
        unwarranted_deduction=unwarranted_deduction,
    )


def test_agreement_counts_exact_subtype_matches_by_gold_subtype_and_by_repeat() -> None:
    references = [
        reference("a", Subtype.INJECTION, unwarranted_deduction=False),
        reference("b", Subtype.SUPPORTED, unwarranted_deduction=True),
    ]
    assignments = [
        assignment("a", 0, Subtype.INJECTION, unwarranted_deduction=False),
        assignment("a", 1, Subtype.CROSS_PASSAGE_RECOMBINATION, unwarranted_deduction=False),
        assignment("b", 0, Subtype.SUPPORTED, unwarranted_deduction=False),
    ]

    agreement = subtyping_agreement(references, assignments)

    assert agreement.by_subtype == {
        Subtype.INJECTION: Matches(matched=1, runs=2),
        Subtype.SUPPORTED: Matches(matched=1, runs=1),
    }
    assert agreement.by_repeat == {0: Matches(matched=2, runs=2), 1: Matches(matched=0, runs=1)}
    assert agreement.unwarranted_deduction == Matches(matched=2, runs=3)


def test_the_share_of_no_runs_is_undefined() -> None:
    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = Matches(matched=0, runs=0).share()

    assert refusal.value.statistic is Statistic.MATCHED_SHARE


def test_an_assignment_for_a_task_without_a_reference_is_refused() -> None:
    references = [reference("a", Subtype.INJECTION, unwarranted_deduction=False)]
    assignments = [assignment("z", 0, Subtype.INJECTION, unwarranted_deduction=False)]

    with pytest.raises(UnlabelledTaskError) as refusal:
        _ = subtyping_agreement(references, assignments)

    assert refusal.value.tasks == ["z"]


def test_a_task_with_two_reference_labels_is_refused() -> None:
    references = [
        reference("a", Subtype.INJECTION, unwarranted_deduction=False),
        reference("a", Subtype.SUPPORTED, unwarranted_deduction=False),
    ]

    with pytest.raises(RelabelledTaskError) as refusal:
        _ = subtyping_agreement(references, [])

    assert refusal.value.tasks == ["a"]


def test_pooled_matches_add_every_subtype() -> None:
    agreement = SubtypingAgreement(
        by_subtype={
            Subtype.INJECTION: Matches(matched=1, runs=2),
            Subtype.SUPPORTED: Matches(matched=3, runs=6),
        },
        by_repeat={},
        unwarranted_deduction=Matches(matched=0, runs=8),
    )

    assert agreement.pooled == Matches(matched=4, runs=8)


def test_a_share_divides_matched_by_runs() -> None:
    assert Matches(matched=3, runs=4).share() == 0.75
