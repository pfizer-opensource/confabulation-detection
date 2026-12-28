from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import numpy as np

from confabulation.dataset import (
    Answer,
    QuestionId,
    StatementIndex,
    Subtype,
    SubtypeAssignment,
    SubtypeReference,
    TaskId,
    UnfaithfulClaim,
)
from confabulation.detection import ordered_answers
from confabulation.statistics import Counts, Statistic, UndefinedStatisticError


class Category(StrEnum):
    INJECTION = "injection"
    RECOMBINATION = "recombination"


@dataclass(frozen=True, slots=True, kw_only=True)
class Matches:
    matched: int
    runs: int

    def share(self) -> float:
        if self.runs == 0:
            raise UndefinedStatisticError(Statistic.MATCHED_SHARE)
        return self.matched / self.runs


@dataclass(frozen=True, slots=True, kw_only=True)
class SubtypingAgreement:
    by_subtype: Mapping[Subtype, Matches]
    by_repeat: Mapping[int, Matches]
    unwarranted_deduction: Matches

    @property
    def pooled(self) -> Matches:
        return Matches(
            matched=sum(matches.matched for matches in self.by_subtype.values()),
            runs=sum(matches.runs for matches in self.by_subtype.values()),
        )


def category_of(subtype: Subtype) -> Category | None:
    match subtype:
        case Subtype.INJECTION:
            return Category.INJECTION
        case Subtype.IN_PASSAGE_RECOMBINATION | Subtype.CROSS_PASSAGE_RECOMBINATION:
            return Category.RECOMBINATION
        case Subtype.SUPPORTED | Subtype.UNCLEAR | Subtype.UNASSIGNED:
            return None
        case _:
            assert_never(subtype)


def subtype_distribution(answers: Sequence[Answer]) -> Counter[Subtype]:
    return Counter(
        claim_subtype(answer, claim)
        for answer in answers
        for claim in answer.claims
        if isinstance(claim, UnfaithfulClaim)
    )


def category_counts(
    answers: Sequence[Answer],
    order: Sequence[QuestionId],
    *,
    limits: Counts,
    category: Category,
) -> Counts:
    ordered = ordered_answers(answers, order)
    limit_count, answer_count = len(limits), len(ordered)
    assert limit_count == answer_count, f"{limit_count} limits for {answer_count} answers"
    return np.array(
        [
            sum(
                category_of(claim_subtype(answer, claim)) is category
                and claim.statement < StatementIndex(limits.item(index))
                for claim in answer.claims
                if isinstance(claim, UnfaithfulClaim)
            )
            for index, answer in enumerate(ordered)
        ],
        dtype=np.int64,
    )


def claim_subtype(answer: Answer, claim: UnfaithfulClaim) -> Subtype:
    if claim.subtype is None:
        raise UnsubtypedClaimError(answer.question, claim.statement)
    return claim.subtype


class UnsubtypedClaimError(Exception):
    def __init__(self, question: QuestionId, statement: StatementIndex) -> None:
        super().__init__(
            f"question {question}, statement {statement}: unfaithful claim has no subtype"
        )
        self.question: QuestionId = question
        self.statement: StatementIndex = statement


def subtyping_agreement(
    references: Sequence[SubtypeReference], assignments: Sequence[SubtypeAssignment]
) -> SubtypingAgreement:
    gold = {reference.task: reference for reference in references}
    if len(gold) != len(references):
        labelled = Counter(reference.task for reference in references)
        raise RelabelledTaskError(sorted(task for task, count in labelled.items() if 1 < count))
    unlabelled = sorted({assignment.task for assignment in assignments} - gold.keys())
    if 0 < len(unlabelled):
        raise UnlabelledTaskError(unlabelled)
    scored = [(gold[assignment.task], assignment) for assignment in assignments]
    return SubtypingAgreement(
        by_subtype=_matches(
            (reference.subtype, assigned.subtype is reference.subtype)
            for reference, assigned in scored
        ),
        by_repeat=_matches(
            (assigned.repeat, assigned.subtype is reference.subtype)
            for reference, assigned in scored
        ),
        unwarranted_deduction=Matches(
            matched=sum(
                assigned.unwarranted_deduction is reference.unwarranted_deduction
                for reference, assigned in scored
            ),
            runs=len(scored),
        ),
    )


def _matches[Key: (Subtype, int)](hits: Iterable[tuple[Key, bool]]) -> dict[Key, Matches]:
    matched: Counter[Key] = Counter()
    runs: Counter[Key] = Counter()
    for key, hit in hits:
        runs[key] += 1
        matched[key] += hit
    return {key: Matches(matched=matched[key], runs=runs[key]) for key in sorted(runs)}


class UnlabelledTaskError(Exception):
    def __init__(self, tasks: list[TaskId]) -> None:
        super().__init__(f"runs for tasks without a label: {tasks}")
        self.tasks: list[TaskId] = tasks


class RelabelledTaskError(Exception):
    def __init__(self, tasks: list[TaskId]) -> None:
        super().__init__(f"tasks with more than one reference label: {tasks}")
        self.tasks: list[TaskId] = tasks
