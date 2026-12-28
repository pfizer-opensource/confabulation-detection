from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import reduce
from operator import add

from confabulation.dataset import Label, Outcome, Review
from confabulation.statistics import Statistic, UndefinedStatisticError


class Cell(StrEnum):
    TRUE_POSITIVE = "true_positive"
    TRUE_NEGATIVE = "true_negative"
    FALSE_POSITIVE = "false_positive"
    FALSE_NEGATIVE = "false_negative"


@dataclass(frozen=True, slots=True, kw_only=True)
class ChanceAgreement:
    chance: float
    scott_pi: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Confusion[Count: (int, float)]:
    true_positive: Count
    true_negative: Count
    false_positive: Count
    false_negative: Count

    def __add__(self, other: Confusion[Count]) -> Confusion[Count]:
        return Confusion(
            true_positive=self.true_positive + other.true_positive,
            true_negative=self.true_negative + other.true_negative,
            false_positive=self.false_positive + other.false_positive,
            false_negative=self.false_negative + other.false_negative,
        )

    @property
    def positives(self) -> Count:
        return self.true_positive + self.false_negative

    @property
    def negatives(self) -> Count:
        return self.true_negative + self.false_positive

    @property
    def agreed(self) -> Count:
        return self.true_positive + self.true_negative

    @property
    def compared(self) -> Count:
        return self.agreed + self.false_positive + self.false_negative

    def sensitivity(self) -> float:
        return _rate(Statistic.SENSITIVITY, self.true_positive, self.positives)

    def specificity(self) -> float:
        return _rate(Statistic.SPECIFICITY, self.true_negative, self.negatives)

    def false_positive_rate(self) -> float:
        return _rate(Statistic.FALSE_POSITIVE_RATE, self.false_positive, self.negatives)

    def false_negative_rate(self) -> float:
        return _rate(Statistic.FALSE_NEGATIVE_RATE, self.false_negative, self.positives)

    def accuracy(self) -> float:
        return _rate(Statistic.ACCURACY, self.agreed, self.compared)


def _rate[Count: (int, float)](statistic: Statistic, part: Count, whole: Count) -> float:
    if whole == 0:
        raise UndefinedStatisticError(statistic)
    return part / whole


def pooled[Count: (int, float)](confusions: Sequence[Confusion[Count]]) -> Confusion[Count]:
    assert 0 < len(confusions), "pooling needs a confusion"
    return reduce(add, confusions)


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluabilityTable:
    rejected_not_evaluable: int
    rejected_evaluable: int
    accepted_not_evaluable: int
    accepted_evaluable: int

    def kappa(self) -> float:
        total = (
            self.rejected_not_evaluable
            + self.rejected_evaluable
            + self.accepted_not_evaluable
            + self.accepted_evaluable
        )
        if total == 0:
            raise UndefinedStatisticError(Statistic.KAPPA)
        observed = (self.rejected_not_evaluable + self.accepted_evaluable) / total
        rejected = (self.rejected_not_evaluable + self.rejected_evaluable) / total
        not_evaluable = (self.rejected_not_evaluable + self.accepted_not_evaluable) / total
        expected = rejected * not_evaluable + (1 - rejected) * (1 - not_evaluable)
        if expected == 1:
            raise UndefinedStatisticError(Statistic.KAPPA)
        return (observed - expected) / (1 - expected)


def chance_agreement(reviews: Sequence[Review]) -> ChanceAgreement:
    assert all(review.binary for review in reviews), "chance agreement needs two binary labels"
    if len(reviews) == 0:
        raise UndefinedStatisticError(Statistic.CHANCE_AGREEMENT)
    exact = sum(review.concordant is not None for review in reviews)
    unfaithful = sum(review.ratings.count(Label.UNFAITHFUL) for review in reviews)
    unfaithful_share = unfaithful / (2 * len(reviews))
    chance = unfaithful_share**2 + (1 - unfaithful_share) ** 2
    if chance == 1:
        raise UndefinedStatisticError(Statistic.SCOTT_PI)
    return ChanceAgreement(chance=chance, scott_pi=(exact / len(reviews) - chance) / (1 - chance))


def judge_confusion(reviews: Sequence[Review]) -> Confusion[int]:
    cells = Counter(cell for cell, _ in judged_cells(reviews))
    return Confusion(
        true_positive=cells[Cell.TRUE_POSITIVE],
        true_negative=cells[Cell.TRUE_NEGATIVE],
        false_positive=cells[Cell.FALSE_POSITIVE],
        false_negative=cells[Cell.FALSE_NEGATIVE],
    )


def weighted_judge_confusion(reviews: Sequence[Review]) -> Confusion[float]:
    weights = dict.fromkeys(Cell, 0.0)
    for cell, review in judged_cells(reviews):
        weights[cell] += 1 / review.inclusion_probability
    return Confusion(
        true_positive=weights[Cell.TRUE_POSITIVE],
        true_negative=weights[Cell.TRUE_NEGATIVE],
        false_positive=weights[Cell.FALSE_POSITIVE],
        false_negative=weights[Cell.FALSE_NEGATIVE],
    )


def judged_cells(reviews: Sequence[Review]) -> Iterator[tuple[Cell, Review]]:
    for review in reviews:
        reference = review.binary_reference
        if review.judge is None or reference is None:
            continue
        yield confusion_cell(review.judge, reference), review


def confusion_cell(judge: Outcome, reference: Label) -> Cell:
    match judge, reference:
        case Outcome.UNFAITHFUL, Label.UNFAITHFUL:
            return Cell.TRUE_POSITIVE
        case Outcome.FAITHFUL, Label.FAITHFUL:
            return Cell.TRUE_NEGATIVE
        case Outcome.UNFAITHFUL, Label.FAITHFUL:
            return Cell.FALSE_POSITIVE
        case Outcome.FAITHFUL, Label.UNFAITHFUL:
            return Cell.FALSE_NEGATIVE
        case _, Label.NOT_EVALUABLE:
            raise AssertionError(f"a {judge} verdict compared with a not-evaluable reference")


def weighted_unfaithful_share(reviews: Sequence[Review]) -> float:
    scored = [
        (reference, 1 / review.inclusion_probability)
        for review in reviews
        if (reference := review.binary_reference) is not None
    ]
    if len(scored) == 0:
        raise UndefinedStatisticError(Statistic.WEIGHTED_UNFAITHFUL_SHARE)
    unfaithful = sum(weight for reference, weight in scored if reference is Label.UNFAITHFUL)
    return unfaithful / sum(weight for _, weight in scored)


def evaluability_table(reviews: Sequence[Review]) -> EvaluabilityTable:
    cells = [
        (review.evaluable, reference is Label.NOT_EVALUABLE)
        for review in reviews
        if (reference := review.concordant) is not None
    ]
    return EvaluabilityTable(
        rejected_not_evaluable=cells.count((False, True)),
        rejected_evaluable=cells.count((False, False)),
        accepted_not_evaluable=cells.count((True, True)),
        accepted_evaluable=cells.count((True, False)),
    )
