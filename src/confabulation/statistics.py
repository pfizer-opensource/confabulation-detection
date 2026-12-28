import math
import random
import statistics
from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import groupby
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from pydantic import computed_field

RESAMPLES_MAX: Final = 100_000
PERMUTATIONS_MAX: Final = 100_000
SIGNIFICANCE_LEVEL: Final = 0.05
LOG_RATIO_TOLERANCE: Final = 1e-12
PERMUTATION_TOLERANCE: Final = 1e-15
INTERVAL_QUANTILES: Final = 40
INTERVAL_PERCENTILES: Final = (2.5, 97.5)
Z_95: Final = 1.959963984540054
assert INTERVAL_PERCENTILES == (100 / INTERVAL_QUANTILES, 100 - 100 / INTERVAL_QUANTILES), (
    f"percentiles {INTERVAL_PERCENTILES} do not cut {INTERVAL_QUANTILES} quantiles"
)
assert math.isclose(
    statistics.NormalDist().inv_cdf(1 - 1 / INTERVAL_QUANTILES), Z_95, rel_tol=1e-15
), f"z {Z_95} is not the two-sided {100 - 200 / INTERVAL_QUANTILES}% quantile"

type Counts = NDArray[np.int64]
type Rates = NDArray[np.float64]
type Labels = NDArray[np.int64]
type Strata = NDArray[np.int64]


class Scaling(StrEnum):
    NUMERATOR = "numerator"
    QUOTIENT = "quotient"


@dataclass(frozen=True, slots=True, kw_only=True)
class RateRatio:
    ratio: float
    ci_lower: float
    ci_upper: float
    p_value: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Estimate:
    estimate: float
    ci_lower: float
    ci_upper: float


@dataclass(frozen=True, slots=True, kw_only=True)
class QuestionRate:
    numerator: Counts
    denominator: Counts


@dataclass(frozen=True, slots=True, kw_only=True)
class Comparison:
    condition: QuestionRate
    reference: QuestionRate


@dataclass(frozen=True, slots=True, kw_only=True)
class Proportion:
    successes: int
    total: int
    ci_lower: float
    ci_upper: float

    @computed_field
    @property
    def estimate(self) -> float:
        return self.successes / self.total


@dataclass(frozen=True, slots=True, kw_only=True)
class Interval:
    ci_lower: float
    ci_upper: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Labelled[Values: (Rates, Counts)]:
    values: Values
    labels: Labels
    strata: Strata

    def relabelled(self, labels: Labels) -> Labelled[Values]:
        return Labelled(values=self.values, labels=labels, strata=self.strata)


class Statistic(StrEnum):
    RATE = "rate"
    RATE_RATIO = "rate ratio"
    RATIO_OF_RATE_RATIOS = "ratio of rate ratios"
    STRATIFIED_MEAN_DIFFERENCE = "stratified mean difference"
    POOLED_FRACTION_DIFFERENCE = "pooled fraction difference"
    PROPORTION = "proportion"
    KAPPA = "kappa"
    SENSITIVITY = "sensitivity"
    SPECIFICITY = "specificity"
    FALSE_POSITIVE_RATE = "false positive rate"
    FALSE_NEGATIVE_RATE = "false negative rate"
    ACCURACY = "accuracy"
    CHANCE_AGREEMENT = "chance agreement"
    SCOTT_PI = "Scott's pi"
    WEIGHTED_UNFAITHFUL_SHARE = "weighted unfaithful share"
    MATCHED_SHARE = "matched share"


class UndefinedStatisticError(Exception):
    def __init__(self, statistic: Statistic) -> None:
        super().__init__(f"{statistic} is undefined: its denominator is zero")
        self.statistic: Statistic = statistic


def rate_ratio(comparison: Comparison, *, resamples: Counts) -> RateRatio:
    observed, resampled = _ratios(comparison, resamples)
    return _ratio_summary(observed, resampled, Statistic.RATE_RATIO)


def ratio_of_rate_ratios(
    *, numerator: Comparison, denominator: Comparison, resamples: Counts
) -> RateRatio:
    numerator_ratio, numerator_resampled = _ratios(numerator, resamples)
    denominator_ratio, denominator_resampled = _ratios(denominator, resamples)
    if denominator_ratio == 0:
        raise UndefinedStatisticError(Statistic.RATIO_OF_RATE_RATIOS)
    with np.errstate(divide="ignore", invalid="ignore"):
        resampled = (numerator_resampled / denominator_resampled).astype(np.float64)
    return _ratio_summary(
        numerator_ratio / denominator_ratio, resampled, Statistic.RATIO_OF_RATE_RATIOS
    )


def _ratios(comparison: Comparison, resamples: Counts) -> tuple[float, Rates]:
    condition_rate, condition_resampled = _rates(
        comparison.condition, resamples, scale=1, scaling=Scaling.NUMERATOR
    )
    reference_rate, reference_resampled = _rates(
        comparison.reference, resamples, scale=1, scaling=Scaling.NUMERATOR
    )
    if reference_rate == 0:
        raise UndefinedStatisticError(Statistic.RATE_RATIO)
    with np.errstate(divide="ignore", invalid="ignore"):
        resampled = (condition_resampled / reference_resampled).astype(np.float64)
    return condition_rate / reference_rate, resampled


def _ratio_summary(observed: float, resampled: Rates, statistic: Statistic) -> RateRatio:
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratios = np.log(resampled).astype(np.float64)
    defined = log_ratios[~np.isnan(log_ratios)]
    if len(defined) == 0:
        raise UndefinedStatisticError(statistic)
    count = len(log_ratios)
    above = (int(np.count_nonzero(0 <= defined)) + 1) / (count + 1)
    below = (int(np.count_nonzero(defined <= 0)) + 1) / (count + 1)
    interval = np.exp(np.percentile(defined, INTERVAL_PERCENTILES)).astype(np.float64)
    return RateRatio(
        ratio=observed,
        ci_lower=interval.item(0),
        ci_upper=interval.item(1),
        p_value=min(1.0, 2 * min(above, below)),
    )


def rate_interval(
    rate: QuestionRate, *, resamples: Counts, scale: int, scaling: Scaling
) -> Estimate:
    estimate, resampled = _rates(rate, resamples, scale=scale, scaling=scaling)
    defined = resampled[~np.isnan(resampled)]
    if len(defined) == 0:
        raise UndefinedStatisticError(Statistic.RATE)
    interval = np.percentile(defined, INTERVAL_PERCENTILES)
    return Estimate(estimate=estimate, ci_lower=interval.item(0), ci_upper=interval.item(1))


def _rates(
    rate: QuestionRate, resamples: Counts, *, scale: int, scaling: Scaling
) -> tuple[float, Rates]:
    numerator, denominator = int(rate.numerator.sum()), int(rate.denominator.sum())
    if denominator == 0:
        raise UndefinedStatisticError(Statistic.RATE)
    with np.errstate(divide="ignore", invalid="ignore"):
        match scaling:
            case Scaling.NUMERATOR:
                observed = scale * numerator / denominator
                resampled = (scale * (resamples @ rate.numerator)) / (resamples @ rate.denominator)
            case Scaling.QUOTIENT:
                observed = scale * (numerator / denominator)
                resampled = scale * ((resamples @ rate.numerator) / (resamples @ rate.denominator))
            case _:
                assert_never(scaling)
    return observed, resampled.astype(np.float64)


def bootstrap_resamples(rng: np.random.Generator, *, questions: int, resamples: int) -> Counts:
    if questions < 1:
        raise NoQuestionsError(questions)
    _check_resamples(resamples)
    return rng.multinomial(questions, np.full(questions, 1 / questions), size=resamples)


def _check_resamples(resamples: int) -> None:
    if resamples < 1:
        raise TooFewResamplesError(resamples)
    if RESAMPLES_MAX < resamples:
        raise TooManyResamplesError(resamples)


class NoQuestionsError(Exception):
    def __init__(self, questions: int) -> None:
        super().__init__(f"{questions} questions: a resample draws at least one")
        self.questions: int = questions


class TooFewResamplesError(Exception):
    def __init__(self, resamples: int) -> None:
        super().__init__(f"{resamples} resamples, fewer than one")
        self.resamples: int = resamples


class TooManyResamplesError(Exception):
    def __init__(self, resamples: int) -> None:
        super().__init__(f"{resamples} resamples, more than {RESAMPLES_MAX}")
        self.resamples: int = resamples


def paired_permutation_p_value(
    comparison: Comparison, rng: np.random.Generator, *, permutations: int
) -> float:
    _check_permutations(permutations)
    condition, reference = comparison.condition, comparison.reference
    questions = len(condition.numerator)
    assert len(condition.denominator) == questions, f"{len(condition.denominator)} vs {questions}"
    assert len(reference.numerator) == questions, f"{len(reference.numerator)} vs {questions}"
    assert len(reference.denominator) == questions, f"{len(reference.denominator)} vs {questions}"
    totals = (
        condition.numerator,
        condition.denominator,
        reference.numerator,
        reference.denominator,
    )
    if not all(0 < int(total.sum()) for total in totals):
        raise UndefinedStatisticError(Statistic.RATE_RATIO)
    threshold = abs(math.log(_observed(condition) / _observed(reference))) - LOG_RATIO_TOLERANCE
    swaps = rng.integers(0, 2, size=(permutations, questions))
    condition_numerators, reference_numerators = _permuted_sums(
        swaps, condition.numerator, reference.numerator
    )
    condition_denominators, reference_denominators = _permuted_sums(
        swaps, condition.denominator, reference.denominator
    )
    sums = (
        condition_numerators,
        reference_numerators,
        condition_denominators,
        reference_denominators,
    )
    if not all(bool(np.all(0 < permuted_sums)) for permuted_sums in sums):
        raise UndefinedStatisticError(Statistic.RATE_RATIO)
    permuted = (condition_numerators / condition_denominators) / (
        reference_numerators / reference_denominators
    )
    extreme = int(np.count_nonzero(threshold <= np.abs(np.log(permuted)).astype(np.float64)))
    return (extreme + 1) / (permutations + 1)


def _observed(rate: QuestionRate) -> float:
    return int(rate.numerator.sum()) / int(rate.denominator.sum())


def paired_mean_difference(differences: Counts, resamples: Counts) -> Estimate:
    questions = len(differences)
    if questions < 1:
        raise NoQuestionsError(questions)
    assert resamples.shape[1] == questions, f"resamples over {resamples.shape[1]} of {questions}"
    resampled = (resamples @ differences) / questions
    interval = np.percentile(resampled, INTERVAL_PERCENTILES)
    return Estimate(
        estimate=int(differences.sum()) / questions,
        ci_lower=interval.item(0),
        ci_upper=interval.item(1),
    )


def sign_flip_p_value(differences: Counts, rng: np.random.Generator, *, permutations: int) -> float:
    _check_permutations(permutations)
    questions = len(differences)
    if questions < 1:
        raise NoQuestionsError(questions)
    threshold = abs(int(differences.sum())) - PERMUTATION_TOLERANCE
    signs = 1 - 2 * rng.integers(0, 2, size=(permutations, questions))
    permuted = np.abs(signs @ differences)
    extreme = int(np.count_nonzero(threshold <= permuted))
    return (extreme + 1) / (permutations + 1)


def _permuted_sums(swaps: Counts, condition: Counts, reference: Counts) -> tuple[Counts, Counts]:
    condition_total, reference_total = int(condition.sum()), int(reference.sum())
    permuted_condition = condition_total - swaps @ (condition - reference)
    return permuted_condition, condition_total + reference_total - permuted_condition


def _check_permutations(permutations: int) -> None:
    if permutations < 1:
        raise TooFewPermutationsError(permutations)
    if PERMUTATIONS_MAX < permutations:
        raise TooManyPermutationsError(permutations)


class TooFewPermutationsError(Exception):
    def __init__(self, permutations: int) -> None:
        super().__init__(f"{permutations} permutations, fewer than one")
        self.permutations: int = permutations


class TooManyPermutationsError(Exception):
    def __init__(self, permutations: int) -> None:
        super().__init__(f"{permutations} permutations, more than {PERMUTATIONS_MAX}")
        self.permutations: int = permutations


def q_values(p_values: Sequence[float]) -> list[float]:
    count = len(p_values)
    ranked = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running_min = 1.0
    for rank, index in reversed(list(enumerate(ranked, start=1))):
        running_min = min(running_min, p_values[index] * count / rank)
        adjusted[index] = running_min
    return adjusted


def label_permutation_p_value[Values: (Rates, Counts)](
    labelled: Labelled[Values],
    *,
    statistic: Callable[[Labelled[Values]], float],
    rng: np.random.Generator,
    permutations: int,
) -> float:
    _check_permutations(permutations)
    assert len(labelled.values) == len(labelled.labels), (
        f"{len(labelled.values)} values, {len(labelled.labels)} labels"
    )
    assert len(labelled.labels) == len(labelled.strata), (
        f"{len(labelled.labels)} labels, {len(labelled.strata)} strata"
    )
    observed = statistic(labelled)
    permuted = labelled.labels.copy()
    null = np.empty(permutations, dtype=np.float64)
    blocks = [np.flatnonzero(members) for members in _stratum_masks(labelled.strata)]
    for permutation in range(permutations):
        for block in blocks:
            permuted[block] = rng.permutation(permuted[block])
        null[permutation] = statistic(labelled.relabelled(permuted))
    extreme = int(np.count_nonzero(abs(observed) - PERMUTATION_TOLERANCE <= np.abs(null)))
    return (1 + extreme) / (1 + permutations)


def _stratum_masks(strata: Strata) -> list[NDArray[np.bool_]]:
    return [np.equal(strata, stratum) for stratum in map(int, np.unique(strata))]


def stratified_mean_difference(labelled: Labelled[Rates]) -> float:
    values: Rates = labelled.values
    numerator = denominator = 0.0
    for members in _stratum_masks(labelled.strata):
        first: Rates = values[_label_mask(members, labelled.labels, 0)]
        second: Rates = values[_label_mask(members, labelled.labels, 1)]
        if 0 < len(first) and 0 < len(second):
            weight = len(first) * len(second) / (len(first) + len(second))
            numerator += weight * (float(second.mean()) - float(first.mean()))
            denominator += weight
    if denominator == 0:
        raise UndefinedStatisticError(Statistic.STRATIFIED_MEAN_DIFFERENCE)
    return numerator / denominator


def _label_mask(members: NDArray[np.bool_], labels: Labels, label: int) -> NDArray[np.bool_]:
    return np.logical_and(members, np.equal(labels, label))


def pooled_fraction_difference(labelled: Labelled[Counts]) -> float:
    values: Counts = labelled.values
    numerator = denominator = 0.0
    for members in _stratum_masks(labelled.strata):
        first: Counts = values[_label_mask(members, labelled.labels, 0)].sum(axis=0)
        second: Counts = values[_label_mask(members, labelled.labels, 1)].sum(axis=0)
        if first.item(1) <= 0 or second.item(1) <= 0:
            raise UndefinedStatisticError(Statistic.POOLED_FRACTION_DIFFERENCE)
        weight = first.item(1) + second.item(1)
        numerator += weight * (second.item(0) / second.item(1) - first.item(0) / first.item(1))
        denominator += weight
    return numerator / denominator


def proportion(successes: int, total: int) -> Proportion:
    if total == 0:
        raise UndefinedStatisticError(Statistic.PROPORTION)
    assert 0 <= successes <= total, f"{successes} of {total}"
    share = successes / total
    denominator = 1 + Z_95**2 / total
    center = (share + Z_95**2 / (2 * total)) / denominator
    half_width = (
        Z_95 * math.sqrt(share * (1 - share) / total + Z_95**2 / (4 * total**2)) / denominator
    )
    return Proportion(
        successes=successes,
        total=total,
        ci_lower=max(0.0, center - half_width),
        ci_upper=min(1.0, center + half_width),
    )


def cohen_kappa[Category: Hashable](pairs: Sequence[tuple[Category, Category]]) -> float:
    if len(pairs) == 0:
        raise UndefinedStatisticError(Statistic.KAPPA)
    observed = sum(first == second for first, second in pairs) / len(pairs)
    firsts = Counter(first for first, _ in pairs)
    seconds = Counter(second for _, second in pairs)
    expected = sum(firsts[category] * seconds[category] for category in firsts) / len(pairs) ** 2
    if expected == 1:
        raise UndefinedStatisticError(Statistic.KAPPA)
    return (observed - expected) / (1 - expected)


def stratum_groups[T](
    items: Sequence[T], *, key: Callable[[T], str], order: Callable[[T], str]
) -> list[list[T]]:
    by_stratum = sorted(sorted(items, key=order), key=key)
    return [list(members) for _, members in groupby(by_stratum, key=key)]


def stratified_samples[T](
    strata: Sequence[Sequence[T]], rng: random.Random, *, resamples: int
) -> Iterator[list[T]]:
    _check_resamples(resamples)
    for _ in range(resamples):
        yield [item for members in strata for item in rng.choices(members, k=len(members))]


def percentile_interval(values: Sequence[float]) -> Interval:
    cuts = statistics.quantiles(values, n=INTERVAL_QUANTILES, method="inclusive")
    return Interval(ci_lower=cuts[0], ci_upper=cuts[-1])
