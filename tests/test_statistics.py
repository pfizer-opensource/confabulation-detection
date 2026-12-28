import random
from collections.abc import Callable

import numpy as np
import pytest

from confabulation.statistics import (
    PERMUTATIONS_MAX,
    RESAMPLES_MAX,
    Z_95,
    Comparison,
    Counts,
    Estimate,
    Interval,
    Labelled,
    NoQuestionsError,
    QuestionRate,
    RateRatio,
    Rates,
    Scaling,
    Statistic,
    TooFewPermutationsError,
    TooFewResamplesError,
    TooManyPermutationsError,
    TooManyResamplesError,
    UndefinedStatisticError,
    bootstrap_resamples,
    cohen_kappa,
    label_permutation_p_value,
    paired_mean_difference,
    paired_permutation_p_value,
    percentile_interval,
    pooled_fraction_difference,
    proportion,
    q_values,
    rate_interval,
    rate_ratio,
    ratio_of_rate_ratios,
    sign_flip_p_value,
    stratified_mean_difference,
    stratified_samples,
    stratum_groups,
)

EXTREME_SWAP_SHARE = 0.5
EXTREME_SWAP_TOLERANCE = 0.02


def test_each_resample_draws_as_many_questions_as_there_are() -> None:
    resamples = bootstrap_resamples(np.random.default_rng(7), questions=5, resamples=200)
    questions_drawn = resamples @ np.ones(5, dtype=np.int64)

    assert resamples.shape == (200, 5)
    assert questions_drawn.tolist() == [5] * 200


def test_more_resamples_than_the_bound_are_refused() -> None:
    with pytest.raises(TooManyResamplesError) as refusal:
        _ = bootstrap_resamples(np.random.default_rng(7), questions=5, resamples=RESAMPLES_MAX + 1)

    assert refusal.value.resamples == RESAMPLES_MAX + 1


@pytest.mark.parametrize(
    "resamples", [pytest.param(0, id="none"), pytest.param(-1, id="a negative count")]
)
def test_fewer_than_one_resample_is_refused(resamples: int) -> None:
    with pytest.raises(TooFewResamplesError) as refusal:
        _ = bootstrap_resamples(np.random.default_rng(7), questions=5, resamples=resamples)

    assert refusal.value.resamples == resamples


def test_resampling_no_questions_is_refused() -> None:
    with pytest.raises(NoQuestionsError) as refusal:
        _ = bootstrap_resamples(np.random.default_rng(7), questions=0, resamples=10)

    assert refusal.value.questions == 0


def test_a_rate_compared_with_itself_has_ratio_one_and_p_one() -> None:
    rate = QuestionRate(numerator=np.array([1, 0, 2]), denominator=np.array([4, 6, 5]))
    resamples = bootstrap_resamples(np.random.default_rng(7), questions=3, resamples=100)

    ratio = rate_ratio(Comparison(condition=rate, reference=rate), resamples=resamples)

    assert ratio == RateRatio(ratio=1.0, ci_lower=1.0, ci_upper=1.0, p_value=1.0)


def test_a_rate_ratio_is_two_sided_over_the_resamples() -> None:
    condition = QuestionRate(numerator=np.array([2, 4]), denominator=np.array([1, 1]))
    reference = QuestionRate(numerator=np.array([1, 1]), denominator=np.array([1, 1]))
    resamples = np.array([[1, 1], [2, 0], [0, 2]])

    ratio = rate_ratio(Comparison(condition=condition, reference=reference), resamples=resamples)

    assert (ratio.ratio, ratio.ci_lower, ratio.ci_upper, ratio.p_value) == pytest.approx(
        (3.0, 2 * (3 / 2) ** 0.05, 3 * (4 / 3) ** 0.95, 0.5), rel=1e-15
    )


def test_a_rate_ratio_against_a_zero_reference_rate_is_undefined() -> None:
    condition = QuestionRate(numerator=np.array([2, 4]), denominator=np.array([1, 1]))
    reference = QuestionRate(numerator=np.array([0, 0]), denominator=np.array([1, 1]))

    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = rate_ratio(
            Comparison(condition=condition, reference=reference), resamples=np.array([[1, 1]])
        )

    assert refusal.value.statistic is Statistic.RATE_RATIO


def test_a_rate_ratio_counts_resamples_with_no_events_in_neither_tail_as_the_study_did() -> None:
    condition = QuestionRate(numerator=np.array([2, 0]), denominator=np.array([1, 1]))
    reference = QuestionRate(numerator=np.array([1, 0]), denominator=np.array([1, 1]))
    resamples = np.array([[1, 1], [0, 2], [2, 0]])

    ratio = rate_ratio(Comparison(condition=condition, reference=reference), resamples=resamples)

    assert (ratio.ratio, ratio.ci_lower, ratio.ci_upper, ratio.p_value) == pytest.approx(
        (2.0, 2.0, 2.0, 2 * (0 + 1) / (3 + 1)), rel=1e-15
    )


def test_a_rate_ratio_whose_every_resample_has_no_events_is_undefined() -> None:
    condition = QuestionRate(numerator=np.array([2, 0]), denominator=np.array([1, 1]))
    reference = QuestionRate(numerator=np.array([1, 0]), denominator=np.array([1, 1]))

    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = rate_ratio(
            Comparison(condition=condition, reference=reference), resamples=np.array([[0, 2]])
        )

    assert refusal.value.statistic is Statistic.RATE_RATIO


def test_a_ratio_of_rate_ratios_divides_the_two_ratios_in_every_resample() -> None:
    ones = np.array([1, 1])
    numerator = Comparison(
        condition=QuestionRate(numerator=np.array([2, 4]), denominator=ones),
        reference=QuestionRate(numerator=ones, denominator=ones),
    )
    denominator = Comparison(
        condition=QuestionRate(numerator=np.array([1, 2]), denominator=ones),
        reference=QuestionRate(numerator=ones, denominator=ones),
    )
    resamples = np.array([[1, 1], [2, 0], [0, 2]])

    ratio = ratio_of_rate_ratios(numerator=numerator, denominator=denominator, resamples=resamples)

    assert ratio == RateRatio(ratio=2.0, ci_lower=2.0, ci_upper=2.0, p_value=2 / 4)


def test_a_ratio_of_rate_ratios_over_a_zero_ratio_is_undefined() -> None:
    ones = np.array([1, 1])
    numerator = Comparison(
        condition=QuestionRate(numerator=ones, denominator=ones),
        reference=QuestionRate(numerator=ones, denominator=ones),
    )
    denominator = Comparison(
        condition=QuestionRate(numerator=np.array([0, 0]), denominator=ones),
        reference=QuestionRate(numerator=ones, denominator=ones),
    )

    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = ratio_of_rate_ratios(
            numerator=numerator, denominator=denominator, resamples=np.array([[1, 1]])
        )

    assert refusal.value.statistic is Statistic.RATIO_OF_RATE_RATIOS


def test_a_paired_mean_difference_is_the_mean_with_a_percentile_interval_over_resamples() -> None:
    differences = np.array([1, 3], dtype=np.int64)
    resamples = np.array([[2, 0], [0, 2], [1, 1]], dtype=np.int64)

    difference = paired_mean_difference(differences, resamples)

    assert difference == Estimate(estimate=2.0, ci_lower=1.05, ci_upper=2.95)


def test_a_sign_flip_over_one_question_is_always_as_extreme_as_observed() -> None:
    p_value = sign_flip_p_value(
        np.array([5], dtype=np.int64), np.random.default_rng(7), permutations=100
    )

    assert p_value == 1.0


def test_a_sign_flip_p_value_counts_flips_as_extreme_as_observed_plus_one() -> None:
    permutations = 50
    swaps = np.random.default_rng(7).integers(0, 2, size=(permutations, 2))
    differing = int(np.count_nonzero(swaps @ np.array([1, -1], dtype=np.int64)))
    same_signs = permutations - differing

    p_value = sign_flip_p_value(
        np.array([2, 2], dtype=np.int64), np.random.default_rng(7), permutations=permutations
    )

    assert p_value == (same_signs + 1) / (permutations + 1)


def test_a_sign_flip_p_value_never_falls_below_its_plus_one_floor() -> None:
    differences = np.array([40, 1, -1, 2, -2, 1], dtype=np.int64)

    p_value = sign_flip_p_value(differences, np.random.default_rng(7), permutations=99)

    assert 1 / 100 <= p_value


@pytest.mark.parametrize(
    "measure",
    [
        pytest.param(
            lambda: paired_mean_difference(
                np.array([], dtype=np.int64), np.zeros((1, 0), dtype=np.int64)
            ),
            id="mean difference",
        ),
        pytest.param(
            lambda: sign_flip_p_value(
                np.array([], dtype=np.int64), np.random.default_rng(7), permutations=10
            ),
            id="sign flip",
        ),
    ],
)
def test_a_paired_length_comparison_over_no_questions_is_refused(
    measure: Callable[[], object],
) -> None:
    with pytest.raises(NoQuestionsError):
        _ = measure()


def test_a_rate_interval_scales_the_estimate_and_its_resamples() -> None:
    rate = QuestionRate(numerator=np.array([1, 3]), denominator=np.array([10, 10]))
    resamples = np.array([[1, 1], [2, 0], [0, 2]])

    interval = rate_interval(rate, resamples=resamples, scale=1000, scaling=Scaling.NUMERATOR)

    assert interval == Estimate(estimate=200.0, ci_lower=105.0, ci_upper=295.0)


def test_quotient_scaling_multiplies_after_dividing() -> None:
    rate = QuestionRate(numerator=np.array([1]), denominator=np.array([3]))

    interval = rate_interval(rate, resamples=np.array([[1]]), scale=100, scaling=Scaling.QUOTIENT)

    assert interval == Estimate(
        estimate=100 * (1 / 3), ci_lower=100 * (1 / 3), ci_upper=100 * (1 / 3)
    )


def test_numerator_scaling_multiplies_before_dividing() -> None:
    rate = QuestionRate(numerator=np.array([1]), denominator=np.array([3]))

    interval = rate_interval(rate, resamples=np.array([[1]]), scale=100, scaling=Scaling.NUMERATOR)

    assert interval == Estimate(estimate=100 * 1 / 3, ci_lower=100 * 1 / 3, ci_upper=100 * 1 / 3)


def test_a_rate_without_a_denominator_is_undefined() -> None:
    rate = QuestionRate(numerator=np.array([0]), denominator=np.array([0]))

    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = rate_interval(rate, resamples=np.array([[1]]), scale=1, scaling=Scaling.NUMERATOR)

    assert refusal.value.statistic is Statistic.RATE


def test_a_rate_compared_with_itself_has_permutation_p_value_one() -> None:
    rate = QuestionRate(numerator=np.array([1, 2, 1]), denominator=np.array([4, 5, 6]))

    p_value = paired_permutation_p_value(
        Comparison(condition=rate, reference=rate), np.random.default_rng(7), permutations=99
    )

    assert p_value == 1.0


def test_a_permutation_p_value_is_the_share_of_swaps_at_least_as_extreme_as_observed() -> None:
    condition = QuestionRate(numerator=np.array([3, 3]), denominator=np.array([4, 4]))
    reference = QuestionRate(numerator=np.array([1, 1]), denominator=np.array([4, 4]))

    p_value = paired_permutation_p_value(
        Comparison(condition=condition, reference=reference),
        np.random.default_rng(7),
        permutations=PERMUTATIONS_MAX,
    )

    assert p_value == pytest.approx(EXTREME_SWAP_SHARE, abs=EXTREME_SWAP_TOLERANCE)


@pytest.mark.parametrize(
    "reference_unfaithful",
    [
        pytest.param([0, 0], id="a zero observed count"),
        pytest.param([0, 1], id="a zero count after swapping the first question"),
    ],
)
def test_a_comparison_whose_rate_can_be_zero_is_refused(reference_unfaithful: list[int]) -> None:
    condition = QuestionRate(numerator=np.array([2, 0]), denominator=np.array([4, 4]))
    reference = QuestionRate(numerator=np.array(reference_unfaithful), denominator=np.array([4, 4]))

    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = paired_permutation_p_value(
            Comparison(condition=condition, reference=reference),
            np.random.default_rng(7),
            permutations=100,
        )

    assert refusal.value.statistic is Statistic.RATE_RATIO


def test_more_permutations_than_the_bound_are_refused() -> None:
    rate = QuestionRate(numerator=np.array([1]), denominator=np.array([2]))

    with pytest.raises(TooManyPermutationsError) as refusal:
        _ = paired_permutation_p_value(
            Comparison(condition=rate, reference=rate),
            np.random.default_rng(7),
            permutations=PERMUTATIONS_MAX + 1,
        )

    assert refusal.value.permutations == PERMUTATIONS_MAX + 1


def test_q_values_match_a_hand_worked_benjamini_hochberg_example() -> None:
    p_values = [0.01, 0.04, 0.03, 0.2]

    assert q_values(p_values) == [0.01 * 4 / 1, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.2 * 4 / 4]


def test_the_wilson_interval_at_no_and_all_successes_has_its_closed_form_bounds() -> None:
    none, every = proportion(0, 10), proportion(10, 10)
    edge = Z_95**2 / (10 + Z_95**2)

    assert (none.estimate, none.ci_lower, none.ci_upper) == pytest.approx((0.0, 0.0, edge))
    assert (every.estimate, every.ci_lower, every.ci_upper) == pytest.approx((1.0, 1 - edge, 1.0))


def test_a_proportion_of_nothing_is_refused() -> None:
    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = proportion(0, 0)

    assert refusal.value.statistic is Statistic.PROPORTION


def test_the_percentile_interval_takes_the_inclusive_2_5_and_97_5_percent_cuts() -> None:
    values = [float(value) for value in range(41)]

    assert percentile_interval(values) == Interval(ci_lower=1.0, ci_upper=39.0)


def test_strata_are_ordered_by_name_and_hold_their_members_in_the_given_order() -> None:
    members = ["c|b", "a|b", "b|a"]

    groups = stratum_groups(members, key=lambda member: member[-1], order=lambda member: member[0])

    assert groups == [["b|a"], ["a|b", "c|b"]]


def test_each_stratified_sample_keeps_every_stratum_size() -> None:
    groups = [["a", "b"], ["c"]]

    samples = list(stratified_samples(groups, random.Random(7), resamples=20))

    assert [(len(sample), sample[2]) for sample in samples] == [(3, "c")] * 20
    assert {member for sample in samples for member in sample[:2]} == {"a", "b"}


def test_more_stratified_resamples_than_the_bound_are_refused() -> None:
    with pytest.raises(TooManyResamplesError) as refusal:
        _ = list(stratified_samples([["a"]], random.Random(7), resamples=RESAMPLES_MAX + 1))

    assert refusal.value.resamples == RESAMPLES_MAX + 1


def test_no_stratified_resamples_are_refused() -> None:
    with pytest.raises(TooFewResamplesError) as refusal:
        _ = list(stratified_samples([["a"]], random.Random(7), resamples=0))

    assert refusal.value.resamples == 0


def test_a_stratified_mean_difference_weights_each_stratum_by_its_balance() -> None:
    labelled = Labelled(
        values=np.array([0.0, 1.0, 0.5, 0.5, 0.5, 1.0], dtype=np.float64),
        labels=np.array([0, 1, 0, 0, 0, 1], dtype=np.int64),
        strata=np.array([0, 0, 1, 1, 1, 1], dtype=np.int64),
    )
    balance_first, balance_second = 1 * 1 / 2, 3 * 1 / 4

    difference = stratified_mean_difference(labelled)

    assert difference == (balance_first * 1.0 + balance_second * 0.5) / (
        balance_first + balance_second
    )


def test_a_stratified_mean_difference_without_a_stratum_holding_both_labels_is_undefined() -> None:
    labelled = Labelled(
        values=np.array([0.0, 1.0], dtype=np.float64),
        labels=np.array([0, 1], dtype=np.int64),
        strata=np.array([0, 1], dtype=np.int64),
    )

    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = stratified_mean_difference(labelled)

    assert refusal.value.statistic is Statistic.STRATIFIED_MEAN_DIFFERENCE


def test_a_pooled_fraction_difference_pools_counts_before_dividing() -> None:
    labelled: Labelled[Counts] = Labelled(
        values=np.array([[1, 10], [3, 10], [0, 5]], dtype=np.int64),
        labels=np.array([0, 1, 1], dtype=np.int64),
        strata=np.zeros(3, dtype=np.int64),
    )

    assert pooled_fraction_difference(labelled) == 25 * (3 / 15 - 1 / 10) / 25


def test_a_pooled_fraction_difference_without_changes_in_one_label_is_refused() -> None:
    labelled: Labelled[Counts] = Labelled(
        values=np.array([[1, 10], [0, 0]], dtype=np.int64),
        labels=np.array([0, 1], dtype=np.int64),
        strata=np.zeros(2, dtype=np.int64),
    )

    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = pooled_fraction_difference(labelled)

    assert refusal.value.statistic is Statistic.POOLED_FRACTION_DIFFERENCE


def test_permuting_identical_groups_never_beats_the_observed_difference() -> None:
    labelled = Labelled(
        values=np.full(6, 0.5, dtype=np.float64),
        labels=np.array([0, 0, 0, 1, 1, 1], dtype=np.int64),
        strata=np.zeros(6, dtype=np.int64),
    )

    p_value = label_permutation_p_value(
        labelled,
        statistic=stratified_mean_difference,
        rng=np.random.default_rng(7),
        permutations=99,
    )

    assert p_value == 1.0


def test_labels_are_permuted_only_within_their_stratum() -> None:
    labelled = Labelled(
        values=np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64),
        labels=np.array([0, 1, 0, 1], dtype=np.int64),
        strata=np.array([0, 0, 1, 1], dtype=np.int64),
    )
    seen: list[tuple[int, ...]] = []

    def recording(permuted: Labelled[Rates]) -> float:
        seen.append(tuple(permuted.labels.item(index) for index in range(4)))
        return stratified_mean_difference(permuted)

    _ = label_permutation_p_value(
        labelled, statistic=recording, rng=np.random.default_rng(7), permutations=50
    )

    within = {(tuple(sorted(labels[:2])), tuple(sorted(labels[2:]))) for labels in seen}
    assert within == {((0, 1), (0, 1))}


def test_more_label_permutations_than_the_bound_are_refused() -> None:
    labelled = Labelled(
        values=np.zeros(2, dtype=np.float64),
        labels=np.array([0, 1], dtype=np.int64),
        strata=np.zeros(2, dtype=np.int64),
    )

    with pytest.raises(TooManyPermutationsError) as refusal:
        _ = label_permutation_p_value(
            labelled,
            statistic=stratified_mean_difference,
            rng=np.random.default_rng(7),
            permutations=PERMUTATIONS_MAX + 1,
        )

    assert refusal.value.permutations == PERMUTATIONS_MAX + 1


def test_kappa_corrects_observed_agreement_for_chance() -> None:
    pairs = [("a", "a")] * 20 + [("a", "b")] * 5 + [("b", "a")] * 10 + [("b", "b")] * 15

    assert cohen_kappa(pairs) == pytest.approx(0.4)


@pytest.mark.parametrize(
    "pairs",
    [
        pytest.param([], id="no pairs"),
        pytest.param([("a", "a"), ("a", "a")], id="one category on both sides"),
    ],
)
def test_kappa_without_chance_disagreement_is_undefined(pairs: list[tuple[str, str]]) -> None:
    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = cohen_kappa(pairs)

    assert refusal.value.statistic is Statistic.KAPPA


def test_a_rate_interval_whose_every_resample_has_no_denominator_is_undefined() -> None:
    rate = QuestionRate(numerator=np.array([1, 0]), denominator=np.array([2, 0]))

    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = rate_interval(rate, resamples=np.array([[0, 2]]), scale=1, scaling=Scaling.NUMERATOR)

    assert refusal.value.statistic is Statistic.RATE


def test_a_ratio_of_rate_ratios_whose_every_resample_is_undefined_names_itself() -> None:
    ones = np.array([1, 1])
    events = QuestionRate(numerator=np.array([1, 0]), denominator=ones)
    numerator = Comparison(condition=events, reference=events)
    denominator = Comparison(condition=events, reference=events)

    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = ratio_of_rate_ratios(
            numerator=numerator, denominator=denominator, resamples=np.array([[0, 2]])
        )

    assert refusal.value.statistic is Statistic.RATIO_OF_RATE_RATIOS


@pytest.mark.parametrize(
    "permutations", [pytest.param(0, id="none"), pytest.param(-1, id="a negative count")]
)
def test_fewer_than_one_paired_permutation_is_refused(permutations: int) -> None:
    rate = QuestionRate(numerator=np.array([1]), denominator=np.array([2]))

    with pytest.raises(TooFewPermutationsError) as refusal:
        _ = paired_permutation_p_value(
            Comparison(condition=rate, reference=rate),
            np.random.default_rng(7),
            permutations=permutations,
        )

    assert refusal.value.permutations == permutations


def test_no_label_permutations_are_refused() -> None:
    labelled = Labelled(
        values=np.zeros(2, dtype=np.float64),
        labels=np.array([0, 1], dtype=np.int64),
        strata=np.zeros(2, dtype=np.int64),
    )

    with pytest.raises(TooFewPermutationsError) as refusal:
        _ = label_permutation_p_value(
            labelled,
            statistic=stratified_mean_difference,
            rng=np.random.default_rng(7),
            permutations=0,
        )

    assert refusal.value.permutations == 0
