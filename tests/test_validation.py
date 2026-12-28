from collections.abc import Callable

import pytest

from confabulation.dataset import Label, Outcome, Review
from confabulation.statistics import UndefinedStatisticError
from confabulation.validation import (
    Confusion,
    EvaluabilityTable,
    chance_agreement,
    evaluability_table,
    judge_confusion,
    pooled,
    weighted_judge_confusion,
    weighted_unfaithful_share,
)

F, U, N = Label.FAITHFUL, Label.UNFAITHFUL, Label.NOT_EVALUABLE
REVIEW_JSON: dict[str, object] = {
    "task": "a",
    "sample": "five_passage",
    "model": "llama_3_1_8b",
    "question": 0,
    "judge": "unfaithful",
    "evaluable": True,
    "ratings": ["faithful", "faithful"],
    "design_cell": "faithful|cell",
    "inclusion_probability": 0.5,
}
EMPTY: Confusion[int] = Confusion(
    true_positive=0, true_negative=0, false_positive=0, false_negative=0
)


def review(task: str, ratings: tuple[Label, Label], **fields: object) -> Review:
    return Review.model_validate({**REVIEW_JSON, "task": task, "ratings": ratings, **fields})


def weighted_reviews() -> list[Review]:
    return [
        review("a", (U, U), judge=Outcome.UNFAITHFUL, inclusion_probability=0.5),
        review("b", (U, U), judge=Outcome.FAITHFUL, inclusion_probability=0.25),
        review("c", (F, F), judge=Outcome.FAITHFUL, inclusion_probability=1.0),
    ]


def test_chance_agreement_uses_the_pooled_label_frequencies() -> None:
    reviews = [review("a", (U, U)), review("b", (F, F)), review("c", (U, F)), review("d", (F, F))]

    observed = chance_agreement(reviews)

    assert observed.chance == 0.375**2 + 0.625**2
    assert observed.scott_pi == (3 / 4 - observed.chance) / (1 - observed.chance)


@pytest.mark.parametrize(
    ("reviews", "statistic"),
    [
        pytest.param([review("a", (F, F))], "Scott's pi", id="single label"),
        pytest.param([], "chance agreement", id="no reviews"),
    ],
)
def test_chance_agreement_without_two_labels_in_use_is_refused(
    reviews: list[Review], statistic: str
) -> None:
    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = chance_agreement(reviews)

    assert refusal.value.statistic == statistic


def test_the_judge_is_compared_only_where_both_reviewers_gave_one_binary_label() -> None:
    reviews = [
        review("a", (U, U), judge=Outcome.UNFAITHFUL),
        review("b", (F, F), judge=Outcome.UNFAITHFUL),
        review("c", (U, U), judge=Outcome.FAITHFUL),
        review("d", (U, F), judge=Outcome.UNFAITHFUL),
        review("e", (N, N), judge=Outcome.UNFAITHFUL),
        review("f", (F, F), judge=None, evaluable=False),
    ]

    assert judge_confusion(reviews) == Confusion(
        true_positive=1, true_negative=0, false_positive=1, false_negative=1
    )


def test_weights_are_the_inverse_inclusion_probabilities() -> None:
    assert weighted_judge_confusion(weighted_reviews()) == Confusion(
        true_positive=2.0, true_negative=1.0, false_positive=0.0, false_negative=4.0
    )


def test_the_weighted_unfaithful_share_weighs_each_binary_reference() -> None:
    assert weighted_unfaithful_share(weighted_reviews()) == 6 / 7


def test_a_weighted_unfaithful_share_without_a_binary_reference_is_refused() -> None:
    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = weighted_unfaithful_share([review("a", (N, N)), review("b", (U, F))])

    assert refusal.value.statistic == "weighted unfaithful share"


def test_the_rates_divide_by_the_cells_they_name() -> None:
    confusion = Confusion(true_positive=3, true_negative=4, false_positive=1, false_negative=2)

    rates = (
        confusion.sensitivity(),
        confusion.specificity(),
        confusion.false_positive_rate(),
        confusion.false_negative_rate(),
        confusion.accuracy(),
    )

    assert rates == (3 / 5, 4 / 5, 1 / 5, 2 / 5, 7 / 10)


@pytest.mark.parametrize(
    ("rate", "statistic"),
    [
        pytest.param(Confusion[int].sensitivity, "sensitivity", id="sensitivity"),
        pytest.param(Confusion[int].specificity, "specificity", id="specificity"),
        pytest.param(
            Confusion[int].false_positive_rate, "false positive rate", id="false positive"
        ),
        pytest.param(
            Confusion[int].false_negative_rate, "false negative rate", id="false negative"
        ),
        pytest.param(Confusion[int].accuracy, "accuracy", id="accuracy"),
    ],
)
def test_a_rate_over_empty_cells_is_refused(
    rate: Callable[[Confusion[int]], float], statistic: str
) -> None:
    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = rate(EMPTY)

    assert refusal.value.statistic == statistic


def test_pooling_adds_each_cell() -> None:
    first = Confusion(true_positive=1, true_negative=2, false_positive=3, false_negative=4)
    second = Confusion(true_positive=10, true_negative=20, false_positive=30, false_negative=40)

    assert pooled([first, second]) == Confusion(
        true_positive=11, true_negative=22, false_positive=33, false_negative=44
    )


def test_the_evaluability_table_counts_concordant_reviews_only() -> None:
    reviews = [
        review("a", (N, N), evaluable=False),
        review("b", (F, F), evaluable=True),
        review("c", (N, N), evaluable=True),
        review("d", (N, F), evaluable=False),
    ]

    assert evaluability_table(reviews) == EvaluabilityTable(
        rejected_not_evaluable=1,
        rejected_evaluable=0,
        accepted_not_evaluable=1,
        accepted_evaluable=1,
    )


def test_kappa_matches_a_hand_worked_two_by_two_table() -> None:
    table = EvaluabilityTable(
        rejected_not_evaluable=20,
        rejected_evaluable=0,
        accepted_not_evaluable=3,
        accepted_evaluable=140,
    )
    observed, rejected, not_evaluable = 160 / 163, 20 / 163, 23 / 163
    expected = rejected * not_evaluable + (1 - rejected) * (1 - not_evaluable)

    assert table.kappa() == (observed - expected) / (1 - expected)


@pytest.mark.parametrize(
    "table",
    [
        pytest.param(
            EvaluabilityTable(
                rejected_not_evaluable=0,
                rejected_evaluable=0,
                accepted_not_evaluable=0,
                accepted_evaluable=0,
            ),
            id="empty",
        ),
        pytest.param(
            EvaluabilityTable(
                rejected_not_evaluable=5,
                rejected_evaluable=0,
                accepted_not_evaluable=0,
                accepted_evaluable=0,
            ),
            id="one cell, chance agreement is certain",
        ),
    ],
)
def test_kappa_without_room_above_chance_is_refused(table: EvaluabilityTable) -> None:
    with pytest.raises(UndefinedStatisticError) as refusal:
        _ = table.kappa()

    assert refusal.value.statistic == "kappa"
