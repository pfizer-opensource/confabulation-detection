from math import comb

import pytest

from confabulation.ablation import (
    ExposureBasis,
    HeadTest,
    Pattern,
    TiedPatternError,
    UnchangedStatementError,
    UnjudgedAblationError,
    clear_pattern,
    flip_share,
    head_counts,
    head_enrichment,
    informative,
    two_sided_fisher_p,
)
from confabulation.dataset import (
    AblatedStatement,
    Head,
    Outcome,
    PatternHitRates,
    QuestionId,
    Subtype,
)

HEADS: tuple[Head, ...] = ((0, 0), (0, 1), (1, 0), (1, 1))


def statement(
    *,
    changed: tuple[Head, ...],
    flipped: tuple[Head, ...] | None,
    missing: tuple[Head, ...] = (),
) -> AblatedStatement:
    return AblatedStatement(
        question=QuestionId(7),
        verdict=Outcome.UNFAITHFUL,
        subtype=Subtype.INJECTION,
        missing=missing,
        changed=changed,
        flipped=flipped,
    )


def test_all_ablations_expose_every_head_with_a_continuation() -> None:
    statements = [statement(changed=((0, 0),), flipped=((0, 0),), missing=((1, 1),))]

    counts = head_counts(statements, HEADS, ExposureBasis.ALL)

    assert counts.exposures == {(0, 0): 1, (0, 1): 1, (1, 0): 1}
    assert counts.flips == {(0, 0): 1}


def test_text_changing_ablations_expose_only_the_heads_that_changed_the_text() -> None:
    statements = [
        statement(changed=((0, 0), (1, 0)), flipped=((0, 0),)),
        statement(changed=((1, 0),), flipped=()),
    ]

    counts = head_counts(statements, HEADS, ExposureBasis.TEXT_CHANGING)

    assert counts.exposures == {(0, 0): 1, (1, 0): 2}


def test_a_statement_never_judged_is_refused_with_what_its_ablations_show() -> None:
    with pytest.raises(UnjudgedAblationError) as refusal:
        _ = head_counts(
            [statement(changed=HEADS[:3], flipped=None, missing=HEADS[3:])],
            HEADS,
            ExposureBasis.ALL,
        )

    assert (refusal.value.question, refusal.value.verdict) == (7, Outcome.UNFAITHFUL)
    assert (refusal.value.changed, refusal.value.missing) == (HEADS[:3], HEADS[3:])


@pytest.mark.parametrize(
    ("changed", "missing", "expected"),
    [
        pytest.param(((0, 0),), (), True, id="some heads changed the text"),
        pytest.param((), (), False, id="no head changed the text"),
        pytest.param(HEADS, (), False, id="every head changed the text"),
        pytest.param(((0, 0), (0, 1), (1, 0)), ((1, 1),), False, id="every ablated head"),
    ],
)
def test_a_statement_is_informative_when_some_but_not_all_ablated_heads_change_it(
    changed: tuple[Head, ...], missing: tuple[Head, ...], *, expected: bool
) -> None:
    ablated = statement(changed=changed, flipped=(), missing=missing)

    assert informative(ablated, len(HEADS)) is expected


def test_the_head_that_carries_every_flip_is_tested_first_with_its_exact_p_and_q() -> None:
    statements = [statement(changed=HEADS, flipped=((1, 0),)) for _ in range(6)]

    tests = head_enrichment(head_counts(statements, HEADS, ExposureBasis.ALL), HEADS)

    p_value = 1 / comb(24, 6)
    assert tests[0] == HeadTest(
        head=(1, 0), flips=6, exposures=6, p_value=p_value, q_value=4 * p_value
    )


def test_every_head_is_tested_once() -> None:
    statements = [statement(changed=HEADS, flipped=((1, 0),)) for _ in range(6)]

    tests = head_enrichment(head_counts(statements, HEADS, ExposureBasis.ALL), HEADS)

    assert sorted(test.head for test in tests) == sorted(HEADS)


def test_a_balanced_table_has_a_two_sided_p_of_one() -> None:
    assert two_sided_fisher_p(((1, 1), (1, 1))) == 1.0


def test_a_flip_share_divides_flips_by_text_changes() -> None:
    assert flip_share(statement(changed=((0, 0), (0, 1)), flipped=((0, 1),))) == 0.5


def test_a_flip_share_without_text_changes_is_refused() -> None:
    with pytest.raises(UnchangedStatementError) as refusal:
        _ = flip_share(statement(changed=(), flipped=()))

    assert refusal.value.question == 7


def hit_rates(*, induction: float, duplicate_token: float) -> PatternHitRates:
    return PatternHitRates(
        head=(0, 0), induction=induction, duplicate_token=duplicate_token, previous_token=0.0
    )


@pytest.mark.parametrize(
    ("rates", "pattern"),
    [
        pytest.param(
            hit_rates(induction=50.0, duplicate_token=0.0),
            Pattern.INDUCTION,
            id="a rate at the minimum",
        ),
        pytest.param(
            hit_rates(induction=49.9, duplicate_token=0.0), None, id="a rate just below the minimum"
        ),
        pytest.param(
            hit_rates(induction=20.9, duplicate_token=49.6), None, id="two rates below 50"
        ),
    ],
)
def test_a_pattern_is_clear_at_the_minimum_and_not_below(
    rates: PatternHitRates, pattern: Pattern | None
) -> None:
    assert clear_pattern(rates, minimum=50.0) is pattern


def test_two_patterns_tied_at_the_minimum_are_refused() -> None:
    with pytest.raises(TiedPatternError) as refusal:
        _ = clear_pattern(hit_rates(induction=50.0, duplicate_token=50.0), minimum=50.0)

    assert (refusal.value.head, refusal.value.minimum) == ((0, 0), 50.0)
