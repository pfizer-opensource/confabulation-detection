from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

import numpy as np
from scipy.stats import false_discovery_control, fisher_exact, rankdata

from confabulation.dataset import AblatedStatement, Head, Outcome, PatternHitRates, QuestionId

FOLD_ENRICHMENT_RANKS_MIN: Final = 2


class ExposureBasis(StrEnum):
    ALL = "all"
    TEXT_CHANGING = "text_changing"


class Pattern(StrEnum):
    INDUCTION = "induction"
    DUPLICATE = "duplicate_token"
    PREVIOUS = "previous_token"


@dataclass(frozen=True, slots=True, kw_only=True)
class HeadCounts:
    flips: Counter[Head]
    exposures: Counter[Head]


@dataclass(frozen=True, slots=True, kw_only=True)
class HeadTest:
    head: Head
    flips: int
    exposures: int
    p_value: float
    q_value: float


def head_counts(
    statements: Sequence[AblatedStatement], heads: Sequence[Head], basis: ExposureBasis
) -> HeadCounts:
    flips: Counter[Head] = Counter()
    exposures: Counter[Head] = Counter()
    for statement in statements:
        flips.update(judged_flips(statement))
        match basis:
            case ExposureBasis.ALL:
                missing = set(statement.missing)
                exposures.update(head for head in heads if head not in missing)
            case ExposureBasis.TEXT_CHANGING:
                exposures.update(statement.changed)
            case _:
                assert_never(basis)
    return HeadCounts(flips=flips, exposures=exposures)


def informative(statement: AblatedStatement, head_count: int) -> bool:
    ablated = head_count - len(statement.missing)
    return 0 < len(statement.changed) < ablated


def judged_flips(statement: AblatedStatement) -> tuple[Head, ...]:
    if statement.flipped is None:
        raise UnjudgedAblationError(statement)
    return statement.flipped


class UnjudgedAblationError(Exception):
    def __init__(self, statement: AblatedStatement) -> None:
        subject = f"question {statement.question}: the {statement.verdict} statement's ablations"
        changed, missing = len(statement.changed), len(statement.missing)
        counts = f"{changed} heads changing its text and {missing} without a continuation"
        super().__init__(f"{subject} were never judged, with {counts}")
        self.question: QuestionId = statement.question
        self.verdict: Outcome = statement.verdict
        self.changed: tuple[Head, ...] = statement.changed
        self.missing: tuple[Head, ...] = statement.missing


def head_enrichment(counts: HeadCounts, heads: Sequence[Head]) -> list[HeadTest]:
    flips_total = sum(counts.flips.values())
    others_total = sum(counts.exposures.values()) - flips_total
    tested = sorted(
        (
            (_greater_p(counts, head, flips_total=flips_total, others_total=others_total), head)
            for head in heads
        ),
        key=lambda tested_head: tested_head[0],
    )
    q_values = false_discovery_control(np.array([p for p, _ in tested]), method="bh").astype(
        np.float64
    )
    return [
        HeadTest(
            head=head,
            flips=counts.flips[head],
            exposures=counts.exposures[head],
            p_value=p_value,
            q_value=q_values.item(rank),
        )
        for rank, (p_value, head) in enumerate(tested)
    ]


def _greater_p(counts: HeadCounts, head: Head, *, flips_total: int, others_total: int) -> float:
    flips = counts.flips[head]
    others = counts.exposures[head] - flips
    table = [[flips, others], [flips_total - flips, others_total - others]]
    return float(fisher_exact(table, alternative="greater").pvalue)


def two_sided_fisher_p(table: tuple[tuple[int, int], tuple[int, int]]) -> float:
    return float(fisher_exact(table, alternative="two-sided").pvalue)


def flip_share(statement: AblatedStatement) -> float:
    if len(statement.changed) == 0:
        raise UnchangedStatementError(statement.question)
    return len(judged_flips(statement)) / len(statement.changed)


class UnchangedStatementError(Exception):
    def __init__(self, question: QuestionId) -> None:
        super().__init__(f"question {question}: no ablation changed the statement's text")
        self.question: QuestionId = question


def p_value_ranks(tests: Sequence[HeadTest], heads: Sequence[Head]) -> dict[Head, float]:
    p_values = {test.head: test.p_value for test in tests}
    ranks = rankdata([p_values[head] for head in heads], method="average").astype(np.float64)
    return {head: ranks.item(position) for position, head in enumerate(heads)}


def fold_enrichment(ranks: Sequence[float]) -> float:
    count = len(ranks)
    assert FOLD_ENRICHMENT_RANKS_MIN <= count, f"{count} ranks"
    best = min(ranks)
    assert 0 < best, f"best rank {best}"
    return (sum(ranks) - best) / ((len(ranks) - 1) * best)


def clear_pattern(rates: PatternHitRates, *, minimum: float) -> Pattern | None:
    qualifying = [pattern for pattern, rate in pattern_rates(rates).items() if minimum <= rate]
    match qualifying:
        case []:
            return None
        case [pattern]:
            return pattern
        case _:
            raise TiedPatternError(rates.head, minimum)


def pattern_rates(rates: PatternHitRates) -> dict[Pattern, float]:
    return {
        Pattern.INDUCTION: rates.induction,
        Pattern.DUPLICATE: rates.duplicate_token,
        Pattern.PREVIOUS: rates.previous_token,
    }


class TiedPatternError(Exception):
    def __init__(self, head: Head, minimum: float) -> None:
        super().__init__(f"head {head}: more than one pattern reaches {minimum}%")
        self.head: Head = head
        self.minimum: float = minimum
