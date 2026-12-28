from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import reduce
from operator import add
from typing import Final, assert_never

import numpy as np

from confabulation.dataset import ConditionId, ModelId, QuestionId, Run, Subtype
from confabulation.detection import pipeline_counts, statement_counts, unfaithful_counts
from confabulation.statistics import (
    Comparison,
    Counts,
    QuestionRate,
    RateRatio,
    Scaling,
    bootstrap_resamples,
    q_values,
    rate_interval,
    rate_ratio,
    ratio_of_rate_ratios,
)
from confabulation.subtyping import Category, category_counts, subtype_distribution
from reproduce import latex
from reproduce.study import (
    ALL_SINGLE_RULES,
    BASELINE,
    BOOTSTRAP_MODELS,
    BOOTSTRAP_RESAMPLES,
    GENERIC,
    GENERIC_INJECTION,
    GENERIC_RECOMBINATION,
    GENERIC_UNWARRANTED_DEDUCTION,
    INDIVIDUAL_EFFECT_COMPARISONS,
    LLAMA,
    MITIGATIONS,
    MODEL_NAMES,
    OVERALL_FIGURE_CONDITIONS,
    PAIRED_BOOTSTRAP_SEED,
    PER_TYPE_FIGURE_CONDITIONS,
    QWEN,
    RATE_RATIO_COMPARISONS,
    SINGLE_RULE_COMPARISONS,
    SINGLE_RULES,
    SUBTYPE_COMPARISONS,
    TOTAL,
    Column,
    Row,
    Study,
    Table,
    comparison_saved,
    family_q_values,
    generator,
    interval_saved,
)

OVERALL_FIGURE: Final = "hallucination-mitigation-figure"
PER_TYPE_FIGURE: Final = "hallucination-mitigation-per-type-figure"
SINGLE_RULE_FIGURE: Final = "hallucination-mitigation-ablation-figure"
RATE_SCALE: Final = 1000
PER_SCALE: Final = f"per_{RATE_SCALE}"
RATIO_HEADERS: Final = ("Rate ratio (95% CI)", "p", "q")
CONTRAST_HEADERS: Final = ("Ratio (95% CI)", "p", "q")
BASELINE_HEADERS: Final = ("Rate ratio to baseline (95% CI)", "p", "q")
REFERENCE_CELLS: Final = ("Reference", "--", "--")
STACKED_SUBTYPES: Final = (
    Subtype.INJECTION,
    Subtype.IN_PASSAGE_RECOMBINATION,
    Subtype.CROSS_PASSAGE_RECOMBINATION,
)
FIGURE_CATEGORIES: Final = tuple(Category)
RULE_TARGETS: Final[Mapping[ConditionId, Category | None]] = {
    GENERIC: None,
    GENERIC_RECOMBINATION: Category.RECOMBINATION,
    GENERIC_INJECTION: Category.INJECTION,
    GENERIC_UNWARRANTED_DEDUCTION: None,
}


class Rate(StrEnum):
    UNFAITHFUL_PER_STATEMENT = "unfaithful_per_statement"
    STATEMENTS_PER_RESPONSE = "statements_per_response"


class Outline(StrEnum):
    TARGET = "target"
    NONE = "none"


class Design(StrEnum):
    ALL_STATEMENTS = "all_statements"
    EQUAL_RESPONSE_LENGTHS = "equal_response_lengths"


@dataclass(frozen=True, slots=True, kw_only=True)
class Compared:
    design: Design
    condition: ConditionId
    reference: ConditionId

    def key(self, model: ModelId) -> dict[Column, str]:
        return {
            Column.MODEL: model,
            Column.DESIGN: self.design,
            Column.CONDITION: self.condition,
            Column.REFERENCE: self.reference,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FamilyRow:
    condition: ConditionId
    reference: ConditionId
    ratio: RateRatio
    q_value: float


type Families = Mapping[tuple[ModelId, Rate], Sequence[FamilyRow]]


@dataclass(frozen=True, slots=True, kw_only=True)
class RateTest:
    compared: Compared
    category: Category
    comparison: Comparison
    ratio: RateRatio
    q_value: float

    def key(self, model: ModelId) -> dict[Column, str]:
        return {**self.compared.key(model), Column.CATEGORY: self.category}

    def saved(self) -> dict[str, float]:
        return {
            "condition_count": int(self.comparison.condition.numerator.sum()),
            "reference_count": int(self.comparison.reference.numerator.sum()),
            **comparison_saved(self.ratio, self.q_value),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ContrastTest:
    compared: Compared
    ratio: RateRatio
    q_value: float


@dataclass(frozen=True, slots=True, kw_only=True)
class SingleRuleTests:
    rates: Sequence[RateTest]
    contrasts: Sequence[ContrastTest]


@dataclass(frozen=True, slots=True, kw_only=True)
class SidePair:
    condition: ComparedSide
    reference: ComparedSide

    def rates(self, category: Category) -> Comparison:
        return Comparison(
            condition=self.condition.rate(category), reference=self.reference.rate(category)
        )

    def injection_to_recombination(self) -> Comparison:
        return Comparison(
            condition=self.condition.injection_to_recombination(),
            reference=self.reference.injection_to_recombination(),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ComparedSide:
    limits: Counts
    unfaithful: Mapping[Category, Counts]

    def rate(self, category: Category) -> QuestionRate:
        return QuestionRate(numerator=self.unfaithful[category], denominator=self.limits)

    def injection_to_recombination(self) -> QuestionRate:
        return QuestionRate(
            numerator=self.unfaithful[Category.INJECTION],
            denominator=self.unfaithful[Category.RECOMBINATION],
        )

    def equals(self, other: ComparedSide) -> bool:
        return np.array_equal(self.limits, other.limits) and all(
            np.array_equal(self.unfaithful[category], other.unfaithful[category])
            for category in Category
        )


POOLED_ALL: Final = Compared(
    design=Design.ALL_STATEMENTS, condition=ALL_SINGLE_RULES, reference=GENERIC
)
POOLED_EQUAL_LENGTHS: Final = Compared(
    design=Design.EQUAL_RESPONSE_LENGTHS, condition=ALL_SINGLE_RULES, reference=GENERIC
)
DEDUCTION_RULE_EQUAL_LENGTHS: Final = Compared(
    design=Design.EQUAL_RESPONSE_LENGTHS,
    condition=GENERIC_UNWARRANTED_DEDUCTION,
    reference=GENERIC,
)
PRINTED_SINGLE_RULE_RATES: Final = frozenset(
    {
        (LLAMA, POOLED_ALL, Category.INJECTION),
        (LLAMA, POOLED_ALL, Category.RECOMBINATION),
        (LLAMA, DEDUCTION_RULE_EQUAL_LENGTHS, Category.RECOMBINATION),
    }
)
PRINTED_SINGLE_RULE_CONTRASTS: Final = frozenset(
    {(LLAMA, POOLED_ALL), (LLAMA, POOLED_EQUAL_LENGTHS)}
)
SMALLEST_Q_PRINTED: Final = (QWEN,)


def tables(study: Study) -> list[Table]:
    single_rules = {model: single_rule_tests(study, model) for model in BOOTSTRAP_MODELS}
    families = {
        comparisons: {
            (model, rate): rate_ratio_family(study, model, rate, comparisons)
            for model in BOOTSTRAP_MODELS
            for rate in Rate
        }
        for comparisons in (RATE_RATIO_COMPARISONS, INDIVIDUAL_EFFECT_COMPARISONS)
    }
    return [
        rate_ratio_table("mitigation-rate-ratios", families[RATE_RATIO_COMPARISONS]),
        rate_ratio_table("individual-mitigation-effects", families[INDIVIDUAL_EFFECT_COMPARISONS]),
        responsiveness_table(study),
        *subtype_tables(study),
        overall_figure(study, families[RATE_RATIO_COMPARISONS]),
        per_type_figure(study),
        single_rule_figure(single_rules),
        pooled_single_rules_text(single_rules),
    ]


def rate_ratio_table(name: str, families: Families) -> Table:
    rows = tuple(
        Row(
            key={
                Column.MODEL: model,
                Column.RATE: rate,
                Column.CONDITION: row.condition,
                Column.REFERENCE: row.reference,
            },
            printed=dict(
                zip(RATIO_HEADERS, latex.ratio_cells(row.ratio, row.q_value), strict=True)
            ),
            saved=comparison_saved(row.ratio, row.q_value),
        )
        for (model, rate), family in families.items()
        for row in family
    )
    return Table(name=name, rows=rows)


def rate_ratio_family(
    study: Study, model: ModelId, rate: Rate, comparisons: Sequence[tuple[ConditionId, ConditionId]]
) -> list[FamilyRow]:
    ratios = [
        rate_ratio(
            Comparison(
                condition=question_rate(study.run(model, condition), study.order, rate),
                reference=question_rate(study.run(model, reference), study.order, rate),
            ),
            resamples=study.resamples[model],
        )
        for condition, reference in comparisons
    ]
    q_by_row = family_q_values(
        [reference for _, reference in comparisons], [ratio.p_value for ratio in ratios]
    )
    return [
        FamilyRow(condition=condition, reference=reference, ratio=ratio, q_value=q_value)
        for (condition, reference), ratio, q_value in zip(
            comparisons, ratios, q_by_row, strict=True
        )
    ]


def question_rate(run: Run, order: Sequence[QuestionId], rate: Rate) -> QuestionRate:
    statements = statement_counts(run.answers, order)
    match rate:
        case Rate.UNFAITHFUL_PER_STATEMENT:
            unfaithful = unfaithful_counts(run.answers, order, limits=statements)
            return QuestionRate(numerator=unfaithful, denominator=statements)
        case Rate.STATEMENTS_PER_RESPONSE:
            return QuestionRate(numerator=statements, denominator=np.ones_like(statements))
        case _:
            assert_never(rate)


def responsiveness_table(study: Study) -> Table:
    resamples = bootstrap_resamples(
        generator(PAIRED_BOOTSTRAP_SEED),
        questions=len(study.order),
        resamples=BOOTSTRAP_RESAMPLES,
    )
    comparisons = [
        {
            model: Comparison(
                condition=question_rate(
                    study.run(model, condition), study.order, Rate.UNFAITHFUL_PER_STATEMENT
                ),
                reference=question_rate(
                    study.run(model, BASELINE), study.order, Rate.UNFAITHFUL_PER_STATEMENT
                ),
            )
            for model in BOOTSTRAP_MODELS
        }
        for condition in MITIGATIONS
    ]
    between = [
        ratio_of_rate_ratios(
            numerator=by_model[LLAMA], denominator=by_model[QWEN], resamples=resamples
        )
        for by_model in comparisons
    ]
    q_by_row = q_values([ratio.p_value for ratio in between])
    return Table(
        name="mitigation-responsiveness-between-model",
        rows=tuple(
            responsiveness_row(
                condition,
                {
                    model: rate_ratio(comparison, resamples=resamples)
                    for model, comparison in by_model.items()
                },
                ratio,
                q_value,
            )
            for condition, by_model, ratio, q_value in zip(
                MITIGATIONS, comparisons, between, q_by_row, strict=True
            )
        ),
    )


def responsiveness_row(
    condition: ConditionId,
    within_model: Mapping[ModelId, RateRatio],
    between_models: RateRatio,
    q_value: float,
) -> Row:
    ratio_cell, p_cell, q_cell = latex.ratio_cells(between_models, q_value)
    llama, qwen = MODEL_NAMES[LLAMA], MODEL_NAMES[QWEN]
    return Row(
        key={Column.CONDITION: condition},
        printed={
            f"{llama} rate ratio (95% CI)": within_cell(within_model[LLAMA]),
            f"{qwen} rate ratio (95% CI)": within_cell(within_model[QWEN]),
            f"{llama}/{qwen} ratio (95% CI)": ratio_cell,
            "p": p_cell,
            "q": q_cell,
        },
        saved={
            **{
                f"{model}_{name}": value
                for model, ratio in within_model.items()
                for name, value in (
                    ("ratio", ratio.ratio),
                    ("ci_lower", ratio.ci_lower),
                    ("ci_upper", ratio.ci_upper),
                )
            },
            **comparison_saved(between_models, q_value),
        },
    )


def within_cell(ratio: RateRatio) -> str:
    return latex.estimate(ratio.ratio, ci_lower=ratio.ci_lower, ci_upper=ratio.ci_upper)


def subtype_tables(study: Study) -> list[Table]:
    sides = {
        model: {
            compared: side_pair(study, model, compared)
            for compared in all_compared(SUBTYPE_COMPARISONS)
        }
        for model in BOOTSTRAP_MODELS
    }
    rate_tests = {
        model: subtype_rate_tests(sides[model], study.resamples[model])
        for model in BOOTSTRAP_MODELS
    }
    contrast_tests = {
        model: subtype_contrast_tests(sides[model], study.resamples[model])
        for model in BOOTSTRAP_MODELS
    }
    rate_tests_by = {
        model: {(test.compared, test.category): test for test in tests}
        for model, tests in rate_tests.items()
    }
    return [
        Table(
            name="mitigation-subtype-baseline",
            rows=tuple(
                baseline_row(study, model, condition, category, rate_tests_by[model])
                for model in BOOTSTRAP_MODELS
                for condition in (BASELINE, *MITIGATIONS)
                for category in Category
            ),
        ),
        Table(
            name="mitigation-subtype-rates-not-printed",
            rows=tuple(
                Row(key=test.key(model), printed={}, saved=test.saved())
                for model, tests in rate_tests.items()
                for test in tests
                if not printed_against_baseline(test.compared)
            ),
        ),
        *contrast_tables(contrast_tests),
    ]


def contrast_tables(contrast_tests: Mapping[ModelId, Sequence[ContrastTest]]) -> list[Table]:
    return [
        Table(
            name="mitigation-subtype-ratios",
            rows=tuple(
                Row(
                    key=test.compared.key(model),
                    printed=dict(
                        zip(
                            CONTRAST_HEADERS,
                            latex.ratio_cells(test.ratio, test.q_value),
                            strict=True,
                        )
                    ),
                    saved=comparison_saved(test.ratio, test.q_value),
                )
                for model, tests in contrast_tests.items()
                for test in tests
                if test.compared.reference == BASELINE
            ),
        ),
        Table(
            name="mitigation-subtype-contrasts-not-printed",
            rows=tuple(
                Row(
                    key=test.compared.key(model),
                    printed={},
                    saved=comparison_saved(test.ratio, test.q_value),
                )
                for model, tests in contrast_tests.items()
                for test in tests
                if test.compared.reference != BASELINE
            ),
        ),
    ]


def printed_against_baseline(compared: Compared) -> bool:
    return compared.design is Design.ALL_STATEMENTS and compared.reference == BASELINE


def subtype_rate_tests(sides: Mapping[Compared, SidePair], resamples: Counts) -> list[RateTest]:
    comparisons = [
        (compared, category, pair.rates(category))
        for compared, pair in sides.items()
        for category in Category
    ]
    ratios = [rate_ratio(comparison, resamples=resamples) for _, _, comparison in comparisons]
    q_by_row = family_q_values(
        [compared.reference for compared, _, _ in comparisons], [ratio.p_value for ratio in ratios]
    )
    return [
        RateTest(
            compared=compared,
            category=category,
            comparison=comparison,
            ratio=ratio,
            q_value=q_value,
        )
        for (compared, category, comparison), ratio, q_value in zip(
            comparisons, ratios, q_by_row, strict=True
        )
    ]


def subtype_contrast_tests(
    sides: Mapping[Compared, SidePair], resamples: Counts
) -> list[ContrastTest]:
    ratios = [
        rate_ratio(pair.injection_to_recombination(), resamples=resamples)
        for pair in sides.values()
    ]
    q_by_row = family_q_values(
        [compared.reference for compared in sides], [ratio.p_value for ratio in ratios]
    )
    return [
        ContrastTest(compared=compared, ratio=ratio, q_value=q_value)
        for compared, ratio, q_value in zip(sides, ratios, q_by_row, strict=True)
    ]


def all_compared(comparisons: Sequence[tuple[ConditionId, ConditionId]]) -> list[Compared]:
    return [
        Compared(design=design, condition=condition, reference=reference)
        for design in Design
        for condition, reference in comparisons
    ]


def side_pair(study: Study, model: ModelId, compared: Compared) -> SidePair:
    condition = study.run(model, compared.condition)
    reference = study.run(model, compared.reference)
    condition_statements = statement_counts(condition.answers, study.order)
    reference_statements = statement_counts(reference.answers, study.order)
    match compared.design:
        case Design.ALL_STATEMENTS:
            limits = (condition_statements, reference_statements)
        case Design.EQUAL_RESPONSE_LENGTHS:
            shorter = np.minimum(condition_statements, reference_statements).astype(np.int64)
            limits = (shorter, shorter)
        case _:
            assert_never(compared.design)
    condition_side, reference_side = (
        compared_side(run, study.order, limit)
        for run, limit in zip((condition, reference), limits, strict=True)
    )
    return SidePair(condition=condition_side, reference=reference_side)


def compared_side(run: Run, order: Sequence[QuestionId], limits: Counts) -> ComparedSide:
    return ComparedSide(
        limits=limits,
        unfaithful={
            category: category_counts(run.answers, order, limits=limits, category=category)
            for category in Category
        },
    )


def baseline_row(
    study: Study,
    model: ModelId,
    condition: ConditionId,
    category: Category,
    tests: Mapping[tuple[Compared, Category], RateTest],
) -> Row:
    run = study.run(model, condition)
    statements = statement_counts(run.answers, study.order)
    unfaithful = category_counts(run.answers, study.order, limits=statements, category=category)
    interval = rate_interval(
        QuestionRate(numerator=unfaithful, denominator=statements),
        resamples=study.resamples[model],
        scale=RATE_SCALE,
        scaling=Scaling.NUMERATOR,
    )
    generated = latex.thousands(int(statements.sum()))
    printed = {
        "Count": str(int(unfaithful.sum())),
        "Generated statements": generated,
        f"Rate per {RATE_SCALE:,} (95% CI)": (
            f"{interval.estimate:.1f} ({interval.ci_lower:.1f}--{interval.ci_upper:.1f})"
        ),
    }
    saved = {
        f"rate_{PER_SCALE}": interval.estimate,
        "rate_ci_lower": interval.ci_lower,
        "rate_ci_upper": interval.ci_upper,
    }
    key: dict[Column, str] = {
        Column.MODEL: model,
        Column.CONDITION: condition,
        Column.CATEGORY: category,
    }
    if condition == BASELINE:
        return Row(
            key=key,
            printed={**printed, **dict(zip(BASELINE_HEADERS, REFERENCE_CELLS, strict=True))},
            saved=saved,
        )
    against_baseline = Compared(
        design=Design.ALL_STATEMENTS, condition=condition, reference=BASELINE
    )
    test = tests[against_baseline, category]
    cells = latex.ratio_cells(test.ratio, test.q_value)
    return Row(
        key=key,
        printed={**printed, **dict(zip(BASELINE_HEADERS, cells, strict=True))},
        saved={**saved, **test.saved()},
    )


def overall_figure(study: Study, families: Families) -> Table:
    rows: list[Row] = []
    for model in BOOTSTRAP_MODELS:
        for condition in OVERALL_FIGURE_CONDITIONS:
            rate = question_rate(
                study.run(model, condition), study.order, Rate.UNFAITHFUL_PER_STATEMENT
            )
            interval = rate_interval(
                rate,
                resamples=study.resamples[model],
                scale=RATE_SCALE,
                scaling=Scaling.QUOTIENT,
            )
            rows.append(
                Row(
                    key={Column.MODEL: model, Column.CONDITION: condition},
                    printed={"value": f"{interval.estimate:.1f}"},
                    saved=interval_saved(interval),
                )
            )
        rows.extend(
            Row(
                key={
                    Column.MODEL: model,
                    Column.CONDITION: row.condition,
                    Column.REFERENCE: row.reference,
                },
                printed={"stars": latex.significance_stars(row.q_value)},
                saved={"q_value": row.q_value},
            )
            for row in families[model, Rate.UNFAITHFUL_PER_STATEMENT]
            if row.reference in (BASELINE, GENERIC)
        )
    return Table(name=OVERALL_FIGURE, rows=tuple(rows))


def per_type_figure(study: Study) -> Table:
    rows: list[Row] = []
    for model in BOOTSTRAP_MODELS:
        for condition in PER_TYPE_FIGURE_CONDITIONS:
            answers = study.run(model, condition).answers
            distribution = subtype_distribution(answers)
            statements = pipeline_counts(answers).statements
            per_scale = {
                subtype: RATE_SCALE * distribution[subtype] / statements
                for subtype in STACKED_SUBTYPES
            }
            rows.extend(
                Row(
                    key={Column.MODEL: model, Column.CONDITION: condition, Column.SUBTYPE: subtype},
                    printed={"value": f"{rate:.1f}"},
                    saved={
                        PER_SCALE: rate,
                        "count": distribution[subtype],
                        "statements": statements,
                    },
                )
                for subtype, rate in per_scale.items()
            )
            total = sum_left_to_right(per_scale.values())
            rows.append(
                Row(
                    key={Column.MODEL: model, Column.CONDITION: condition, Column.SUBTYPE: TOTAL},
                    printed={"value": f"{total:.1f}"},
                    saved={PER_SCALE: total},
                )
            )
    return Table(name=PER_TYPE_FIGURE, rows=tuple(rows))


def sum_left_to_right(values: Iterable[float]) -> float:
    return reduce(add, values, 0.0)


def single_rule_figure(single_rules: Mapping[ModelId, SingleRuleTests]) -> Table:
    return Table(
        name=SINGLE_RULE_FIGURE,
        rows=tuple(
            Row(
                key={
                    Column.MODEL: model,
                    Column.CONDITION: test.compared.condition,
                    Column.CATEGORY: test.category,
                },
                printed={
                    "stars": latex.significance_stars(test.q_value),
                    "outline": (
                        Outline.TARGET
                        if RULE_TARGETS[test.compared.condition] is test.category
                        else Outline.NONE
                    ),
                },
                saved={
                    "ratio": test.ratio.ratio,
                    "ci_lower": test.ratio.ci_lower,
                    "ci_upper": test.ratio.ci_upper,
                    "q_value": test.q_value,
                },
            )
            for model, tests in single_rules.items()
            for test in tests.rates
            if printed_against_baseline(test.compared) and test.compared.condition in RULE_TARGETS
        ),
    )


def pooled_single_rules_text(single_rules: Mapping[ModelId, SingleRuleTests]) -> Table:
    rows: list[Row] = []
    for model, tests in single_rules.items():
        rows.extend(
            Row(
                key=test.key(model),
                printed=in_text_cells(test.ratio, test.q_value),
                saved=test.saved(),
            )
            for test in tests.rates
            if (model, test.compared, test.category) in PRINTED_SINGLE_RULE_RATES
        )
        rows.extend(
            Row(
                key=test.compared.key(model),
                printed=in_text_cells(test.ratio, test.q_value),
                saved=comparison_saved(test.ratio, test.q_value),
            )
            for test in tests.contrasts
            if (model, test.compared) in PRINTED_SINGLE_RULE_CONTRASTS
        )
        if model in SMALLEST_Q_PRINTED:
            smallest = min(
                test.q_value
                for test in (*tests.rates, *tests.contrasts)
                if test.compared.reference == GENERIC and test.compared.condition in SINGLE_RULES
            )
            rows.append(
                Row(
                    key={
                        Column.MODEL: model,
                        Column.REFERENCE: GENERIC,
                        Column.SMALLEST: "q, single rules",
                    },
                    printed={"q": latex.probability(smallest)},
                    saved={"q_value": smallest},
                )
            )
    return Table(name="pooled-single-rules-in-text", rows=tuple(rows))


def single_rule_tests(study: Study, model: ModelId) -> SingleRuleTests:
    sides = {
        compared: (
            all_single_rules_pair(study, model, compared)
            if compared.condition == ALL_SINGLE_RULES
            else side_pair(study, model, compared)
        )
        for compared in all_compared(SINGLE_RULE_COMPARISONS)
    }
    resamples = study.resamples[model]
    return SingleRuleTests(
        rates=subtype_rate_tests(sides, resamples),
        contrasts=subtype_contrast_tests(sides, resamples),
    )


def in_text_cells(ratio: RateRatio, q_value: float) -> dict[str, str]:
    return {**latex.ratio_in_text(ratio), "q": latex.probability(q_value)}


def all_single_rules_pair(study: Study, model: ModelId, compared: Compared) -> SidePair:
    pairs = [
        side_pair(
            study,
            model,
            Compared(design=compared.design, condition=rule, reference=compared.reference),
        )
        for rule in SINGLE_RULES
    ]
    match compared.design:
        case Design.ALL_STATEMENTS:
            reference = pairs[0].reference
            assert all(pair.reference.equals(reference) for pair in pairs), (
                f"{model} {compared.reference}: single rules see different reference counts"
            )
        case Design.EQUAL_RESPONSE_LENGTHS:
            reference = summed_side([pair.reference for pair in pairs])
        case _:
            assert_never(compared.design)
    return SidePair(condition=summed_side([pair.condition for pair in pairs]), reference=reference)


def summed_side(sides: Sequence[ComparedSide]) -> ComparedSide:
    return ComparedSide(
        limits=np.sum([side.limits for side in sides], axis=0, dtype=np.int64),
        unfaithful={
            category: np.sum([side.unfaithful[category] for side in sides], axis=0, dtype=np.int64)
            for category in Category
        },
    )
