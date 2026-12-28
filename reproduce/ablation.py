from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np

from confabulation.ablation import (
    ExposureBasis,
    HeadTest,
    Pattern,
    clear_pattern,
    flip_share,
    fold_enrichment,
    head_counts,
    head_enrichment,
    informative,
    judged_flips,
    p_value_ranks,
    pattern_rates,
    two_sided_fisher_p,
)
from confabulation.dataset import (
    AblatedStatement,
    Ablation,
    Head,
    ModelId,
    Outcome,
    PatternHitRates,
    Subtype,
)
from confabulation.statistics import (
    Counts,
    Labelled,
    Labels,
    Rates,
    label_permutation_p_value,
    pooled_fraction_difference,
    q_values,
    stratified_mean_difference,
)
from confabulation.subtyping import Category, category_of
from reproduce import latex
from reproduce.study import (
    ABLATION_MODELS,
    ABLATION_PERMUTATIONS,
    ABLATION_SEED,
    CLEAR_PATTERN_MIN,
    FOLD_ENRICHMENT_DISPLAY_MIN,
    LLAMA,
    MODEL_NAMES,
    PATTERN_HEADS_PER_SUBTYPE,
    QWEN,
    Column,
    Pooled,
    Row,
    Study,
    Table,
    generator,
    sentence,
)

HEAD_ABLATION_FIGURE: Final = "head-ablation-figure"
SUBTYPE_RANK_FIGURE: Final = "subtype-rank-enrichment-figure"
ENRICHMENT_SCALE_SPAN_MIN: Final = 1.0
PATTERN_NAMES: Final = {
    Pattern.INDUCTION: "Induction",
    Pattern.DUPLICATE: "Duplicate",
    Pattern.PREVIOUS: "Previous",
}
RANKED_SUBTYPES: Final = (
    Subtype.INJECTION,
    Subtype.CROSS_PASSAGE_RECOMBINATION,
    Subtype.IN_PASSAGE_RECOMBINATION,
)
SUMMARY_HEADERS: Final = (
    "Faithfulness changes",
    "Ablations",
    "Pooled outcome rate",
    "Significant heads",
    "Minimum q",
)
CONDITIONAL_HEADERS: Final = (
    "Statements",
    "Corrected / text-changing",
    "Fraction",
    "Permutation p",
    "FDR q",
)
CATEGORY_LABELS: Final = {Category.INJECTION: 0, Category.RECOMBINATION: 1}
CLEAR_COLUMNS: Final = ("clear", "unclear")
SINGULAR: Final = 1
COLOR_SCALE: Final = "colour"
CHANGE_SHARE_DIGITS: Final = 1
SUMMARY_RATE_DIGITS: Final = 2
DIRECTION_DIGITS: Final = 1
DIRECTION_TEXT_DIGITS: Final = 0
FRACTION_DIGITS: Final = 2
CORRECTION_RATE_DIGITS: Final = 2
INTRODUCTION_RATE_DIGITS: Final = 1
CLEAR_SHARE_DIGITS: Final = 0


class Effect(StrEnum):
    CORRECTION = "correction"
    INTRODUCTION = "introduction"


VERDICT_BEFORE: Final = {
    Effect.CORRECTION: Outcome.UNFAITHFUL,
    Effect.INTRODUCTION: Outcome.FAITHFUL,
}
EFFECT_LABELS: Final = {Effect.CORRECTION: 0, Effect.INTRODUCTION: 1}

type Pools = Mapping[tuple[ModelId, Effect], list[AblatedStatement]]
type Enrichments = Mapping[tuple[ModelId, Effect, ExposureBasis], Enrichment]
type SubtypeEnrichments = Mapping[tuple[ModelId, Subtype], Enrichment]
type Categorized = tuple[AblatedStatement, Category]
type Scope = ModelId | Pooled


@dataclass(frozen=True, slots=True, kw_only=True)
class Enrichment:
    tests: tuple[HeadTest, ...]

    @property
    def flips(self) -> int:
        return sum(test.flips for test in self.tests)

    @property
    def exposures(self) -> int:
        return sum(test.exposures for test in self.tests)

    @property
    def rate(self) -> float:
        return self.flips / self.exposures

    @property
    def significant(self) -> int:
        return sum(latex.significant(test.q_value) for test in self.tests)

    @property
    def minimum_q(self) -> float:
        return min(test.q_value for test in self.tests)


@dataclass(frozen=True, slots=True, kw_only=True)
class HeadProfile:
    head: Head
    tests: Mapping[Subtype, HeadTest]
    ranks: Mapping[Subtype, float]

    @property
    def label(self) -> str:
        return f"[({latex.head_text(self.head, separator=', ')})]"

    @property
    def fold_enrichment(self) -> float:
        return fold_enrichment(list(self.ranks.values()))

    @property
    def best(self) -> tuple[Subtype, ...]:
        lowest = min(self.ranks.values())
        return tuple(subtype for subtype, rank in self.ranks.items() if rank == lowest)


@dataclass(frozen=True, slots=True, kw_only=True)
class Direction:
    faithful_statements: int
    unfaithful_statements: int
    mean_introduction: float
    median_introduction: float
    mean_correction: float
    difference: float
    p_value: float


@dataclass(frozen=True, slots=True, kw_only=True)
class SubtypeContrast:
    statements: Mapping[ModelId, Sequence[Categorized]]
    differences: Mapping[Scope, float]
    p_values: Mapping[Scope, float]
    q_values: Mapping[Scope, float]


@dataclass(frozen=True, slots=True, kw_only=True)
class PooledCorrection:
    statements: int
    corrected: int
    changed: int

    @property
    def fraction(self) -> float:
        return self.corrected / self.changed


@dataclass(frozen=True, slots=True, kw_only=True)
class SelectedPattern:
    model: ModelId
    subtype: Subtype
    rank: int
    profile: HeadProfile
    rates: PatternHitRates

    def clear_pattern(self) -> Pattern | None:
        return clear_pattern(self.rates, minimum=CLEAR_PATTERN_MIN)


def tables(study: Study) -> list[Table]:
    pools: Pools = {
        (model, effect): [
            statement
            for statement in study.ablations[model].statements
            if statement.verdict is VERDICT_BEFORE[effect]
            and informative(statement, study.ablations[model].shape.head_count)
        ]
        for model in ABLATION_MODELS
        for effect in Effect
    }
    enrichments: Enrichments = {
        (model, effect, basis): enrichment(study.ablations[model], pool, basis)
        for (model, effect), pool in pools.items()
        for basis in ExposureBasis
    }
    contrast = subtype_contrast(pools)
    directions = {model: direction_contrast(model, pools) for model in ABLATION_MODELS}
    by_subtype: SubtypeEnrichments = {
        (model, subtype): enrichment(
            study.ablations[model],
            [
                statement
                for statement in pools[model, Effect.CORRECTION]
                if statement.subtype is subtype
            ],
            ExposureBasis.TEXT_CHANGING,
        )
        for model in ABLATION_MODELS
        for subtype in RANKED_SUBTYPES
    }
    profiles = {
        model: head_profiles(study.ablations[model].shape.heads(), model, by_subtype)
        for model in ABLATION_MODELS
    }
    patterns = selected_patterns(study, profiles)
    return [
        Table(
            name="head-enrichment-summary",
            rows=tuple(summary_row(*key, value) for key, value in enrichments.items()),
        ),
        Table(
            name="head-enrichment-lowest-p",
            rows=tuple(
                lowest_p_row(model, effect, enrichments[model, effect, ExposureBasis.TEXT_CHANGING])
                for model, effect in pools
            ),
        ),
        Table(
            name="ablation-direction-comparison",
            rows=tuple(direction_row(model, direction) for model, direction in directions.items()),
        ),
        Table(name="conditional-subtype-correction", rows=conditional_rows(contrast)),
        Table(
            name="ablation-in-text",
            rows=(
                *direction_sentences(directions),
                *rate_sentences(study, enrichments, contrast),
                *pattern_text_rows(patterns),
            ),
        ),
        Table(name=HEAD_ABLATION_FIGURE, rows=head_ablation_rows(enrichments)),
        Table(name=SUBTYPE_RANK_FIGURE, rows=subtype_rank_rows(study, profiles)),
        Table(name="head-pattern-scores", rows=tuple(pattern_row(pattern) for pattern in patterns)),
    ]


def head_key(head: Head) -> str:
    return latex.head_text(head, separator=",")


def head_profiles(
    heads: Sequence[Head], model: ModelId, by_subtype: SubtypeEnrichments
) -> list[HeadProfile]:
    tests = {
        subtype: {test.head: test for test in by_subtype[model, subtype].tests}
        for subtype in RANKED_SUBTYPES
    }
    ranks = {
        subtype: p_value_ranks(by_subtype[model, subtype].tests, heads)
        for subtype in RANKED_SUBTYPES
    }
    profiles = [
        HeadProfile(
            head=head,
            tests={subtype: tests[subtype][head] for subtype in RANKED_SUBTYPES},
            ranks={subtype: ranks[subtype][head] for subtype in RANKED_SUBTYPES},
        )
        for head in heads
    ]
    return sorted(profiles, key=lambda profile: (-profile.fold_enrichment, profile.label))


def head_ablation_rows(enrichments: Enrichments) -> tuple[Row, ...]:
    rows: list[Row] = []
    for model in ABLATION_MODELS:
        for effect in Effect:
            every = enrichments[model, effect, ExposureBasis.ALL]
            changing = enrichments[model, effect, ExposureBasis.TEXT_CHANGING]
            changed = {test.head: test.exposures for test in changing.tests}
            changing_percent = latex.share_percent_half_even(
                changing.rate, digits=CHANGE_SHARE_DIGITS
            )
            rows.append(
                Row(
                    key={Column.MODEL: model, Column.EFFECT: effect},
                    printed={"annotation": f"{changing_percent}% of changes"},
                    saved={"conditioned_rate": changing.rate, "unconditioned_rate": every.rate},
                )
            )
            rows.extend(
                Row(
                    key={
                        Column.MODEL: model,
                        Column.EFFECT: effect,
                        Column.HEAD: head_key(test.head),
                    },
                    printed={},
                    saved={
                        "ablated": test.exposures,
                        "changed": changed[test.head],
                        "flips": test.flips,
                        "significant": int(latex.significant(test.q_value)),
                    },
                )
                for test in every.tests
            )
    return tuple(rows)


def subtype_rank_rows(
    study: Study, profiles: Mapping[ModelId, Sequence[HeadProfile]]
) -> tuple[Row, ...]:
    shown = {
        model: [
            profile
            for profile in model_profiles
            if FOLD_ENRICHMENT_DISPLAY_MIN < profile.fold_enrichment
        ]
        for model, model_profiles in profiles.items()
    }
    heads = max(study.ablations[model].shape.head_count for model in ABLATION_MODELS)
    scores = [profile.fold_enrichment for model_shown in shown.values() for profile in model_shown]
    assert 0 < len(scores), f"no head is above fold-enrichment {FOLD_ENRICHMENT_DISPLAY_MIN}"
    return (
        *(
            rank_row(model, profile)
            for model, model_shown in shown.items()
            for profile in model_shown
        ),
        Row(
            key={Column.SCALE: COLOR_SCALE},
            printed={},
            saved={
                "rank_max": heads,
                "enrichment_max": max(
                    FOLD_ENRICHMENT_DISPLAY_MIN + ENRICHMENT_SCALE_SPAN_MIN, *scores
                ),
            },
        ),
    )


def rank_row(model: ModelId, profile: HeadProfile) -> Row:
    score = profile.fold_enrichment
    printed = {"head": profile.label, "fold_enrichment": f"{score:.2f}"}
    saved = {"fold_enrichment": score}
    for subtype, rank in profile.ranks.items():
        test = profile.tests[subtype]
        printed[f"rank_{subtype}"] = f"{rank:g}"
        printed[f"counts_{subtype}"] = f"({test.flips}/{test.exposures})"
        saved[f"rank_{subtype}"] = rank
        saved[f"best_{subtype}"] = int(subtype in profile.best)
    return Row(
        key={Column.MODEL: model, Column.HEAD: head_key(profile.head)},
        printed=printed,
        saved=saved,
    )


def enrichment(
    ablation: Ablation, pool: Sequence[AblatedStatement], basis: ExposureBasis
) -> Enrichment:
    counts = head_counts(pool, ablation.shape.heads(), basis)
    return Enrichment(tests=tuple(head_enrichment(counts, ablation.shape.heads())))


def summary_row(
    model: ModelId, effect: Effect, basis: ExposureBasis, enrichment: Enrichment
) -> Row:
    rate = latex.share_percent_half_even(enrichment.rate, digits=SUMMARY_RATE_DIGITS)
    cells = (
        latex.thousands(enrichment.flips),
        latex.thousands(enrichment.exposures),
        f"{rate}\\%",
        str(enrichment.significant),
        latex.q_cell(enrichment.minimum_q),
    )
    return Row(
        key={Column.MODEL: model, Column.EFFECT: effect, Column.ABLATIONS: basis},
        printed=dict(zip(SUMMARY_HEADERS, cells, strict=True)),
        saved={
            "events": enrichment.flips,
            "ablations": enrichment.exposures,
            "rate": enrichment.rate,
            "significant_heads": enrichment.significant,
            "minimum_q": enrichment.minimum_q,
        },
    )


def lowest_p_row(model: ModelId, effect: Effect, enrichment: Enrichment) -> Row:
    p_values = [test.p_value for test in enrichment.tests]
    assert p_values == sorted(p_values), f"{model} {effect}: tests not in p-value order"
    lowest, runner_up = enrichment.tests[0], enrichment.tests[1]
    assert lowest.p_value < runner_up.p_value, (
        f"{model} {effect}: lowest p {lowest.p_value} ties {runner_up.p_value}"
    )
    remaining_flips = latex.thousands(enrichment.flips - lowest.flips)
    remaining_ablations = latex.thousands(enrichment.exposures - lowest.exposures)
    return Row(
        key={Column.MODEL: model, Column.EFFECT: effect},
        printed={
            "Head": latex.head_cell(lowest.head, separator=","),
            "Selected head": f"{lowest.flips} / {lowest.exposures}",
            "Remaining heads pooled": f"{remaining_flips} / {remaining_ablations}",
            "Fisher p": latex.probability(lowest.p_value),
            "FDR q": latex.probability(lowest.q_value),
        },
        saved={
            "flips": lowest.flips,
            "ablations": lowest.exposures,
            "p_value": lowest.p_value,
            "q_value": lowest.q_value,
            "events": enrichment.flips,
            "all_ablations": enrichment.exposures,
        },
    )


def direction_row(model: ModelId, direction: Direction) -> Row:
    mean_introduction, median_introduction, mean_correction, difference = (
        latex.share_percent_half_even(share, digits=DIRECTION_DIGITS)
        for share in (
            direction.mean_introduction,
            direction.median_introduction,
            direction.mean_correction,
            direction.difference,
        )
    )
    return Row(
        key={Column.MODEL: model},
        printed={
            "Faithful statements": str(direction.faithful_statements),
            "Mean introduction": f"{mean_introduction}\\%",
            "Median introduction": f"{median_introduction}\\%",
            "Unfaithful statements": str(direction.unfaithful_statements),
            "Mean correction": f"{mean_correction}\\%",
            "Difference (percentage points)": difference,
            "Permutation p": latex.probability(direction.p_value),
        },
        saved={
            "faithful_statements": direction.faithful_statements,
            "mean_introduction": direction.mean_introduction,
            "median_introduction": direction.median_introduction,
            "unfaithful_statements": direction.unfaithful_statements,
            "mean_correction": direction.mean_correction,
            "difference": direction.difference,
            "p_value": direction.p_value,
        },
    )


def direction_contrast(model: ModelId, pools: Pools) -> Direction:
    corrections = [flip_share(statement) for statement in pools[model, Effect.CORRECTION]]
    introductions = [flip_share(statement) for statement in pools[model, Effect.INTRODUCTION]]
    values: Rates = np.array([*corrections, *introductions], dtype=np.float64)
    labels: Labels = np.array(
        [EFFECT_LABELS[Effect.CORRECTION]] * len(corrections)
        + [EFFECT_LABELS[Effect.INTRODUCTION]] * len(introductions),
        dtype=np.int64,
    )
    introduced = values[np.equal(labels, EFFECT_LABELS[Effect.INTRODUCTION])]
    corrected = values[np.equal(labels, EFFECT_LABELS[Effect.CORRECTION])]
    shares = Labelled(values=values, labels=labels, strata=np.zeros(len(values), dtype=np.int64))
    return Direction(
        faithful_statements=len(introductions),
        unfaithful_statements=len(corrections),
        mean_introduction=float(introduced.mean()),
        median_introduction=float(np.median(introduced)),
        mean_correction=float(corrected.mean()),
        difference=stratified_mean_difference(shares),
        p_value=label_permutation_p_value(
            shares,
            statistic=stratified_mean_difference,
            rng=generator(ABLATION_SEED),
            permutations=ABLATION_PERMUTATIONS,
        ),
    )


def subtype_contrast(pools: Pools) -> SubtypeContrast:
    statements = {
        model: [
            (statement, category)
            for statement in pools[model, Effect.CORRECTION]
            if statement.subtype is not None
            and (category := category_of(statement.subtype)) is not None
        ]
        for model in ABLATION_MODELS
    }
    scopes: dict[Scope, tuple[Sequence[Categorized], ...]] = {
        LLAMA: (statements[LLAMA],),
        QWEN: (statements[QWEN],),
        Pooled.BOTH: (statements[LLAMA], statements[QWEN]),
    }
    differences: dict[Scope, float] = {}
    p_values: dict[Scope, float] = {}
    for scope, members in scopes.items():
        corrections = labelled_corrections(members)
        differences[scope] = pooled_fraction_difference(corrections)
        p_values[scope] = label_permutation_p_value(
            corrections,
            statistic=pooled_fraction_difference,
            rng=generator(ABLATION_SEED),
            permutations=ABLATION_PERMUTATIONS,
        )
    return SubtypeContrast(
        statements=statements,
        differences=differences,
        p_values=p_values,
        q_values=dict(zip(p_values, q_values(list(p_values.values())), strict=True)),
    )


def labelled_corrections(members: Sequence[Sequence[Categorized]]) -> Labelled[Counts]:
    flat = [
        (stratum, statement, category)
        for stratum, group in enumerate(members)
        for statement, category in group
    ]
    return Labelled(
        values=np.array(
            [[len(judged_flips(statement)), len(statement.changed)] for _, statement, _ in flat],
            dtype=np.int64,
        ),
        labels=np.array([CATEGORY_LABELS[category] for _, _, category in flat], dtype=np.int64),
        strata=np.array([stratum for stratum, _, _ in flat], dtype=np.int64),
    )


def conditional_rows(contrast: SubtypeContrast) -> tuple[Row, ...]:
    rows: list[Row] = []
    for model, statements in contrast.statements.items():
        p_value, q_value = contrast.p_values[model], contrast.q_values[model]
        for category in Category:
            pooled = pooled_correction(statements, category)
            corrected, changed = latex.thousands(pooled.corrected), latex.thousands(pooled.changed)
            fraction = latex.share_percent_half_even(pooled.fraction, digits=FRACTION_DIGITS)
            cells = (
                str(pooled.statements),
                f"{corrected} / {changed}",
                f"{fraction}\\%",
                latex.probability(p_value),
                latex.probability(q_value),
            )
            rows.append(
                Row(
                    key={Column.MODEL: model, Column.CATEGORY: category},
                    printed=dict(zip(CONDITIONAL_HEADERS, cells, strict=True)),
                    saved={
                        "statements": pooled.statements,
                        "corrected": pooled.corrected,
                        "text_changing": pooled.changed,
                        "fraction": pooled.fraction,
                        "difference": contrast.differences[model],
                        "p_value": p_value,
                        "q_value": q_value,
                    },
                )
            )
    return tuple(rows)


def pooled_correction(statements: Sequence[Categorized], category: Category) -> PooledCorrection:
    members = [statement for statement, member in statements if member is category]
    return PooledCorrection(
        statements=len(members),
        corrected=sum(len(judged_flips(statement)) for statement in members),
        changed=sum(len(statement.changed) for statement in members),
    )


def direction_sentences(directions: Mapping[ModelId, Direction]) -> tuple[Row, ...]:
    corrections = {
        latex.share_percent_half_even(direction.mean_correction, digits=DIRECTION_TEXT_DIGITS)
        for direction in directions.values()
    }
    printed = sorted(corrections)
    assert len(printed) == 1, f"mean corrections print differently: {printed}"
    (correction,) = corrections
    p_values = [direction.p_value for direction in directions.values()]
    assert all(p_value < latex.PROBABILITY_PRINTED_MIN for p_value in p_values), (
        f"direction p-values {p_values} not all below {latex.PROBABILITY_PRINTED_MIN}"
    )
    llama, qwen = MODEL_NAMES[LLAMA], MODEL_NAMES[QWEN]
    llama_introduction = latex.share_percent_half_even(
        directions[LLAMA].mean_introduction, digits=DIRECTION_TEXT_DIGITS
    )
    qwen_introduction = latex.share_percent_half_even(
        directions[QWEN].mean_introduction, digits=DIRECTION_TEXT_DIGITS
    )
    return (
        sentence(
            "direction",
            (
                "mean proportion of faithfulness-breaking changes per statement "
                f"({llama_introduction}\\% in {llama} and "
                f"{qwen_introduction}\\% in {qwen}) than of fixing changes "
                f"({correction}\\% in both models)"
            ),
            {},
        ),
        sentence(
            "direction_p",
            f"($p<{latex.PROBABILITY_PRINTED_MIN}$ for each within-model comparison)",
            {},
        ),
    )


def rate_sentences(
    study: Study, enrichments: Enrichments, contrast: SubtypeContrast
) -> tuple[Row, ...]:
    llama, qwen = MODEL_NAMES[LLAMA], MODEL_NAMES[QWEN]
    corrected, introduced = (
        {
            model: latex.share_percent_half_even(
                enrichments[model, effect, ExposureBasis.ALL].rate, digits=digits
            )
            for model in ABLATION_MODELS
        }
        for effect, digits in (
            (Effect.CORRECTION, CORRECTION_RATE_DIGITS),
            (Effect.INTRODUCTION, INTRODUCTION_RATE_DIGITS),
        )
    )
    fractions = {
        (model, category): latex.share_percent_half_even(
            pooled_correction(statements, category).fraction, digits=FRACTION_DIGITS
        )
        for model, statements in contrast.statements.items()
        for category in Category
    }
    return (
        sentence(
            "pooled_rates",
            (
                "confabulation was corrected in "
                f"{corrected[LLAMA]}\\% of ablations of initially unfaithful "
                f"statements for {llama} and {corrected[QWEN]}\\% for {qwen}, and "
                f"introduced in {introduced[LLAMA]}\\% and "
                f"{introduced[QWEN]}\\% of ablations of initially faithful statements"
            ),
            {},
        ),
        sentence(
            "subtype_fractions",
            (
                f"({fractions[LLAMA, Category.RECOMBINATION]}\\% versus "
                f"{fractions[LLAMA, Category.INJECTION]}\\% in {llama} and "
                f"{fractions[QWEN, Category.RECOMBINATION]}\\% versus "
                f"{fractions[QWEN, Category.INJECTION]}\\% in {qwen})"
            ),
            {},
        ),
        *subtype_p_sentences(contrast),
        per_head_sentence(study, enrichments),
    )


def per_head_sentence(study: Study, enrichments: Enrichments) -> Row:
    llama = MODEL_NAMES[LLAMA]
    heads = {model: study.ablations[model].shape.head_count for model in ABLATION_MODELS}
    per_head = {
        model: enrichments[model, Effect.CORRECTION, ExposureBasis.TEXT_CHANGING].exposures
        / heads[model]
        for model in ABLATION_MODELS
    }
    llama_heads, qwen_heads = latex.thousands(heads[LLAMA]), latex.thousands(heads[QWEN])
    return sentence(
        "ablations_per_head",
        (
            f"Correction comparisons averaged {per_head[LLAMA]:.1f} text-changing ablations "
            f"per head across {llama_heads} {llama} "
            f"heads and {per_head[QWEN]:.1f} across {qwen_heads}"
        ),
        {},
    )


def subtype_p_sentences(contrast: SubtypeContrast) -> tuple[Row, ...]:
    p_by_scope, q_by_scope = contrast.p_values, contrast.q_values
    return (
        sentence(
            "subtype_p",
            (
                f"($p={p_by_scope[LLAMA]:.3f}$ and $p={p_by_scope[QWEN]:.3f}$, respectively, with "
                f"$p={p_by_scope[Pooled.BOTH]:.3f}$ in the model-stratified combined comparison"
            ),
            {
                "combined_difference": contrast.differences[Pooled.BOTH],
                "combined_p_value": p_by_scope[Pooled.BOTH],
                "combined_q_value": q_by_scope[Pooled.BOTH],
            },
        ),
        sentence("combined_q", f"combined $q={q_by_scope[Pooled.BOTH]:.3f}$", {}),
    )


def selected_patterns(
    study: Study, profiles: Mapping[ModelId, Sequence[HeadProfile]]
) -> list[SelectedPattern]:
    selected: list[SelectedPattern] = []
    for model in ABLATION_MODELS:
        rates = {line.head: line for line in study.ablations[model].patterns}
        for subtype in RANKED_SUBTYPES:
            best = [profile for profile in profiles[model] if subtype in profile.best]
            selected.extend(
                SelectedPattern(
                    model=model,
                    subtype=subtype,
                    rank=rank,
                    profile=profile,
                    rates=rates[profile.head],
                )
                for rank, profile in enumerate(best[:PATTERN_HEADS_PER_SUBTYPE], start=1)
            )
        chosen = {pattern.profile.head for pattern in selected if pattern.model == model}
        scored, picked = sorted(rates), sorted(chosen)
        assert chosen == set(rates), f"{model}: patterns scored for {scored}, selected {picked}"
    return selected


def pattern_row(selected: SelectedPattern) -> Row:
    rates = pattern_rates(selected.rates)
    pattern = selected.clear_pattern()
    return Row(
        key={
            Column.MODEL: selected.model,
            Column.SUBTYPE: selected.subtype,
            Column.RANK: str(selected.rank),
        },
        printed={
            "Head": latex.head_cell(selected.profile.head, separator=", "),
            **{PATTERN_NAMES[column]: rate_cell(rate) for column, rate in rates.items()},
            "Clear pattern": "\\emph{None}" if pattern is None else PATTERN_NAMES[pattern],
        },
        saved={
            "fold_enrichment": selected.profile.fold_enrichment,
            **{str(column): rate for column, rate in rates.items()},
        },
    )


def rate_cell(rate: float) -> str:
    cell = f"{rate:.1f}"
    return latex.bold(cell) if CLEAR_PATTERN_MIN <= rate else cell


def pattern_text_rows(patterns: Sequence[SelectedPattern]) -> tuple[Row, ...]:
    found = Counter(pattern.clear_pattern() for pattern in patterns)
    previous = found[Pattern.PREVIOUS]
    assert previous <= SINGULAR, f"{previous} previous-token heads read as one head"
    induction_heads = found[Pattern.INDUCTION]
    assert induction_heads != SINGULAR, "one induction head reads as several"
    remaining = found[None]
    assert remaining != SINGULAR, "one remaining head reads as several"
    clear = {
        category: [
            pattern.clear_pattern() is not None
            for pattern in patterns
            if category_of(pattern.subtype) is category
        ]
        for category in Category
    }
    counts = {category: (sum(shown), len(shown) - sum(shown)) for category, shown in clear.items()}
    p_value = two_sided_fisher_p((counts[Category.INJECTION], counts[Category.RECOMBINATION]))
    shares = {
        category: share_cell(clear_count, len(clear[category]))
        for category, (clear_count, _) in counts.items()
    }
    words = {pattern: latex.number_word(found[pattern]) for pattern in Pattern}
    induction = words[Pattern.INDUCTION].capitalize()
    return (
        sentence(
            "pattern_counts",
            (
                f"{induction} heads exhibited an induction pattern "
                f"and {words[Pattern.DUPLICATE]} a duplicate-token pattern, while "
                f"{words[Pattern.PREVIOUS]} head exhibited a previous-token pattern. "
                f"The remaining {found[None]} heads"
            ),
            {
                **{str(pattern): found[pattern] for pattern in Pattern},
                "none": found[None],
            },
        ),
        sentence("pattern_p", f"($p={p_value:.3f}$, Fisher exact test)", {"p_value": p_value}),
        sentence(
            "pattern_shares",
            (
                f"{shares[Category.INJECTION]} than among those selected for preferential "
                f"correction of recombination {shares[Category.RECOMBINATION]}"
            ),
            {
                f"{category}_{column}": count
                for category, category_counts in counts.items()
                for column, count in zip(CLEAR_COLUMNS, category_counts, strict=True)
            },
        ),
    )


def share_cell(clear_count: int, shown: int) -> str:
    percent = latex.count_percent_half_up(clear_count, shown, digits=CLEAR_SHARE_DIGITS)
    return f"({percent}\\%, {clear_count} of {shown})"
