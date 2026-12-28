from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from confabulation.dataset import Answer, ModelId
from confabulation.detection import (
    PipelineCounts,
    answer_lengths,
    extracted_statement_lengths,
    nonempty_statement_counts,
    not_evaluable_rate,
    pipeline_counts,
    statement_counts,
)
from confabulation.statistics import (
    Comparison,
    Counts,
    Estimate,
    QuestionRate,
    RateRatio,
    Scaling,
    bootstrap_resamples,
    paired_mean_difference,
    paired_permutation_p_value,
    q_values,
    rate_interval,
    rate_ratio,
    sign_flip_p_value,
)
from reproduce import latex
from reproduce.study import (
    BASELINE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    EVALUABILITY_PERMUTATIONS,
    GEMINI,
    LENGTH_ORDER,
    LENGTH_PAIRS,
    LENGTH_PERMUTATIONS,
    LENGTH_SEED,
    LLAMA,
    MODEL_NAMES,
    MODELS,
    QWEN,
    SAVED_DIGITS,
    Column,
    Row,
    Study,
    Table,
    generator,
    interval_saved,
    sentence,
)

REJECTED_DIGITS: Final = 1
LENGTH_DIFFERENCES: Final = "baseline-length-differences"
LENGTH_TEXT: Final = "baseline-lengths-in-text"
STATEMENTS_PER_RESPONSE_DIGITS: Final = 1


class Measure(StrEnum):
    CHARACTERS = "characters"
    STATEMENTS = "statements"


MEASURE_DIGITS: Final = {Measure.CHARACTERS: 0, Measure.STATEMENTS: 2}
MEASURE_COLUMNS: Final = {
    Measure.CHARACTERS: "Characters per response",
    Measure.STATEMENTS: "Statements per response",
}

type Pair = tuple[ModelId, ModelId]


def tables(study: Study) -> list[Table]:
    return [
        Table(name="pipeline-counts", rows=tuple(pipeline_row(study, model) for model in MODELS)),
        *evaluability_tables(study),
        *length_tables(study),
    ]


def pipeline_row(study: Study, model: ModelId) -> Row:
    counts = pipeline_counts(study.run(model, BASELINE).answers)
    rejected = counts.rejected / counts.flagged
    rejected_percent = latex.share_percent_half_even(rejected, digits=REJECTED_DIGITS)
    per_response = counts.unfaithful / counts.responses
    return Row(
        key={Column.MODEL: model},
        printed={
            "Statements": latex.thousands(counts.statements),
            "Flagged": latex.thousands(counts.flagged),
            "Rejected (share)": f"{counts.rejected} ({rejected_percent}\\%)",
            "Evaluable": latex.thousands(counts.evaluable),
            "Faithful": latex.thousands(counts.faithful),
            "Unfaithful": latex.thousands(counts.unfaithful),
            "Unfaithful per response": f"{per_response:.2f}",
        },
        saved={
            **counts_saved(counts),
            "rejected_share": round(rejected, SAVED_DIGITS),
            "unfaithful_per_response": round(per_response, SAVED_DIGITS),
        },
    )


def counts_saved(counts: PipelineCounts) -> dict[str, float]:
    return {
        "responses": counts.responses,
        "statements": counts.statements,
        "flagged": counts.flagged,
        "rejected": counts.rejected,
        "evaluable": counts.evaluable,
        "faithful": counts.faithful,
        "unfaithful": counts.unfaithful,
    }


def evaluability_tables(study: Study) -> list[Table]:
    rng = generator(BOOTSTRAP_SEED)
    resamples = bootstrap_resamples(rng, questions=len(study.order), resamples=BOOTSTRAP_RESAMPLES)
    shares = {
        model: not_evaluable_rate(study.run(model, BASELINE).answers, study.order)
        for model in MODELS
    }
    comparisons = {
        reference: Comparison(condition=shares[GEMINI], reference=shares[reference])
        for reference in (LLAMA, QWEN)
    }
    permutation_p_values = {
        reference: paired_permutation_p_value(
            comparison, rng, permutations=EVALUABILITY_PERMUTATIONS
        )
        for reference, comparison in comparisons.items()
    }
    q_by_reference = dict(
        zip(permutation_p_values, q_values(list(permutation_p_values.values())), strict=True)
    )
    return [
        Table(
            name="evaluability-all-statements",
            rows=tuple(share_row(study, model, shares[model], resamples) for model in MODELS),
        ),
        Table(
            name="evaluability-rate-ratios-in-text",
            rows=tuple(
                rate_ratio_row(
                    reference,
                    rate_ratio(comparison, resamples=resamples),
                    p_value=permutation_p_values[reference],
                    q_value=q_by_reference[reference],
                )
                for reference, comparison in comparisons.items()
            ),
        ),
    ]


def share_row(study: Study, model: ModelId, share: QuestionRate, resamples: Counts) -> Row:
    interval = rate_interval(share, resamples=resamples, scale=1, scaling=Scaling.NUMERATOR)
    statements = int(statement_counts(study.run(model, BASELINE).answers, study.order).sum())
    not_evaluable, nonempty = int(share.numerator.sum()), int(share.denominator.sum())
    estimate, ci_lower, ci_upper = (
        latex.share_percent_half_even(value, digits=REJECTED_DIGITS)
        for value in (interval.estimate, interval.ci_lower, interval.ci_upper)
    )
    return Row(
        key={Column.MODEL: model},
        printed={
            "Empty entries": latex.thousands(statements - nonempty),
            "Nonempty statements": latex.thousands(nonempty),
            "Not evaluable": latex.thousands(not_evaluable),
            "Evaluable": latex.thousands(nonempty - not_evaluable),
            "Rejected share (95% CI)": f"{estimate}\\% ({ci_lower}--{ci_upper}\\%)",
        },
        saved=interval_saved(interval),
    )


def rate_ratio_row(reference: ModelId, ratio: RateRatio, *, p_value: float, q_value: float) -> Row:
    return Row(
        key={Column.CONDITION: GEMINI, Column.REFERENCE: reference},
        printed={**latex.ratio_in_text(ratio), "q": bounded_q_cell(q_value)},
        saved={
            "ratio": ratio.ratio,
            "ci_lower": ratio.ci_lower,
            "ci_upper": ratio.ci_upper,
            "p_value": p_value,
            "q_value": q_value,
            "bootstrap_p_value": ratio.p_value,
        },
    )


def bounded_q_cell(q_value: float) -> str:
    if q_value < latex.PROBABILITY_PRINTED_MIN:
        return f"<{latex.PROBABILITY_PRINTED_MIN}"
    return latex.probability(q_value)


def length_tables(study: Study) -> list[Table]:
    answers = {model: study.run(model, BASELINE).answers for model in MODELS}
    measures = {
        **{
            (model, Measure.CHARACTERS): answer_lengths(answers[model], study.order)
            for model in MODELS
        },
        **{
            (model, Measure.STATEMENTS): nonempty_statement_counts(answers[model], study.order)
            for model in MODELS
        },
    }
    differences = {
        (pair, measure): measures[pair[0], measure] - measures[pair[1], measure]
        for pair in LENGTH_PAIRS
        for measure in Measure
    }
    rng = generator(LENGTH_SEED)
    resamples = bootstrap_resamples(rng, questions=len(study.order), resamples=BOOTSTRAP_RESAMPLES)
    estimates = {
        key: paired_mean_difference(value, resamples) for key, value in differences.items()
    }
    p_values = {
        key: sign_flip_p_value(value, rng, permutations=LENGTH_PERMUTATIONS)
        for key, value in differences.items()
    }
    q_by_key = dict(zip(p_values, q_values(list(p_values.values())), strict=True))
    tests = LengthTests(estimates=estimates, p_values=p_values, q_values=q_by_key)
    return [
        Table(
            name=LENGTH_DIFFERENCES,
            rows=tuple(difference_row(pair, tests) for pair in LENGTH_PAIRS),
        ),
        Table(
            name=LENGTH_TEXT,
            rows=(
                statements_sentence(measures),
                lengths_sentence(measures, answers),
                adjusted_q_sentence(tests),
                permutation_floor_sentence(tests),
            ),
        ),
    ]


@dataclass(frozen=True, slots=True, kw_only=True)
class LengthTests:
    estimates: Mapping[tuple[Pair, Measure], Estimate]
    p_values: Mapping[tuple[Pair, Measure], float]
    q_values: Mapping[tuple[Pair, Measure], float]


def difference_row(pair: Pair, tests: LengthTests) -> Row:
    model, reference = pair
    return Row(
        key={Column.MODEL: model, Column.REFERENCE: reference},
        printed={
            MEASURE_COLUMNS[
                measure
            ]: f"{tests.estimates[pair, measure].estimate:.{MEASURE_DIGITS[measure]}f}"
            for measure in Measure
        },
        saved={
            f"{measure}_{name}": value
            for measure in Measure
            for name, value in (
                ("mean", tests.estimates[pair, measure].estimate),
                ("ci_lower", tests.estimates[pair, measure].ci_lower),
                ("ci_upper", tests.estimates[pair, measure].ci_upper),
                ("p_value", tests.p_values[pair, measure]),
                ("q_value", tests.q_values[pair, measure]),
            )
        },
    )


def statements_sentence(measures: Mapping[tuple[ModelId, Measure], Counts]) -> Row:
    totals = {model: int(measures[model, Measure.STATEMENTS].sum()) for model in LENGTH_ORDER}
    per_response = {
        model: float(measures[model, Measure.STATEMENTS].mean()) for model in LENGTH_ORDER
    }
    averages = {
        model: (
            f"{per_response[model]:.{STATEMENTS_PER_RESPONSE_DIGITS}f}",
            latex.thousands(totals[model]),
        )
        for model in LENGTH_ORDER
    }
    first, second, third = LENGTH_ORDER
    return sentence(
        "statements_per_response",
        (
            f"{MODEL_NAMES[first]} produced an average of {averages[first][0]} extracted "
            f"statements per response ({averages[first][1]} overall), {MODEL_NAMES[second]} an "
            f"average of {averages[second][0]} ({averages[second][1]} overall), and "
            f"{MODEL_NAMES[third]} an average of {averages[third][0]} "
            f"({averages[third][1]} overall)"
        ),
        {f"{model}_statements_per_response": per_response[model] for model in LENGTH_ORDER},
    )


def lengths_sentence(
    measures: Mapping[tuple[ModelId, Measure], Counts],
    answers: Mapping[ModelId, Sequence[Answer]],
) -> Row:
    responses = {model: float(measures[model, Measure.CHARACTERS].mean()) for model in LENGTH_ORDER}
    statements = {
        model: float(extracted_statement_lengths(answers[model]).mean()) for model in LENGTH_ORDER
    }
    response_chars = {model: latex.thousands(round(responses[model])) for model in LENGTH_ORDER}
    statement_chars = {model: round(statements[model]) for model in LENGTH_ORDER}
    first, second, third = LENGTH_ORDER
    return sentence(
        "response_lengths",
        (
            f"Mean response lengths were {response_chars[first]} characters for "
            f"{MODEL_NAMES[first]}, {response_chars[second]} for {MODEL_NAMES[second]}, and "
            f"{response_chars[third]} for {MODEL_NAMES[third]}, with mean lengths of "
            f"{statement_chars[first]}, {statement_chars[second]}, and {statement_chars[third]} "
            "characters per extracted statement"
        ),
        {
            **{f"{model}_response_chars": responses[model] for model in LENGTH_ORDER},
            **{f"{model}_statement_chars": statements[model] for model in LENGTH_ORDER},
        },
    )


def adjusted_q_sentence(tests: LengthTests) -> Row:
    largest = max(tests.q_values.values())
    cell = bounded_q_cell(largest)
    relation = cell if cell.startswith("<") else f"={cell}"
    return sentence("length_q", f"adjusted $q{relation}$", {"largest_q_value": largest})


def permutation_floor_sentence(tests: LengthTests) -> Row:
    floor = 1 / (LENGTH_PERMUTATIONS + 1)
    largest = max(tests.p_values.values())
    text = f"(1/{LENGTH_PERMUTATIONS + 1})" if largest == floor else latex.probability(largest)
    return sentence("permutation_floor", text, {"largest_p_value": largest})
