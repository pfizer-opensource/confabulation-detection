from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from confabulation.dataset import Label, Outcome, Review, SampleId
from confabulation.statistics import (
    Estimate,
    Interval,
    Proportion,
    percentile_interval,
    proportion,
    stratified_samples,
    stratum_groups,
)
from confabulation.validation import (
    Confusion,
    chance_agreement,
    evaluability_table,
    judge_confusion,
    pooled,
    weighted_judge_confusion,
    weighted_unfaithful_share,
)
from reproduce import latex
from reproduce.study import (
    FIVE_PASSAGE,
    FORTY_PASSAGE,
    MODEL_NAMES,
    MODELS,
    SAMPLES,
    VALIDATION_RESAMPLES,
    VALIDATION_SEED,
    Column,
    Pooled,
    Row,
    Study,
    Table,
    interval_saved,
    proportion_saved,
    resampler,
    sentence,
)

NAMED_CI: Final = "95\\% CI "
UNNAMED_CI: Final = ""

type ReviewStatistic = Callable[[list[Review]], float]
type Stratum = Callable[[Review], str]
type BySample = Mapping[SampleId, Sequence[Review]]


@dataclass(frozen=True, slots=True, kw_only=True)
class ReviewerAgreement:
    binary: Sequence[Review]
    same: Proportion
    four_label: Proportion


@dataclass(frozen=True, slots=True, kw_only=True)
class Weighted:
    confusion: Confusion[float]
    sensitivity: Estimate
    specificity: Estimate
    unfaithful_share: Estimate


def tables(study: Study) -> list[Table]:
    by_sample = {
        sample: [review for review in study.reviews if review.sample == sample]
        for sample in SAMPLES
    }
    return [
        Table(
            name="reviewer-agreement",
            rows=(
                agreement_row(FIVE_PASSAGE, by_sample[FIVE_PASSAGE], stratum=one_stratum),
                agreement_row(FORTY_PASSAGE, by_sample[FORTY_PASSAGE], stratum=one_stratum),
                agreement_row(Pooled.BOTH, study.reviews, stratum=review_sample),
            ),
        ),
        Table(name="strong-judge-vs-reviewers", rows=judge_rows(by_sample)),
        Table(name="evaluability-vs-reviewers", rows=evaluability_rows(study.reviews)),
        Table(name="validation-in-text", rows=text_rows(study.reviews, by_sample)),
    ]


def one_stratum(_review: Review) -> str:
    return Pooled.BOTH


def review_sample(review: Review) -> str:
    return review.sample


def task_order(review: Review) -> str:
    return review.task


def reviewer_agreement(reviews: Sequence[Review]) -> ReviewerAgreement:
    binary = [review for review in reviews if review.binary]
    return ReviewerAgreement(
        binary=binary,
        same=proportion(sum(review.concordant is not None for review in binary), len(binary)),
        four_label=proportion(
            sum(review.concordant is not None for review in reviews), len(reviews)
        ),
    )


def agreement_row(sample: SampleId | Pooled, reviews: Sequence[Review], *, stratum: Stratum) -> Row:
    agreed = reviewer_agreement(reviews)
    observed = chance_agreement(agreed.binary)
    interval = bootstrap_interval(
        stratum_groups(agreed.binary, key=stratum, order=task_order),
        lambda resampled: chance_agreement(resampled).scott_pi,
    )
    same_cell = counted_interval(agreed.same)
    chance = latex.percent(observed.chance)
    return Row(
        key={Column.SAMPLE: sample},
        printed={
            "Statements": str(len(reviews)),
            "Both assigned faithfulness": str(len(agreed.binary)),
            "Same faithfulness label (95% CI)": f"{agreed.same.successes} ({same_cell})",
            "Expected by chance": f"{chance}\\%",
            "Scott's pi (95% CI)": latex.estimate(
                observed.scott_pi, ci_lower=interval.ci_lower, ci_upper=interval.ci_upper
            ),
        },
        saved={
            "statements": len(reviews),
            "binary_pairs": len(agreed.binary),
            **proportion_saved("same_label", agreed.same),
            **proportion_saved("four_label", agreed.four_label),
            "chance": observed.chance,
            "scott_pi": observed.scott_pi,
            "scott_pi_ci_lower": interval.ci_lower,
            "scott_pi_ci_upper": interval.ci_upper,
        },
    )


def bootstrap_interval(groups: Sequence[Sequence[Review]], statistic: ReviewStatistic) -> Interval:
    samples = stratified_samples(groups, resampler(VALIDATION_SEED), resamples=VALIDATION_RESAMPLES)
    return percentile_interval([statistic(sample) for sample in samples])


def counted_interval(share: Proportion) -> str:
    estimate, ci_lower, ci_upper = (
        latex.percent(value) for value in (share.estimate, share.ci_lower, share.ci_upper)
    )
    return f"{estimate}\\%, {ci_lower}--{ci_upper}\\%"


def judge_rows(by_sample: BySample) -> tuple[Row, ...]:
    confusions = {sample: judge_confusion(reviews) for sample, reviews in by_sample.items()}
    both = pooled(list(confusions.values()))
    accuracy = latex.percent(both.accuracy())
    return (
        *(judge_row(sample, confusion) for sample, confusion in confusions.items()),
        Row(
            key={Column.SAMPLE: Pooled.BOTH},
            printed={
                "Agreed binary label": str(both.compared),
                "Agreement with faithfulness adjudication (95% CI)": (
                    f"{both.agreed} ({accuracy}\\%)"
                ),
                "Unfaithful verdict, agreed faithful": of_total(
                    both.false_positive, both.negatives
                ),
                "Faithful verdict, agreed unfaithful": of_total(
                    both.false_negative, both.positives
                ),
            },
            saved={},
        ),
    )


def judge_row(sample: SampleId, confusion: Confusion[int]) -> Row:
    accuracy = proportion(confusion.agreed, confusion.compared)
    false_positive = proportion(confusion.false_positive, confusion.negatives)
    false_negative = proportion(confusion.false_negative, confusion.positives)
    accuracy_cell = counted_interval(accuracy)
    return Row(
        key={Column.SAMPLE: sample},
        printed={
            "Agreed binary label": str(accuracy.total),
            "Agreement with faithfulness adjudication (95% CI)": (
                f"{accuracy.successes} ({accuracy_cell})"
            ),
            "Unfaithful verdict, agreed faithful": of_total(
                false_positive.successes, false_positive.total
            ),
            "Faithful verdict, agreed unfaithful": of_total(
                false_negative.successes, false_negative.total
            ),
        },
        saved={
            **proportion_saved("accuracy", accuracy),
            **proportion_saved("false_positive", false_positive),
            **proportion_saved("false_negative", false_negative),
        },
    )


def of_total(successes: int, total: int) -> str:
    percent = latex.count_percent_half_up(successes, total, digits=latex.PERCENT_DIGITS)
    return f"{successes} of {total} ({percent}\\%)"


def evaluability_rows(reviews: Sequence[Review]) -> tuple[Row, ...]:
    table = evaluability_table([review for review in reviews if review.concordant is not None])
    return (
        Row(
            key={Column.JUDGE: "rejected"},
            printed={
                "Both reviewers: not evaluable": str(table.rejected_not_evaluable),
                "Both reviewers: same binary label": str(table.rejected_evaluable),
            },
            saved={},
        ),
        Row(
            key={Column.JUDGE: "accepted"},
            printed={
                "Both reviewers: not evaluable": str(table.accepted_not_evaluable),
                "Both reviewers: same binary label": str(table.accepted_evaluable),
            },
            saved={},
        ),
    )


def weighted(reviews: Sequence[Review]) -> Weighted:
    sensitivities: list[float] = []
    specificities: list[float] = []
    shares: list[float] = []
    samples = stratified_samples(
        stratum_groups(reviews, key=lambda review: review.design_cell.text, order=task_order),
        resampler(VALIDATION_SEED),
        resamples=VALIDATION_RESAMPLES,
    )
    for sample in samples:
        shares.append(weighted_unfaithful_share(sample))
        resampled = weighted_judge_confusion(sample)
        sensitivities.append(resampled.sensitivity())
        specificities.append(resampled.specificity())
    confusion = weighted_judge_confusion(reviews)
    return Weighted(
        confusion=confusion,
        sensitivity=estimate_in(confusion.sensitivity(), percentile_interval(sensitivities)),
        specificity=estimate_in(confusion.specificity(), percentile_interval(specificities)),
        unfaithful_share=estimate_in(
            weighted_unfaithful_share(reviews), percentile_interval(shares)
        ),
    )


def estimate_in(estimate: float, interval: Interval) -> Estimate:
    return Estimate(estimate=estimate, ci_lower=interval.ci_lower, ci_upper=interval.ci_upper)


def interval_cell(interval: Estimate, *, ci_label: str) -> str:
    estimate, ci_lower, ci_upper = (
        latex.percent(value) for value in (interval.estimate, interval.ci_lower, interval.ci_upper)
    )
    return f"{estimate}\\% ({ci_label}{ci_lower}--{ci_upper}\\%)"


def text_rows(reviews: Sequence[Review], by_sample: BySample) -> tuple[Row, ...]:
    five, forty = weighted(by_sample[FIVE_PASSAGE]), weighted(by_sample[FORTY_PASSAGE])
    references = [
        reference
        for review in by_sample[FIVE_PASSAGE]
        if (reference := review.binary_reference) is not None
    ]
    unfaithful = proportion(references.count(Label.UNFAITHFUL), len(references))
    return (
        sentence(
            "five_passage_reviewers_unfaithful",
            f"{unfaithful.successes} of {unfaithful.total}",
            proportion_saved("reviewers", unfaithful),
        ),
        sentence(
            "five_passage_unfaithful_share",
            interval_cell(five.unfaithful_share, ci_label=NAMED_CI),
            interval_saved(five.unfaithful_share),
        ),
        *sampling_sentences(reviews, by_sample),
        *agreement_sentences(reviews, by_sample),
        *weighted_sentences(five, forty),
        *evaluability_sentences(reviews),
    )


def sampling_sentences(reviews: Sequence[Review], by_sample: BySample) -> tuple[Row, ...]:
    per_model = Counter(review.model for review in reviews)
    selected = Counter(review.design_cell.selected for review in by_sample[FIVE_PASSAGE])
    ratings = sum(len(review.ratings) for review in reviews)
    *listed, last = (f"{MODEL_NAMES[model]} ({per_model[model]})" for model in MODELS)
    listed_models = ", ".join(listed)
    return (
        sentence(
            "sample_per_model",
            f"{listed_models}, and {last}",
            {model: per_model[model] for model in MODELS},
        ),
        sentence("ratings", f"{ratings} ratings", {"ratings": ratings}),
        Row(
            key={Column.SENTENCE: "five_passage_selection"},
            printed={outcome: str(selected[outcome]) for outcome in Outcome},
            saved={outcome: selected[outcome] for outcome in Outcome},
        ),
    )


def agreement_sentences(reviews: Sequence[Review], by_sample: BySample) -> tuple[Row, ...]:
    agreed = reviewer_agreement(reviews)
    four_label, same = agreed.four_label, agreed.same
    four_label_percent = latex.percent(four_label.estimate)
    same_percent = latex.percent(same.estimate)
    same_lower, same_upper = latex.percent(same.ci_lower), latex.percent(same.ci_upper)
    chance = latex.percent(chance_agreement(agreed.binary).chance)
    five, forty = (
        latex.percent(judge_confusion(by_sample[sample]).accuracy()) for sample in SAMPLES
    )
    return (
        sentence(
            "four_label_agreement",
            (f"{four_label.successes} of {four_label.total} statements ({four_label_percent}\\%)"),
            {},
        ),
        sentence("binary_agreement", f"{same_percent}\\% of the statements", {}),
        sentence(
            "binary_agreement_counts",
            f"{same.successes} of {same.total}, 95\\% CI {same_lower}--{same_upper}\\%",
            {},
        ),
        sentence("binary_chance", f"against {chance}\\% expected", {}),
        sentence(
            "judge_agreement",
            (
                f"agreed with {five}\\% in the five-passage assessment "
                f"and {forty}\\% in the forty-passage"
            ),
            {},
        ),
    )


def weighted_sentences(five: Weighted, forty: Weighted) -> tuple[Row, ...]:
    false_positive_rate = forty.confusion.false_positive_rate()
    false_negative_rate = forty.confusion.false_negative_rate()
    false_positive_cell = complement(false_positive_rate, forty.specificity)
    false_negative_cell = complement(false_negative_rate, forty.sensitivity)
    five_sensitivity = interval_cell(five.sensitivity, ci_label=NAMED_CI)
    five_specificity = interval_cell(five.specificity, ci_label=UNNAMED_CI)
    forty_sensitivity = interval_cell(forty.sensitivity, ci_label=UNNAMED_CI)
    forty_specificity = interval_cell(forty.specificity, ci_label=UNNAMED_CI)
    return (
        sentence(
            "forty_passage_false_positive_rate",
            f"{false_positive_cell} of faithful",
            {"estimate": false_positive_rate},
        ),
        sentence(
            "forty_passage_false_negative_rate",
            f"{false_negative_cell} of unfaithful",
            {"estimate": false_negative_rate},
        ),
        sentence(
            "five_passage_sensitivity",
            f"{five_sensitivity} of unfaithful",
            interval_saved(five.sensitivity),
        ),
        sentence(
            "five_passage_specificity",
            f"{five_specificity} of faithful",
            interval_saved(five.specificity),
        ),
        sentence(
            "forty_passage_sensitivity",
            f"{forty_sensitivity} of unfaithful",
            interval_saved(forty.sensitivity),
        ),
        sentence(
            "forty_passage_specificity",
            f"{forty_specificity} of faithful",
            interval_saved(forty.specificity),
        ),
    )


def complement(rate: float, complement_of: Estimate) -> str:
    estimate = latex.percent(rate)
    ci_lower = latex.percent(1 - complement_of.ci_upper)
    ci_upper = latex.percent(1 - complement_of.ci_lower)
    return f"{estimate}\\% ({ci_lower}--{ci_upper}\\%)"


def evaluability_sentences(reviews: Sequence[Review]) -> tuple[Row, ...]:
    concordant = [review for review in reviews if review.concordant is not None]
    table = evaluability_table(concordant)
    agreement = proportion(table.rejected_not_evaluable + table.accepted_evaluable, len(concordant))
    kappa = table.kappa()
    interval = bootstrap_interval(
        stratum_groups(concordant, key=review_sample, order=task_order),
        lambda sample: evaluability_table(sample).kappa(),
    )
    rejected: dict[str, float] = {
        sample: sum(not review.evaluable for review in reviews if review.sample == sample)
        for sample in SAMPLES
    }
    counts = set(rejected.values())
    assert len(counts) == 1, f"samples differ in rejected statements: {rejected}"
    (rejected_per_sample,) = counts
    agreement_cell = counted_interval(agreement)
    estimate = latex.percent(agreement.estimate)
    ci_lower, ci_upper = latex.percent(agreement.ci_lower), latex.percent(agreement.ci_upper)
    confirmed_not_evaluable = table.rejected_not_evaluable
    rejected_total = sum(rejected.values())
    return (
        sentence(
            "evaluability_agreement",
            f"{agreement.successes} of {agreement.total} statements ({agreement_cell})",
            proportion_saved("agreement", agreement),
        ),
        sentence(
            "evaluability_agreement_appendix",
            (
                f"Agreement was {agreement.successes} of {agreement.total} "
                f"({estimate}\\%, 95\\% CI {ci_lower}--{ci_upper}\\%)"
            ),
            {},
        ),
        sentence(
            "kappa",
            (
                f"$\\kappa={kappa:.2f}$ (95\\% bootstrap CI "
                f"{interval.ci_lower:.2f}--{interval.ci_upper:.2f})"
            ),
            {"kappa": kappa, "ci_lower": interval.ci_lower, "ci_upper": interval.ci_upper},
        ),
        sentence(
            "rejected_per_sample",
            f"Each sample included {rejected_per_sample} rejected statements",
            rejected,
        ),
        sentence("rejected_confirmed", f"{confirmed_not_evaluable} of the {rejected_total}", {}),
    )
