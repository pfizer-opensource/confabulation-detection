from typing import Final

from confabulation.dataset import ModelId, Subtype
from confabulation.subtyping import (
    Category,
    Matches,
    SubtypingAgreement,
    subtype_distribution,
    subtyping_agreement,
)
from reproduce import latex
from reproduce.study import (
    BASELINE,
    BOOTSTRAP_MODELS,
    SAVED_DIGITS,
    TOTAL,
    Column,
    Pooled,
    Row,
    Study,
    SubtypingSet,
    SubtypingSetName,
    Table,
    sentence,
)

ACCURACY_SUBTYPES: Final = (
    Subtype.INJECTION,
    Subtype.IN_PASSAGE_RECOMBINATION,
    Subtype.CROSS_PASSAGE_RECOMBINATION,
    Subtype.SUPPORTED,
)
SHARE_DIGITS: Final = 1


def tables(study: Study) -> list[Table]:
    gold, synthetic = (
        subtyping_agreement(subtyping_set.references, subtyping_set.assignments)
        for subtyping_set in (
            study.subtyping_sets[SubtypingSetName.GOLD],
            study.subtyping_sets[SubtypingSetName.SYNTHETIC],
        )
    )
    return [
        Table(
            name="subtype-distribution",
            rows=tuple(
                row for model in BOOTSTRAP_MODELS for row in distribution_rows(study, model)
            ),
        ),
        Table(
            name="subtyping-accuracy",
            rows=(
                *(
                    accuracy_row(subtype, gold.by_subtype[subtype], synthetic.by_subtype[subtype])
                    for subtype in ACCURACY_SUBTYPES
                ),
                accuracy_row(Pooled.ALL, gold.pooled, synthetic.pooled),
            ),
        ),
        Table(
            name="subtyping-accuracy-in-text",
            rows=accuracy_sentences(study.subtyping_sets[SubtypingSetName.GOLD], gold, synthetic),
        ),
    ]


def distribution_rows(study: Study, model: ModelId) -> list[Row]:
    distribution = subtype_distribution(study.run(model, BASELINE).answers)
    injection = distribution[Subtype.INJECTION]
    in_passage = distribution[Subtype.IN_PASSAGE_RECOMBINATION]
    cross_passage = distribution[Subtype.CROSS_PASSAGE_RECOMBINATION]
    unfaithful = injection + in_passage + cross_passage

    def count_cell(count: int) -> str:
        percent = latex.count_percent_half_up(count, unfaithful, digits=SHARE_DIGITS)
        return f"{count} ({percent}\\%)"

    cells: dict[str, str] = {
        Category.INJECTION: count_cell(injection),
        Category.RECOMBINATION: latex.bold(count_cell(in_passage + cross_passage)),
        Subtype.IN_PASSAGE_RECOMBINATION: count_cell(in_passage),
        Subtype.CROSS_PASSAGE_RECOMBINATION: count_cell(cross_passage),
        TOTAL: latex.bold(str(unfaithful)),
    }
    return [
        Row(
            key={Column.MODEL: model, Column.CATEGORY: category},
            printed={"Count (share)": cell},
            saved={},
        )
        for category, cell in cells.items()
    ]


def accuracy_row(subtype: Subtype | Pooled, gold: Matches, synthetic: Matches) -> Row:
    return Row(
        key={Column.SUBTYPE: subtype},
        printed={"Gold set": matched_cell(gold), "Synthetic set": matched_cell(synthetic)},
        saved={
            "gold_matched": gold.matched,
            "gold_runs": gold.runs,
            "synthetic_matched": synthetic.matched,
            "synthetic_runs": synthetic.runs,
        },
    )


def matched_cell(matches: Matches) -> str:
    percent = latex.count_percent_half_up(matches.matched, matches.runs, digits=SHARE_DIGITS)
    return f"{matches.matched} of {matches.runs} ({percent}\\%)"


def accuracy_sentences(
    gold_set: SubtypingSet, gold: SubtypingAgreement, synthetic: SubtypingAgreement
) -> tuple[Row, ...]:
    pooled = gold.pooled
    pooled_percent = latex.percent(pooled.share())
    repeat_shares = [matches.share() for matches in gold.by_repeat.values()]
    repeats = latex.number_word(len(gold.by_repeat))
    lowest, highest = latex.percent(min(repeat_shares)), latex.percent(max(repeat_shares))
    gold_flag = gold.unwarranted_deduction.share()
    synthetic_flag = synthetic.unwarranted_deduction.share()
    gold_flag_percent = latex.percent(gold_flag)
    synthetic_flag_percent = latex.percent(synthetic_flag)
    statements = len(gold_set.references)
    return (
        sentence(
            "gold_set_size",
            f"On a gold standard human-annotated set of {statements} statements",
            {"statements": statements},
        ),
        sentence(
            "gold_agreement",
            (
                "assigned the gold subtyping outcome in "
                f"{pooled.matched} of {pooled.runs} runs ({pooled_percent}\\%, "
                f"{repeats} repeats, {lowest}--{highest}\\% per repeat)"
            ),
            {
                f"repeat_{repeat}_{field}": value
                for repeat, matches in gold.by_repeat.items()
                for field, value in (("matched", matches.matched), ("runs", matches.runs))
            },
        ),
        sentence(
            "deduction_flag_agreement",
            (
                "The potentially unwarranted deduction flag agreed in "
                f"{gold_flag_percent}\\% of the gold runs and in "
                f"{synthetic_flag_percent}\\% of the synthetic statements"
            ),
            {
                "gold": round(gold_flag, SAVED_DIGITS),
                "synthetic": round(synthetic_flag, SAVED_DIGITS),
            },
        ),
    )
