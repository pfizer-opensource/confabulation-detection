from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from typing import Final

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from confabulation.dataset import ConditionId, ModelId, Subtype
from confabulation.files import write_atomically
from reproduce import latex
from reproduce.ablation import COLOR_SCALE, Effect
from reproduce.mitigation import FIGURE_CATEGORIES, PER_SCALE, RATE_SCALE, Outline
from reproduce.sections import (
    HEAD_ABLATION_FIGURE,
    OVERALL_MITIGATION_FIGURE,
    PER_TYPE_FIGURE,
    SINGLE_RULE_FIGURE,
    SUBTYPE_RANK_FIGURE,
    built_tables,
)
from reproduce.study import (
    BASELINE,
    BOOTSTRAP_MODELS,
    FIGURE_JITTER_SEED,
    FOLD_ENRICHMENT_DISPLAY_MIN,
    GENERIC,
    GENERIC_INJECTION,
    GENERIC_RECOMBINATION,
    GENERIC_UNWARRANTED_DEDUCTION,
    MODEL_NAMES,
    OVERALL_FIGURE_CONDITIONS,
    PER_TYPE_FIGURE_CONDITIONS,
    ROOT,
    SINGLE_RULES,
    TAXONOMY_ALIGNED,
    TOTAL,
    VERBOSE_TAXONOMY_ALIGNED,
    Column,
    Row,
    RowKey,
    Table,
    generator,
    read_study,
)

FIGURES: Final = ROOT / "build" / "figures"
OVERALL_LABELS: Final = {
    BASELINE: "Baseline",
    GENERIC: "General",
    TAXONOMY_ALIGNED: "Taxonomy",
    VERBOSE_TAXONOMY_ALIGNED: "Verbose taxonomy",
}
CONDITION_LABELS: Final = {
    BASELINE: "Baseline",
    GENERIC: "General\ninstruction",
    GENERIC_RECOMBINATION: "Rule 1\ntargets\nrecombination",
    GENERIC_INJECTION: "Rule 2\ntargets\ninjection",
    GENERIC_UNWARRANTED_DEDUCTION: "Rule 3\ntargets\nunwarranted\ndeduction",
}
SUBTYPE_NAMES: Final = {
    Subtype.INJECTION: "Injection",
    Subtype.IN_PASSAGE_RECOMBINATION: "In-passage recombination",
    Subtype.CROSS_PASSAGE_RECOMBINATION: "Cross-passage recombination",
}
SUBTYPE_HEADERS: Final = {
    Subtype.INJECTION: "Inj",
    Subtype.IN_PASSAGE_RECOMBINATION: "I-p Rec",
    Subtype.CROSS_PASSAGE_RECOMBINATION: "C-p Rec",
}
CATEGORY_NAMES: Final = dict(zip(FIGURE_CATEGORIES, ("Injection", "Recombination"), strict=True))
INJECTION_BLUE: Final = "#2f5e8c"
RECOMBINATION_TEAL: Final = "#2e8073"
SUBTYPE_COLORS: Final = {
    Subtype.INJECTION: INJECTION_BLUE,
    Subtype.IN_PASSAGE_RECOMBINATION: "#8cc2b8",
    Subtype.CROSS_PASSAGE_RECOMBINATION: RECOMBINATION_TEAL,
}
CATEGORY_COLORS: Final = dict(
    zip(FIGURE_CATEGORIES, (INJECTION_BLUE, RECOMBINATION_TEAL), strict=True)
)
SUBTYPE_TEXT: Final = {
    Subtype.INJECTION: "#ffffff",
    Subtype.IN_PASSAGE_RECOMBINATION: "#1f2430",
    Subtype.CROSS_PASSAGE_RECOMBINATION: "#ffffff",
}
PROMPT_COLORS: Final = {
    BASELINE: "#c9cfd8",
    GENERIC: "#9aa1ac",
    TAXONOMY_ALIGNED: INJECTION_BLUE,
    VERBOSE_TAXONOMY_ALIGNED: RECOMBINATION_TEAL,
}
EFFECT_TITLES: Final = {
    Effect.CORRECTION: "Ablation corrects an unfaithful statement",
    Effect.INTRODUCTION: "Ablation makes a faithful statement unfaithful",
}
SINGLE_RULE_CONDITIONS: Final = (GENERIC, *SINGLE_RULES)
RATE_LABEL: Final = f"Unfaithful statements per {RATE_SCALE:,} statements"
BAR_WIDTH: Final = 0.20
HEAD_LABEL_X: Final = -0.82
RANK_COLORS: Final = "YlGnBu_r"
ENRICHMENT_COLORS: Final = "OrRd"
SUBTYPE_SPACING: Final = 1.2
HEADER_Y: Final = -1.5

type Tables = Mapping[str, Table]


@dataclass(frozen=True, slots=True, kw_only=True)
class IndexedTable:
    table: Table
    by_key: Mapping[RowKey, Row]

    def row(self, key: Mapping[Column, str]) -> Row:
        found = self.by_key.get(frozenset(key.items()))
        if found is None:
            raise MissingRowError(self.table.name, key)
        return found


class MissingRowError(Exception):
    def __init__(self, table: str, key: Mapping[Column, str]) -> None:
        self.table: str = table
        self.key: dict[Column, str] = dict(key)
        super().__init__(f"{table}: no row with key {self.key}")


def main() -> None:
    tables = built_tables(read_study())
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, draw in DRAWINGS.items():
        write_atomically(FIGURES / f"{name}.pdf", rendered(draw(tables)))


def rendered(figure: Figure) -> bytes:
    buffer = BytesIO()
    figure.savefig(buffer, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    return buffer.getvalue()


def indexed(tables: Tables, name: str) -> IndexedTable:
    table = tables[name]
    return IndexedTable(table=table, by_key=table.by_key())


def panel_grid(figure: Figure, rows: int, columns: int, *, share_y: bool) -> list[list[Axes]]:
    first = figure.add_subplot(rows, columns, 1)
    panels = [first] + [
        figure.add_subplot(rows, columns, position, sharey=first if share_y else None)
        for position in range(2, rows * columns + 1)
    ]
    return [panels[start : start + columns] for start in range(0, rows * columns, columns)]


def tidy(axes: Axes) -> None:
    axes.spines[["top", "right"]].set_visible(False)
    axes.yaxis.grid(visible=True, color="0.85", linewidth=0.8)
    axes.set_axisbelow(True)


def overall_mitigation(tables: Tables) -> Figure:
    table = indexed(tables, OVERALL_MITIGATION_FIGURE)
    figure = Figure(figsize=(8.2, 6.4))
    axes = figure.add_subplot()
    positions = {
        condition: (index - 1.5) * BAR_WIDTH
        for index, condition in enumerate(OVERALL_FIGURE_CONDITIONS)
    }
    tallest = 0.0
    for model_index, model in enumerate(BOOTSTRAP_MODELS):
        bars = {
            condition: table.row({Column.MODEL: model, Column.CONDITION: condition})
            for condition in positions
        }
        for condition, bar in bars.items():
            overall_bar(
                axes, condition, bar, x=model_index + positions[condition], first=model_index == 0
            )
        tallest = max(tallest, *(bar.saved["ci_upper"] for bar in bars.values()))
        tallest = max(tallest, brackets(axes, table.table, model, model_index, positions))
    _ = axes.set_xticks(range(len(BOOTSTRAP_MODELS)))
    _ = axes.set_xticklabels([MODEL_NAMES[model] for model in BOOTSTRAP_MODELS], fontsize=13)
    _ = axes.set_ylabel(RATE_LABEL, fontsize=12)
    _ = axes.set_ylim(0, tallest + 4)
    tidy(axes)
    _ = axes.legend(
        ncol=4, frameon=False, fontsize=12, loc="upper center", bbox_to_anchor=(0.5, 1.10)
    )
    _ = figure.text(0.5, 0.015, latex.significance_legend(), ha="center", fontsize=10)
    return figure


def overall_bar(axes: Axes, condition: ConditionId, bar: Row, *, x: float, first: bool) -> None:
    estimate, lower, upper = (bar.saved[name] for name in ("estimate", "ci_lower", "ci_upper"))
    label = OVERALL_LABELS[condition] if first else None
    _ = axes.bar(x, estimate, BAR_WIDTH, color=PROMPT_COLORS[condition], zorder=3, label=label)
    _ = axes.errorbar(
        x,
        estimate,
        yerr=[[estimate - lower], [upper - estimate]],
        fmt="none",
        color="black",
        capsize=3,
        linewidth=1,
        zorder=4,
    )
    weight = "bold" if condition == TAXONOMY_ALIGNED else "normal"
    _ = axes.text(
        x,
        upper + 0.6,
        bar.printed["value"],
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight=weight,
        color="#333",
    )


def brackets(
    axes: Axes,
    table: Table,
    model: ModelId,
    model_index: int,
    positions: Mapping[ConditionId, float],
) -> float:
    order = {condition: index for index, condition in enumerate(positions)}
    model_rows = [candidate for candidate in table.rows if candidate.key.get(Column.MODEL) == model]
    marked = sorted(
        (
            candidate
            for candidate in model_rows
            if Column.REFERENCE in candidate.key and candidate.printed["stars"] != ""
        ),
        key=lambda candidate: (
            order[ConditionId(candidate.key[Column.REFERENCE])]
            - order[ConditionId(candidate.key[Column.CONDITION])],
            order[ConditionId(candidate.key[Column.REFERENCE])],
        ),
    )
    bottom = (
        max(
            candidate.saved["ci_upper"]
            for candidate in model_rows
            if Column.REFERENCE not in candidate.key
        )
        + 5
    )
    top = bottom
    for level, bracket in enumerate(marked):
        left = model_index + positions[ConditionId(bracket.key[Column.REFERENCE])]
        right = model_index + positions[ConditionId(bracket.key[Column.CONDITION])]
        height = bottom + 4 * level
        _ = axes.plot(
            [left, left, right, right],
            [height, height + 0.8, height + 0.8, height],
            color="#333",
            linewidth=0.9,
            zorder=5,
        )
        _ = axes.text(
            (left + right) / 2,
            height + 0.8,
            bracket.printed["stars"],
            ha="center",
            va="bottom",
            fontsize=12,
            color="#333",
        )
        top = height + 5
    return top


def per_type(tables: Tables) -> Figure:
    table = indexed(tables, PER_TYPE_FIGURE)
    figure = Figure(figsize=(13, 5.2))
    (panels,) = panel_grid(figure, 1, len(BOOTSTRAP_MODELS), share_y=True)
    tallest = 0.0
    for axes, model in zip(panels, BOOTSTRAP_MODELS, strict=True):
        x = list(range(len(PER_TYPE_FIGURE_CONDITIONS)))
        stacked_bars(axes, table, model, x)
        for position, condition in zip(x, PER_TYPE_FIGURE_CONDITIONS, strict=True):
            total = table.row(
                {Column.MODEL: model, Column.CONDITION: condition, Column.SUBTYPE: TOTAL}
            )
            _ = axes.text(
                position,
                total.saved[PER_SCALE] * 1.01,
                total.printed["value"],
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
            )
            tallest = max(tallest, total.saved[PER_SCALE])
        _ = axes.set_xticks(x)
        _ = axes.set_xticklabels(
            [CONDITION_LABELS[condition] for condition in PER_TYPE_FIGURE_CONDITIONS]
        )
        axes.tick_params(axis="x", labelsize=10)
        _ = axes.set_title(MODEL_NAMES[model], fontsize=13, fontweight="bold")
        tidy(axes)
    _ = panels[0].set_ylim(0, tallest * 1.1)
    _ = panels[0].set_ylabel(RATE_LABEL, fontsize=12)
    handles = [
        Patch(facecolor=SUBTYPE_COLORS[subtype], label=name)
        for subtype, name in SUBTYPE_NAMES.items()
    ]
    _ = figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=len(handles),
        frameon=False,
        fontsize=12,
    )
    return figure


def stacked_bars(axes: Axes, table: IndexedTable, model: ModelId, x: Sequence[int]) -> None:
    bottom = [0.0] * len(PER_TYPE_FIGURE_CONDITIONS)
    for subtype, name in SUBTYPE_NAMES.items():
        segments = [
            table.row({Column.MODEL: model, Column.CONDITION: condition, Column.SUBTYPE: subtype})
            for condition in PER_TYPE_FIGURE_CONDITIONS
        ]
        heights = [segment.saved[PER_SCALE] for segment in segments]
        _ = axes.bar(
            x, heights, 0.6, bottom=bottom, color=SUBTYPE_COLORS[subtype], label=name, zorder=3
        )
        for position, height, base, segment in zip(x, heights, bottom, segments, strict=True):
            _ = axes.text(
                position,
                base + height / 2,
                segment.printed["value"],
                ha="center",
                va="center",
                fontsize=11,
                color=SUBTYPE_TEXT[subtype],
            )
        bottom = [base + height for base, height in zip(bottom, heights, strict=True)]


def per_rule_effect(tables: Tables) -> Figure:
    table = indexed(tables, SINGLE_RULE_FIGURE)
    width = 0.34
    figure = Figure(figsize=(13, 4.8))
    (panels,) = panel_grid(figure, 1, len(BOOTSTRAP_MODELS), share_y=True)
    ends: list[float] = []
    for axes, model in zip(panels, BOOTSTRAP_MODELS, strict=True):
        for condition_index, condition in enumerate(SINGLE_RULE_CONDITIONS):
            for category_index, category in enumerate(CATEGORY_NAMES):
                bar = table.row(
                    {Column.MODEL: model, Column.CONDITION: condition, Column.CATEGORY: category}
                )
                x = condition_index + (category_index - 0.5) * width
                ends.extend(change_bar(axes, bar, CATEGORY_COLORS[category], x=x, width=width))
        _ = axes.axhline(0, color="black", linewidth=0.9, zorder=4)
        _ = axes.set_title(MODEL_NAMES[model], fontsize=13, fontweight="bold")
        _ = axes.set_xticks(range(len(SINGLE_RULE_CONDITIONS)))
        _ = axes.set_xticklabels(
            [CONDITION_LABELS[condition] for condition in SINGLE_RULE_CONDITIONS]
        )
        tidy(axes)
    _ = panels[0].set_ylabel("Change in rate per statement\nagainst the baseline (%)", fontsize=12)
    _ = panels[0].set_ylim(min(ends) - 10, max(*ends, 0.0) + 10)
    handles = [
        Patch(facecolor=CATEGORY_COLORS[category], label=name)
        for category, name in CATEGORY_NAMES.items()
    ]
    handles.append(
        Patch(facecolor="white", edgecolor="black", linewidth=1.6, label="Class the rule targets")
    )
    _ = figure.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        fontsize=12,
        bbox_to_anchor=(0.5, 1.02),
    )
    return figure


def change_bar(axes: Axes, bar: Row, color: str, *, x: float, width: float) -> tuple[float, float]:
    ratio, lower, upper = (bar.saved[name] for name in ("ratio", "ci_lower", "ci_upper"))
    change = (ratio - 1) * 100
    outline = "black" if bar.printed["outline"] == Outline.TARGET else "none"
    _ = axes.bar(
        x,
        change,
        width,
        color=color,
        zorder=3,
        edgecolor=outline,
        linewidth=1.6,
    )
    _ = axes.errorbar(
        x,
        change,
        yerr=[[(ratio - lower) * 100], [(upper - ratio) * 100]],
        color="black",
        capsize=3,
        linewidth=1,
        zorder=4,
    )
    tip = (lower - 1) * 100 if change < 0 else (upper - 1) * 100
    if bar.printed["stars"] != "":
        _ = axes.text(
            x,
            tip + (-3 if change < 0 else 3),
            bar.printed["stars"],
            ha="center",
            va="top" if change < 0 else "bottom",
            fontsize=10,
        )
    return (lower - 1) * 100, (upper - 1) * 100


def head_ablation(tables: Tables) -> Figure:
    table = indexed(tables, HEAD_ABLATION_FIGURE)
    figure = Figure(figsize=(11, 8.6))
    grid = panel_grid(figure, len(EFFECT_TITLES), len(BOOTSTRAP_MODELS), share_y=False)
    rng = generator(FIGURE_JITTER_SEED)
    for row_index, (effect, title) in enumerate(EFFECT_TITLES.items()):
        for column, model in enumerate(BOOTSTRAP_MODELS):
            axes = grid[row_index][column]
            heads = [
                candidate.saved
                for candidate in table.table.rows
                if candidate.key.get(Column.MODEL) == model
                and candidate.key.get(Column.EFFECT) == effect
                and Column.HEAD in candidate.key
            ]
            panel = table.row({Column.MODEL: model, Column.EFFECT: effect})
            head_panel(axes, heads, panel, rng)
            heading = f"{MODEL_NAMES[model]}\n{title}" if row_index == 0 else title
            _ = axes.set_title(heading, fontsize=11)
            if column == 0:
                _ = axes.set_ylabel("Flips per ablated statement", fontsize=10)
    handles, labels = grid[0][0].get_legend_handles_labels()
    _ = figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, -0.02),
    )
    return figure


def head_panel(
    axes: Axes, heads: Sequence[Mapping[str, float]], panel: Row, rng: np.random.Generator
) -> None:
    x = np.array([head["changed"] / head["ablated"] for head in heads], dtype=np.float64)
    y = np.array([head["flips"] / head["ablated"] for head in heads], dtype=np.float64)
    significant = np.array([head["significant"] == 1 for head in heads], dtype=np.bool_)
    x_limit, y_limit = float(x.max()) * 1.05, float(y.max()) * 1.1
    x_shown = np.clip(x + rng.uniform(-0.008, 0.008, size=x.size) * x_limit, 0, x_limit)
    jitter = np.clip(y + rng.uniform(-0.002, 0.002, size=y.size) * y_limit, 0, y_limit)
    y_shown = np.where(np.equal(y, 0), 0.0, jitter).astype(np.float64)
    _ = axes.scatter(
        x_shown[~significant],
        y_shown[~significant],
        s=9,
        color="0.65",
        alpha=0.4,
        linewidths=0,
        zorder=2,
        label="Other heads",
    )
    _ = axes.scatter(
        x_shown[significant],
        y_shown[significant],
        s=28,
        color=INJECTION_BLUE,
        alpha=0.55,
        edgecolor="black",
        linewidths=0.5,
        zorder=3,
        label="Significant before conditioning",
    )
    rate = panel.saved["conditioned_rate"]
    _ = axes.plot(
        [0, x_limit],
        [0, rate * x_limit],
        "--",
        color=RECOMBINATION_TEAL,
        linewidth=1.4,
        zorder=4,
        label="Same rate after a change for every head",
    )
    _ = axes.set_xlim(0, x_limit)
    _ = axes.set_ylim(0, y_limit)
    _ = axes.text(
        0.03,
        0.95,
        panel.printed["annotation"],
        transform=axes.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=RECOMBINATION_TEAL,
    )
    _ = axes.set_xlabel("Share of ablations that changed the contested text", fontsize=10)
    tidy(axes)


def subtype_rank_enrichment(tables: Tables) -> Figure:
    table = indexed(tables, SUBTYPE_RANK_FIGURE)
    scale = table.row({Column.SCALE: COLOR_SCALE})
    shown = {
        model: sorted(
            (
                candidate
                for candidate in table.table.rows
                if candidate.key.get(Column.MODEL) == model
            ),
            key=lambda candidate: (-candidate.saved["fold_enrichment"], candidate.printed["head"]),
        )
        for model in BOOTSTRAP_MODELS
    }
    empty = [model for model, rows in shown.items() if len(rows) == 0]
    assert len(empty) == 0, f"no head of {empty} is above the display minimum"
    rows_max = max(len(rows) for rows in shown.values())
    figure = Figure(figsize=(13, max(7, (rows_max + 1) * 0.42 + 1.85)))
    (panels,) = panel_grid(figure, 1, len(BOOTSTRAP_MODELS), share_y=False)
    rank_norm = LogNorm(vmin=1, vmax=scale.saved["rank_max"])
    enrichment_norm = Normalize(
        vmin=FOLD_ENRICHMENT_DISPLAY_MIN, vmax=scale.saved["enrichment_max"]
    )
    for axes, model in zip(panels, BOOTSTRAP_MODELS, strict=True):
        rank_panel(axes, shown[model], rank_norm, enrichment_norm, title=MODEL_NAMES[model])
        _ = axes.set_ylim(rows_max - 0.5, -3.2)
    figure.subplots_adjust(left=0.035, right=0.865, top=0.94, bottom=0.12, wspace=0.06)
    rank_bar = figure.colorbar(
        ScalarMappable(norm=rank_norm, cmap=RANK_COLORS),
        cax=figure.add_axes((0.91, 0.55, 0.014, 0.32)),
    )
    rank_bar.set_label("Rank within subtype", fontsize=10)
    enrichment_bar = figure.colorbar(
        ScalarMappable(norm=enrichment_norm, cmap=ENRICHMENT_COLORS),
        cax=figure.add_axes((0.91, 0.16, 0.014, 0.29)),
    )
    enrichment_bar.set_label("Fold-enrichment", fontsize=10)
    return figure


def rank_panel(
    axes: Axes,
    rows: Sequence[Row],
    rank_norm: LogNorm,
    enrichment_norm: Normalize,
    *,
    title: str,
) -> None:
    positions = {subtype: index * SUBTYPE_SPACING for index, subtype in enumerate(SUBTYPE_HEADERS)}
    enrichment_x = max(positions.values()) + 1.5
    _ = axes.text(
        (HEAD_LABEL_X + enrichment_x) / 2,
        -2.5,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
    )
    for index, ranked in enumerate(rows):
        for subtype, x in positions.items():
            rank_cell(axes, ranked, subtype, rank_norm, at=(x, index))
        enrichment_cell(axes, ranked, enrichment_norm, x=enrichment_x, y=index)
    rank_headers(axes, positions, enrichment_x)
    _ = axes.set_xlim(-2, enrichment_x + 0.75)
    _ = axes.axis("off")


def rank_cell(
    axes: Axes, ranked: Row, subtype: Subtype, rank_norm: LogNorm, *, at: tuple[float, int]
) -> None:
    x, y = at
    best = ranked.saved[f"best_{subtype}"] == 1
    color = colormaps[RANK_COLORS](rank_norm(ranked.saved[f"rank_{subtype}"]))
    _ = axes.add_patch(
        Rectangle((x - 0.55, y - 0.5), 1.1, 1, facecolor=color, edgecolor="white", linewidth=1)
    )
    text = "white" if best else "black"
    _ = axes.text(
        x,
        y - 0.18,
        ranked.printed[f"rank_{subtype}"],
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold" if best else "normal",
        color=text,
    )
    _ = axes.text(
        x,
        y + 0.25,
        ranked.printed[f"counts_{subtype}"],
        ha="center",
        va="center",
        fontsize=8,
        color=text,
    )


def enrichment_cell(
    axes: Axes, ranked: Row, enrichment_norm: Normalize, *, x: float, y: int
) -> None:
    color = colormaps[ENRICHMENT_COLORS](enrichment_norm(ranked.saved["fold_enrichment"]))
    _ = axes.add_patch(
        Rectangle((x - 0.6, y - 0.5), 1.2, 1, facecolor=color, edgecolor="white", linewidth=1)
    )
    _ = axes.text(x, y, ranked.printed["fold_enrichment"], ha="center", va="center", fontsize=9.5)
    head = ranked.key[Column.HEAD]
    _ = axes.text(
        HEAD_LABEL_X, y, f"({head})", ha="right", va="center", fontsize=9.5, family="monospace"
    )


def rank_headers(axes: Axes, positions: Mapping[Subtype, float], enrichment_x: float) -> None:
    for subtype, x in positions.items():
        _ = axes.text(
            x,
            HEADER_Y,
            SUBTYPE_HEADERS[subtype],
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    _ = axes.text(
        HEAD_LABEL_X,
        HEADER_Y,
        "Head\n(layer, head)",
        ha="right",
        va="center",
        fontsize=8.5,
        fontweight="bold",
    )
    _ = axes.text(
        enrichment_x,
        HEADER_Y,
        "Fold-\nenrichment",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
    )


DRAWINGS: Final[dict[str, Callable[[Tables], Figure]]] = {
    "hallucination-mitigation": overall_mitigation,
    "hallucination-mitigation-ablation": per_rule_effect,
    "hallucination-mitigation-per-type": per_type,
    "head-ablation": head_ablation,
    "subtype-rank-enrichment": subtype_rank_enrichment,
}


if __name__ == "__main__":
    main()
