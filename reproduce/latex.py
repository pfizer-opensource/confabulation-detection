from decimal import ROUND_HALF_UP, Decimal
from typing import Final

from confabulation.dataset import Head
from confabulation.statistics import SIGNIFICANCE_LEVEL, RateRatio

SIGNIFICANCE_STARS: Final = ((0.001, "***"), (0.01, "**"), (SIGNIFICANCE_LEVEL, "*"))
PROBABILITY_PRINTED_MIN: Final = 0.001
PERCENT_DIGITS: Final = 1
HUNDRED_PERCENT: Final = Decimal(100)
NUMBER_WORDS: Final = (
    "no",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
)


def ratio_cells(ratio: RateRatio, q_value: float) -> tuple[str, str, str]:
    return (
        estimate(ratio.ratio, ci_lower=ratio.ci_lower, ci_upper=ratio.ci_upper),
        probability(ratio.p_value),
        q_cell(q_value),
    )


def q_cell(q_value: float) -> str:
    printed = probability(q_value)
    return bold(printed) if significant(q_value) else printed


def significant(q_value: float) -> bool:
    return q_value < SIGNIFICANCE_LEVEL


def ratio_in_text(ratio: RateRatio) -> dict[str, str]:
    return {
        "ratio": f"{ratio.ratio:.2f}",
        "interval": f"{ratio.ci_lower:.2f}--{ratio.ci_upper:.2f}",
    }


def estimate(value: float, *, ci_lower: float, ci_upper: float) -> str:
    return f"{value:.2f} ({ci_lower:.2f}--{ci_upper:.2f})"


def percent(share: float) -> str:
    printed = share_percent_half_even(share, digits=PERCENT_DIGITS)
    return "100" if printed == "100.0" else printed


def share_percent_half_even(share: float, *, digits: int) -> str:
    percent = 100 * share
    return f"{percent:.{digits}f}"


def count_percent_half_up(count: int, total: int, *, digits: int) -> str:
    step = Decimal(1).scaleb(-digits)
    rounded = (Decimal(100 * count) / Decimal(total)).quantize(step, ROUND_HALF_UP)
    return "100" if rounded == HUNDRED_PERCENT else str(rounded)


def probability(value: float) -> str:
    if PROBABILITY_PRINTED_MIN <= value:
        return f"{value:.3f}"
    mantissa, exponent = f"{value:.1e}".split("e")
    power = int(exponent)
    return f"${mantissa}\\times10^{{{power}}}$"


def bold(cell: str) -> str:
    if cell.startswith("$"):
        inner = cell[1:-1]
        return f"$\\boldsymbol{{{inner}}}$"
    return f"\\textbf{{{cell}}}"


def significance_stars(q_value: float) -> str:
    return next((stars for threshold, stars in SIGNIFICANCE_STARS if q_value < threshold), "")


def significance_legend() -> str:
    return "   ".join(f"{stars} q < {threshold}" for threshold, stars in SIGNIFICANCE_STARS[::-1])


def thousands(number: int) -> str:
    return f"{number:,}".replace(",", "{,}")


def number_word(count: int) -> str:
    assert 0 <= count < len(NUMBER_WORDS), f"no word for {count}"
    return NUMBER_WORDS[count]


def head_cell(ablated: Head, *, separator: str) -> str:
    return f"$({head_text(ablated, separator=separator)})$"


def head_text(ablated: Head, *, separator: str) -> str:
    layer, index = ablated
    return f"{layer}{separator}{index}"
