from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from confabulation.replies import Complete, filled, read_prompt

GENERATION_TOKENS_MAX: Final = 500


class Condition(StrEnum):
    BASELINE = "baseline"
    GENERIC = "generic"
    TAXONOMY_ALIGNED = "taxonomy_aligned"
    VERBOSE_TAXONOMY_ALIGNED = "verbose_taxonomy_aligned"
    GENERIC_RECOMBINATION = "generic_recombination"
    GENERIC_INJECTION = "generic_injection"
    GENERIC_UNWARRANTED_DEDUCTION = "generic_unwarranted_deduction"


@dataclass(frozen=True, slots=True, kw_only=True)
class Answerer:
    template: str
    complete: Complete

    async def answer(self, question: str, passages: Sequence[str]) -> str:
        return await self.complete(generation_prompt(self.template, question, passages))


def read_generation_prompt(condition: Condition) -> str:
    baseline = read_prompt("generation.txt")
    if condition is Condition.BASELINE:
        return baseline
    return baseline + read_prompt("mitigation", f"{condition}.txt")


def generation_prompt(template: str, question: str, passages: Sequence[str]) -> str:
    return filled(template, {"context": context_as_measured(passages), "query": question})


def context_as_measured(passages: Sequence[str]) -> str:
    return repr(list(passages))
