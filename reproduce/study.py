import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Final

import numpy as np
from pydantic import BaseModel, ConfigDict

from confabulation.dataset import (
    REVIEWS_MAX,
    SUBTYPE_ASSIGNMENTS_MAX,
    SUBTYPING_TASKS_MAX,
    Ablation,
    ConditionId,
    ModelId,
    QuestionId,
    Review,
    Run,
    SampleId,
    SubtypeAssignment,
    SubtypeReference,
    normalized,
    read_ablation,
    read_json_lines,
    read_questions,
    read_runs,
)
from confabulation.generation import Condition
from confabulation.statistics import (
    Counts,
    Estimate,
    Proportion,
    RateRatio,
    bootstrap_resamples,
    q_values,
)

REPRODUCE: Final = Path(__file__).parent
ROOT: Final = REPRODUCE.parent
DATA: Final = ROOT / "data"
EXPECTED: Final = REPRODUCE / "expected"
QUESTIONS_FILE: Final = "questions.jsonl"
REVIEWS_FILE: Final = "reviews.jsonl"
BASELINE: Final = ConditionId(Condition.BASELINE)
GENERIC: Final = ConditionId(Condition.GENERIC)
TAXONOMY_ALIGNED: Final = ConditionId(Condition.TAXONOMY_ALIGNED)
VERBOSE_TAXONOMY_ALIGNED: Final = ConditionId(Condition.VERBOSE_TAXONOMY_ALIGNED)
GENERIC_RECOMBINATION: Final = ConditionId(Condition.GENERIC_RECOMBINATION)
GENERIC_INJECTION: Final = ConditionId(Condition.GENERIC_INJECTION)
GENERIC_UNWARRANTED_DEDUCTION: Final = ConditionId(Condition.GENERIC_UNWARRANTED_DEDUCTION)
MITIGATIONS: Final = (
    GENERIC,
    TAXONOMY_ALIGNED,
    VERBOSE_TAXONOMY_ALIGNED,
    GENERIC_RECOMBINATION,
    GENERIC_INJECTION,
    GENERIC_UNWARRANTED_DEDUCTION,
)
LLAMA: Final = ModelId("llama_3_1_8b")
QWEN: Final = ModelId("qwen3_8b")
GEMINI: Final = ModelId("gemini_3_5_flash")
MODEL_NAMES: Final = {LLAMA: "Llama 3.1", QWEN: "Qwen3", GEMINI: "Gemini 3.5 Flash"}
BOOTSTRAP_SEED: Final = 20260928
BOOTSTRAP_RESAMPLES: Final = 10_000
BOOTSTRAP_MODELS: Final = (LLAMA, QWEN)
MODELS: Final = (LLAMA, QWEN, GEMINI)
RATE_RATIO_COMPARISONS: Final = (
    (GENERIC, BASELINE),
    (TAXONOMY_ALIGNED, BASELINE),
    (VERBOSE_TAXONOMY_ALIGNED, BASELINE),
    (TAXONOMY_ALIGNED, GENERIC),
    (VERBOSE_TAXONOMY_ALIGNED, GENERIC),
    (VERBOSE_TAXONOMY_ALIGNED, TAXONOMY_ALIGNED),
)
INDIVIDUAL_EFFECT_COMPARISONS: Final = (
    (GENERIC_RECOMBINATION, GENERIC),
    (GENERIC_INJECTION, GENERIC),
    (GENERIC_UNWARRANTED_DEDUCTION, GENERIC),
)
SUBTYPE_COMPARISONS: Final = (
    *((condition, BASELINE) for condition in MITIGATIONS),
    (TAXONOMY_ALIGNED, GENERIC),
    (VERBOSE_TAXONOMY_ALIGNED, GENERIC),
    (GENERIC_RECOMBINATION, GENERIC),
    (GENERIC_INJECTION, GENERIC),
    (GENERIC_UNWARRANTED_DEDUCTION, GENERIC),
    (VERBOSE_TAXONOMY_ALIGNED, TAXONOMY_ALIGNED),
    (GENERIC_INJECTION, GENERIC_RECOMBINATION),
)
PAIRED_BOOTSTRAP_SEED: Final = 20261014
VALIDATION_SEED: Final = 20260713
VALIDATION_RESAMPLES: Final = 10_000
FIVE_PASSAGE: Final = SampleId("five_passage")
FORTY_PASSAGE: Final = SampleId("forty_passage")
SAMPLES: Final = (FIVE_PASSAGE, FORTY_PASSAGE)
SAVED_DIGITS: Final = 4
ABLATION_MODELS: Final = (LLAMA, QWEN)
ABLATION_SEED: Final = 0
ABLATION_PERMUTATIONS: Final = 20_000
SINGLE_RULES: Final = (GENERIC_RECOMBINATION, GENERIC_INJECTION, GENERIC_UNWARRANTED_DEDUCTION)
ALL_SINGLE_RULES: Final = ConditionId("all_single_rules")
SINGLE_RULE_COMPARISONS: Final = (
    *((rule, BASELINE) for rule in SINGLE_RULES),
    (ALL_SINGLE_RULES, BASELINE),
    (GENERIC, BASELINE),
    *((rule, GENERIC) for rule in SINGLE_RULES),
    (ALL_SINGLE_RULES, GENERIC),
    (GENERIC_INJECTION, GENERIC_RECOMBINATION),
)
OVERALL_FIGURE_CONDITIONS: Final = (BASELINE, GENERIC, TAXONOMY_ALIGNED, VERBOSE_TAXONOMY_ALIGNED)
PER_TYPE_FIGURE_CONDITIONS: Final = (BASELINE, GENERIC, *SINGLE_RULES)
FIGURE_JITTER_SEED: Final = 20261008
FOLD_ENRICHMENT_DISPLAY_MIN: Final = 75.0
PATTERN_HEADS_PER_SUBTYPE: Final = 5
CLEAR_PATTERN_MIN: Final = 50.0
EVALUABILITY_PERMUTATIONS: Final = 10_000
LENGTH_SEED: Final = BOOTSTRAP_SEED
LENGTH_PERMUTATIONS: Final = 10_000
LENGTH_PAIRS: Final = ((QWEN, LLAMA), (GEMINI, LLAMA), (QWEN, GEMINI))
LENGTH_ORDER: Final = (QWEN, LLAMA, GEMINI)
TOTAL: Final = "total"


class Column(StrEnum):
    ABLATIONS = "ablations"
    CATEGORY = "category"
    CONDITION = "condition"
    DESIGN = "design"
    EFFECT = "effect"
    HEAD = "head"
    JUDGE = "judge"
    MODEL = "model"
    RANK = "rank"
    RATE = "rate"
    REFERENCE = "reference"
    SAMPLE = "sample"
    SCALE = "scale"
    SENTENCE = "sentence"
    SMALLEST = "smallest"
    SUBTYPE = "subtype"


class Pooled(StrEnum):
    ALL = "all"
    BOTH = "both"


class SubtypingSetName(StrEnum):
    GOLD = "gold"
    SYNTHETIC = "synthetic"


type RowKey = frozenset[tuple[Column, str]]


class Table(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: str
    rows: tuple[Row, ...]

    def by_key(self) -> dict[RowKey, Row]:
        rows = {row.identity: row for row in self.rows}
        if len(rows) != len(self.rows):
            raise DuplicateRowKeyError(self.name, len(self.rows) - len(rows))
        return rows


class Row(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    key: dict[Column, str]
    printed: dict[str, str]
    saved: dict[str, float]

    @property
    def identity(self) -> RowKey:
        return frozenset(self.key.items())


class DuplicateRowKeyError(Exception):
    def __init__(self, table: str, duplicates: int) -> None:
        super().__init__(f"{table}: {duplicates} rows repeat another row's key")
        self.table: str = table
        self.duplicates: int = duplicates


@dataclass(frozen=True, slots=True, kw_only=True)
class Study:
    runs: Mapping[tuple[ModelId, ConditionId], Run]
    order: Sequence[QuestionId]
    resamples: Mapping[ModelId, Counts]
    reviews: Sequence[Review]
    subtyping_sets: Mapping[SubtypingSetName, SubtypingSet]
    ablations: Mapping[ModelId, Ablation]

    def run(self, model: ModelId, condition: ConditionId) -> Run:
        return self.runs[model, condition]


@dataclass(frozen=True, slots=True, kw_only=True)
class SubtypingSet:
    references: Sequence[SubtypeReference]
    assignments: Sequence[SubtypeAssignment]


def read_study() -> Study:
    loaded = read_runs(DATA / "answers")
    questions = read_questions(DATA / QUESTIONS_FILE).value
    order = sorted(questions, key=lambda question: normalized(questions[question].text))
    rng = generator(BOOTSTRAP_SEED)
    return Study(
        runs={(run.model, run.condition): run for run in loaded},
        order=order,
        resamples={
            model: bootstrap_resamples(rng, questions=len(order), resamples=BOOTSTRAP_RESAMPLES)
            for model in BOOTSTRAP_MODELS
        },
        reviews=read_json_lines(DATA / REVIEWS_FILE, Review, lines_max=REVIEWS_MAX),
        subtyping_sets={name: read_subtyping_set(name) for name in SubtypingSetName},
        ablations={model: read_ablation(DATA / "ablation" / model) for model in ABLATION_MODELS},
    )


def read_subtyping_set(name: SubtypingSetName) -> SubtypingSet:
    directory = DATA / "subtyping" / name
    return SubtypingSet(
        references=read_json_lines(
            directory / "reference.jsonl", SubtypeReference, lines_max=SUBTYPING_TASKS_MAX
        ),
        assignments=read_json_lines(
            directory / "assignments.jsonl",
            SubtypeAssignment,
            lines_max=SUBTYPE_ASSIGNMENTS_MAX,
        ),
    )


def generator(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def resampler(seed: int) -> random.Random:
    return random.Random(seed)


def sentence(name: str, text: str, saved: dict[str, float]) -> Row:
    return Row(key={Column.SENTENCE: name}, printed={"text": text}, saved=saved)


def comparison_saved(ratio: RateRatio, q_value: float) -> dict[str, float]:
    return {
        "ratio": ratio.ratio,
        "ci_lower": ratio.ci_lower,
        "ci_upper": ratio.ci_upper,
        "p_value": ratio.p_value,
        "q_value": q_value,
    }


def interval_saved(interval: Estimate) -> dict[str, float]:
    return {
        "estimate": interval.estimate,
        "ci_lower": interval.ci_lower,
        "ci_upper": interval.ci_upper,
    }


def proportion_saved(prefix: str, share: Proportion) -> dict[str, float]:
    return {
        f"{prefix}_successes": share.successes,
        f"{prefix}_total": share.total,
        f"{prefix}_estimate": share.estimate,
        f"{prefix}_ci_lower": share.ci_lower,
        f"{prefix}_ci_upper": share.ci_upper,
    }


def family_q_values(references: Sequence[ConditionId], p_values: Sequence[float]) -> list[float]:
    rows = len(p_values)
    assert len(references) == rows, f"{references} references for {rows} p-values"
    families: dict[ConditionId, list[tuple[int, float]]] = {}
    for position, (reference, p_value) in enumerate(zip(references, p_values, strict=True)):
        families.setdefault(reference, []).append((position, p_value))
    q_by_position = {
        position: q_value
        for members in families.values()
        for (position, _), q_value in zip(
            members, q_values([p_value for _, p_value in members]), strict=True
        )
    }
    assert len(q_by_position) == rows, f"{q_by_position} has no q for every one of {rows} rows"
    return [q_by_position[position] for position in range(rows)]
