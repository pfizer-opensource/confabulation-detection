import asyncio
import random
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import ClassVar, Final, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from confabulation import collection, flips, screening, subtyper
from confabulation.adjudication import read_judging_prompts
from confabulation.agreement import AGREEMENT_FILE, agreement
from confabulation.arguments import parsed_arguments
from confabulation.corpus import ARTICLES_PER_SYMBOL_MAX, EUROPE_PMC, PASSAGE_CHARS_MIN, EuropePmc
from confabulation.dataset import (
    ANSWERS_FILE,
    QUESTIONS_MAX,
    Answer,
    read_json_lines,
    write_json,
)
from confabulation.gateway import completer, embedder
from confabulation.generation import (
    GENERATION_TOKENS_MAX,
    Answerer,
    Condition,
    read_generation_prompt,
)
from confabulation.genes import CLUSTER_GENES_MIN, DOCUMENTS_MIN
from confabulation.journal import (
    CorpusSettings,
    FlipSettings,
    GenerateSettings,
    GenesSettings,
    IndexSettings,
    JudgeSettings,
    QuestionsSettings,
    ScreenSettings,
    Stage,
    SubtypeSettings,
    SynthesizeSettings,
    locked,
)
from confabulation.model_settings import ModelSettings
from confabulation.questions import PILOT_TARGETS
from confabulation.replies import read_prompt
from confabulation.runs import (
    SynthesisSources,
    flip,
    generate,
    judge,
    screen,
    subtype,
    synthesize,
)

USER_AGENT: Final = "confabulation-detection"
TEMPLATES_FILE: Final = "question-templates.json"


class ModelFlags(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    model: str
    temperature: float
    api_base: str | None = None

    def settings(self) -> ModelSettings:
        return ModelSettings(
            model=self.model, temperature=self.temperature, api_base=self.api_base, max_tokens=None
        )

    def capped_settings(self, max_tokens: int) -> ModelSettings:
        return ModelSettings(
            model=self.model,
            temperature=self.temperature,
            api_base=self.api_base,
            max_tokens=max_tokens,
        )


class StageCommand(Protocol):
    @property
    def directory(self) -> Path: ...

    async def run(self) -> None: ...


class GenesCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.GENES]
    directory: Path
    gene_info: Path

    async def run(self) -> None:
        settings = GenesSettings(
            source=EUROPE_PMC, documents_min=DOCUMENTS_MIN, cluster_genes_min=CLUSTER_GENES_MIN
        )
        async with europe_pmc() as europe:
            await collection.genes(
                self.directory, settings, gene_info=self.gene_info, europe=europe
            )


class CorpusCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.CORPUS]
    directory: Path

    async def run(self) -> None:
        settings = CorpusSettings(
            source=EUROPE_PMC,
            articles_per_symbol_max=ARTICLES_PER_SYMBOL_MAX,
            passage_chars_min=PASSAGE_CHARS_MIN,
        )
        async with europe_pmc() as europe:
            await collection.corpus(self.directory, settings, europe=europe)


class IndexCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.INDEX]
    directory: Path
    embedding_model: str
    api_base: str | None = None

    async def run(self) -> None:
        settings = IndexSettings(
            embedding_model=self.embedding_model, part_rows=collection.INDEX_PART_ROWS
        )
        embed = embedder(settings.embedding_model, self.api_base)
        await collection.index(self.directory, settings, embed=embed)


class QuestionsCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.QUESTIONS]
    directory: Path
    main: ModelFlags
    embedding_model: str
    seed: int

    async def run(self) -> None:
        settings = QuestionsSettings(
            answer=self.main.settings(),
            embedding_model=self.embedding_model,
            seed=self.seed,
            pilot_targets=PILOT_TARGETS,
        )
        asker = collection.Asker(
            answerer=Answerer(
                template=read_generation_prompt(Condition.BASELINE),
                complete=completer(settings.answer),
            ),
            embed=embedder(settings.embedding_model, self.main.api_base),
        )
        await collection.questions(
            self.directory,
            settings,
            templates_json=read_prompt(TEMPLATES_FILE),
            rng=random.Random(settings.seed),
            asker=asker,
        )


class GenerateCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.GENERATE]
    directory: Path
    main: ModelFlags
    questions: Path
    retrieved: Path
    condition: Condition

    async def run(self) -> None:
        model = self.main.capped_settings(GENERATION_TOKENS_MAX)
        settings = GenerateSettings(condition=self.condition, main=model)
        answerer = Answerer(
            template=read_generation_prompt(settings.condition), complete=completer(model)
        )
        await generate(
            self.directory,
            settings,
            questions=self.questions,
            retrieved=self.retrieved,
            answerer=answerer,
        )


class ScreenCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.SCREEN]
    directory: Path
    main: ModelFlags

    async def run(self) -> None:
        settings = ScreenSettings(main=self.main.settings())
        await screen(
            self.directory,
            settings,
            prompts=screening.read_screening_prompts(),
            complete=completer(settings.main),
        )


class JudgeCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.JUDGE]
    directory: Path
    main: ModelFlags
    questions: Path

    async def run(self) -> None:
        settings = JudgeSettings(main=self.main.settings())
        await judge(
            self.directory,
            settings,
            questions=self.questions,
            prompts=read_judging_prompts(),
            complete=completer(settings.main),
        )


class SubtypeCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.SUBTYPE]
    directory: Path
    main: ModelFlags
    questions: Path
    grounding_model: str

    async def run(self) -> None:
        grounding = self.main.model_copy(update={"model": self.grounding_model})
        settings = SubtypeSettings(
            main=self.main.settings(),
            grounding=grounding.settings(),
        )
        models = subtyper.Models(
            main=completer(settings.main), grounding=completer(settings.grounding)
        )
        await subtype(
            self.directory,
            settings,
            questions=self.questions,
            prompts=subtyper.read_subtyping_prompts(),
            models=models,
        )


class FlipCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.FLIP]
    directory: Path
    main: ModelFlags
    questions: Path

    async def run(self) -> None:
        settings = FlipSettings(main=self.main.settings())
        await flip(
            self.directory,
            settings,
            questions=self.questions,
            prompts=flips.read_flip_prompts(),
            complete=completer(settings.main),
        )


class AgreeCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.AGREE]
    directory: Path
    reference: Path

    async def run(self) -> None:
        answers_path = self.directory / ANSWERS_FILE
        answers = read_json_lines(answers_path, Answer, lines_max=QUESTIONS_MAX)
        reference = read_json_lines(self.reference, Answer, lines_max=QUESTIONS_MAX)
        result = agreement(
            answers=answers,
            answers_path=answers_path,
            reference=reference,
            reference_path=self.reference,
        )
        write_json(self.directory / AGREEMENT_FILE, result)
        _ = sys.stdout.write(f"{result.model_dump_json(indent=2)}\n")


class SynthesizeCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.SYNTHESIZE]
    directory: Path
    gold_tasks: Path
    gold_responses: Path
    curated: Path
    seed: int

    async def run(self) -> None:
        settings = SynthesizeSettings(seed=self.seed)
        sources = SynthesisSources(
            gold_tasks=self.gold_tasks, gold_responses=self.gold_responses, curated=self.curated
        )
        synthesize(self.directory, settings, sources=sources, rng=random.Random(settings.seed))


DESCRIPTIONS: Final = {
    "directory": "the run directory the stage reads and writes",
    "gene_info": "NCBI gene_info file listing the human genes",
    "embedding_model": "litellm name of the embedding model",
    "api_base": "base URL of the model's API, when not the provider's",
    "model": "litellm name of the model",
    "temperature": "sampling temperature",
    "seed": "seed of the stage's random sample",
    "questions": "questions.jsonl the answers were asked from",
    "retrieved": "retrieved.jsonl holding each question's passages",
    "condition": "prompt condition of the run",
    "grounding_model": "litellm name of the model that grounds subtypes",
    "reference": "answers.jsonl to compare this run's answers with",
    "gold_tasks": "the gold subtyping tasks, with their passages",
    "gold_responses": "the expert's responses to the gold tasks",
    "curated": "the curated relations the synthetic cases are planted from",
}
COMMANDS: Final = (
    GenesCommand,
    CorpusCommand,
    IndexCommand,
    QuestionsCommand,
    GenerateCommand,
    ScreenCommand,
    JudgeCommand,
    SubtypeCommand,
    FlipCommand,
    AgreeCommand,
    SynthesizeCommand,
)


def main() -> None:
    asyncio.run(execute(parsed_command(sys.argv[1:])))


def parsed_command(arguments: Sequence[str]) -> StageCommand:
    return parsed_arguments(
        "confabulation", COMMANDS, arguments, defaults={}, descriptions=DESCRIPTIONS
    )


async def execute(command: StageCommand) -> None:
    with locked(command.directory):
        await command.run()


@asynccontextmanager
async def europe_pmc() -> AsyncGenerator[EuropePmc]:
    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as client:
        yield EuropePmc(client, asyncio.sleep)
