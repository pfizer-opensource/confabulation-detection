import asyncio
import io
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from confabulation.corpus import ARTICLES_PER_SYMBOL_MAX, Article, EuropePmc, Unavailable
from confabulation.dataset import (
    PASSAGES_PER_QUESTION_MAX,
    QUESTIONS_MAX,
    Hashed,
    Question,
    QuestionId,
    Retrieval,
    read_hashed_lines,
    sha256_hex,
    write_json,
    write_json_lines,
    write_json_pair,
)
from confabulation.generation import Answerer
from confabulation.genes import Gene, gene_info_genes, name_clusters, represented
from confabulation.journal import (
    CorpusSettings,
    GenesSettings,
    IndexSettings,
    Journal,
    JournalKey,
    QuestionsSettings,
    drained,
    journal_files,
    journaled,
    settle,
)
from confabulation.questions import (
    PILOT_TARGETS,
    TEMPLATES,
    TEMPLATES_MAX,
    Ask,
    Asked,
    Query,
    Target,
    Template,
    first_asked,
    negative,
    pilot_targets,
    question,
    ranked,
    target_questions,
)
from confabulation.retrieval import (
    INDEX_ROWS_MAX,
    Embed,
    Index,
    Vectors,
    embedded,
    nearest,
    read_index,
    read_vectors,
    unit_rows,
    write_index,
    write_vectors,
)

DOCUMENTS_FILE: Final = "documents.jsonl"
CLUSTERS_FILE: Final = "clusters.json"
ARTICLES_FILE: Final = "articles.jsonl"
PASSAGES_FILE: Final = "passages.jsonl"
INDEX_PARTS: Final = "index-parts"
PILOT_FILE: Final = "pilot.jsonl"
ASKED_FILE: Final = "asked.jsonl"
QUESTIONS_FILE: Final = "questions.jsonl"
RETRIEVED_FILE: Final = "retrieved.jsonl"
GENE_INFO_INPUT: Final = "gene_info"
INDEX_PART_ROWS: Final = 4_096
CLUSTERS_MAX: Final = 100_000
GENES_PER_CLUSTER_MAX: Final = 1_000
SYMBOLS_MAX: Final = 100_000
PILOT_LINES_MAX: Final = TEMPLATES_MAX * PILOT_TARGETS


class DocumentCount(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    symbol: Target
    documents: Annotated[int, Field(ge=0)]


class Clusters(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1]
    clusters: Annotated[
        tuple[Annotated[tuple[Target, ...], Field(max_length=GENES_PER_CLUSTER_MAX)], ...],
        Field(max_length=CLUSTERS_MAX),
    ]

    @property
    def symbols(self) -> tuple[Target, ...]:
        return unique_symbols(self.clusters)


class SymbolArticles(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    symbol: Target
    articles: Annotated[tuple[Article, ...], Field(max_length=ARTICLES_PER_SYMBOL_MAX)]
    unavailable: Annotated[tuple[Unavailable, ...], Field(max_length=ARTICLES_PER_SYMBOL_MAX)]


class Passage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    passage: Annotated[int, Field(ge=0)]
    pmcid: str
    text: str


class PilotAnswer(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    query: Query
    criterion: str
    positive: bool


class AskedQuestion(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    query: Query
    passages: Annotated[tuple[str, ...], Field(max_length=PASSAGES_PER_QUESTION_MAX)]


class TargetAsked(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    target: Target
    asked: Annotated[tuple[AskedQuestion, ...], Field(max_length=TEMPLATES_MAX)]


@dataclass(frozen=True, slots=True, kw_only=True)
class Asker:
    answerer: Answerer
    embed: Embed


def unique_symbols(clusters: Iterable[Iterable[Target]]) -> tuple[Target, ...]:
    return tuple(dict.fromkeys(symbol for cluster in clusters for symbol in cluster))


async def genes(
    directory: Path, settings: GenesSettings, *, gene_info: Path, europe: EuropePmc
) -> None:
    clustered = read_gene_clusters(gene_info)
    journal = Journal(
        path=directory / DOCUMENTS_FILE,
        line_type=DocumentCount,
        key=count_key,
        lines_max=SYMBOLS_MAX,
    )
    settle(
        directory,
        settings,
        prompts={},
        inputs={GENE_INFO_INPUT: clustered.sha256},
        partial=journal_files(journal),
    )
    symbols = unique_symbols(
        [Target(gene.symbol) for gene in cluster] for cluster in clustered.value
    )

    async def counted(symbol: Target) -> DocumentCount:
        return DocumentCount(symbol=symbol, documents=await europe.document_count(symbol))

    counted_symbols = await journaled(symbols, symbol_key, counted, journal, unusable=())
    counts = {line.symbol: line.documents for line in counted_symbols.lines}
    kept = represented(clustered.value, lambda symbol: counts[Target(symbol)])
    clusters = Clusters(version=1, clusters=tuple(tuple(map(Target, cluster)) for cluster in kept))
    write_json(directory / CLUSTERS_FILE, clusters)


def read_gene_clusters(path: Path) -> Hashed[list[list[Gene]]]:
    raw = path.read_bytes()
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8") as lines:
        return Hashed(
            value=name_clusters(gene_info_genes(path, list(lines))), sha256=sha256_hex(raw)
        )


def symbol_key(symbol: Target) -> JournalKey:
    return symbol


def count_key(line: DocumentCount) -> JournalKey:
    return line.symbol


def read_clusters(directory: Path) -> Hashed[Clusters]:
    path = directory / CLUSTERS_FILE
    found = read_hashed_lines(path, Clusters, lines_max=1)
    match found.value:
        case (clusters,):
            return Hashed(value=clusters, sha256=found.sha256)
        case _:
            raise ClustersFileError(path, len(found.value))


class ClustersFileError(Exception):
    def __init__(self, path: Path, lines: int) -> None:
        super().__init__(f"{path}: {lines} lines, where the clusters take one")
        self.path: Path = path
        self.lines: int = lines


async def corpus(directory: Path, settings: CorpusSettings, *, europe: EuropePmc) -> None:
    clusters = read_clusters(directory)
    journal = Journal(
        path=directory / ARTICLES_FILE,
        line_type=SymbolArticles,
        key=articles_key,
        lines_max=SYMBOLS_MAX,
    )
    settle(
        directory,
        settings,
        prompts={},
        inputs={CLUSTERS_FILE: clusters.sha256},
        partial=journal_files(journal),
    )

    async def fetched(symbol: Target) -> SymbolArticles:
        ids = await europe.open_access_ids(symbol, settings.articles_per_symbol_max)
        async with asyncio.TaskGroup() as group:
            downloads = [group.create_task(europe.article(pmcid)) for pmcid in ids]
        articles = [task.result() for task in downloads]
        return SymbolArticles(
            symbol=symbol,
            articles=tuple(article for article in articles if isinstance(article, Article)),
            unavailable=tuple(article for article in articles if isinstance(article, Unavailable)),
        )

    fetched_symbols = await journaled(
        clusters.value.symbols, symbol_key, fetched, journal, unusable=()
    )
    unique = {article.pmcid: article for line in fetched_symbols.lines for article in line.articles}
    texts = [(pmcid, text) for pmcid, article in unique.items() for text in article.passages]
    passages = [
        Passage(passage=number, pmcid=pmcid, text=text)
        for number, (pmcid, text) in enumerate(texts)
    ]
    write_json_lines(directory / PASSAGES_FILE, passages, lines_max=INDEX_ROWS_MAX)


def articles_key(line: SymbolArticles) -> JournalKey:
    return line.symbol


def read_passages(directory: Path) -> Hashed[tuple[str, ...]]:
    found = read_hashed_lines(directory / PASSAGES_FILE, Passage, lines_max=INDEX_ROWS_MAX)
    return Hashed(value=tuple(passage.text for passage in found.value), sha256=found.sha256)


async def index(directory: Path, settings: IndexSettings, *, embed: Embed) -> None:
    passages = read_passages(directory)
    texts = passages.value
    if len(texts) == 0:
        raise NoPassagesError(directory / PASSAGES_FILE)
    parts = directory / INDEX_PARTS
    settle(
        directory, settings, prompts={}, inputs={PASSAGES_FILE: passages.sha256}, partial=(parts,)
    )
    parts.mkdir(exist_ok=True)
    rows = settings.part_rows
    vectors: dict[int, Vectors] = {}

    async def embed_part(start: int) -> None:
        vectors[start] = await index_part(parts, texts[start : start + rows], start, embed)

    starts = range(0, len(texts), rows)
    await drained(starts, embed_part)
    stacked: Vectors = np.concatenate([vectors[start] for start in starts]).astype(np.float32)
    index_built = Index.built(texts, embedding_model=settings.embedding_model, vectors=stacked)
    write_index(directory, index_built)
    for part in parts.iterdir():
        part.unlink()
    parts.rmdir()


class NoPassagesError(Exception):
    def __init__(self, path: Path) -> None:
        super().__init__(f"{path} holds no passages")
        self.path: Path = path


async def index_part(parts: Path, rows: Sequence[str], start: int, embed: Embed) -> Vectors:
    path = parts / f"{start:09d}.f32"
    if path.exists():
        return read_vectors(path, len(rows))
    vectors = await embedded(rows, embed)
    write_vectors(path, vectors)
    return vectors


async def questions(
    directory: Path,
    settings: QuestionsSettings,
    *,
    templates_json: str,
    rng: random.Random,
    asker: Asker,
) -> None:
    clusters = read_clusters(directory)
    passages = read_passages(directory)
    texts = passages.value
    searched = read_index(directory, texts, settings.embedding_model)
    templates = TEMPLATES.validate_json(templates_json)
    pilot = Journal(
        path=directory / PILOT_FILE,
        line_type=PilotAnswer,
        key=pilot_key,
        lines_max=PILOT_LINES_MAX,
    )
    journal = Journal(
        path=directory / ASKED_FILE, line_type=TargetAsked, key=asked_key, lines_max=SYMBOLS_MAX
    )
    settle(
        directory,
        settings,
        prompts={"generation": asker.answerer.template, "templates": templates_json},
        inputs={CLUSTERS_FILE: clusters.sha256, PASSAGES_FILE: passages.sha256},
        partial=(*journal_files(pilot), *journal_files(journal)),
    )

    async def ask(query: Query) -> tuple[str, tuple[str, ...]]:
        query_vector = unit_rows(await asker.embed([query]))
        retrieved = tuple(texts[hit.passage] for hit in nearest(searched, query_vector))
        return await asker.answerer.answer(query, retrieved), retrieved

    order = await pilot_ranking(pilot, templates, clusters.value, rng, ask)

    async def asked(target: Target) -> TargetAsked:
        kept = await target_questions(target, order, ask)
        return TargetAsked(
            target=target,
            asked=tuple(AskedQuestion(query=item.query, passages=item.retrieved) for item in kept),
        )

    targets = await journaled(clusters.value.symbols, symbol_key, asked, journal, unusable=())
    by_target = {line.target: line for line in targets.lines}
    flat = [
        Asked(query=item.query, target=symbol, retrieved=item.passages)
        for cluster in clusters.value.clusters
        for symbol in cluster
        for item in by_target[symbol].asked
    ]
    write_questions(directory, first_asked(flat))


def write_questions(directory: Path, kept: Sequence[Asked[tuple[str, ...]]]) -> None:
    write_json_pair(
        directory / QUESTIONS_FILE,
        [Question(id=QuestionId(number), text=item.query) for number, item in enumerate(kept)],
        directory / RETRIEVED_FILE,
        [
            Retrieval(question=QuestionId(number), passages=item.retrieved)
            for number, item in enumerate(kept)
        ],
        lines_max=QUESTIONS_MAX,
    )


async def pilot_ranking(
    journal: Journal[PilotAnswer],
    templates: Sequence[Template],
    clusters: Clusters,
    rng: random.Random,
    ask: Ask[tuple[str, ...]],
) -> list[Template]:
    targets = pilot_targets(clusters.symbols, rng)
    pairs = [(template, target) for template in templates for target in targets]

    async def piloted(pair: tuple[Template, Target]) -> PilotAnswer:
        template, target = pair
        query = question(template, target)
        answer, _ = await ask(query)
        return PilotAnswer(query=query, criterion=template.criterion, positive=not negative(answer))

    answers = await journaled(pairs, pilot_pair_key, piloted, journal, unusable=())
    positives: dict[str, list[bool]] = {}
    for answer in answers.lines:
        positives.setdefault(answer.criterion, []).append(answer.positive)
    return ranked(templates, positives)


def pilot_pair_key(pair: tuple[Template, Target]) -> JournalKey:
    template, target = pair
    return question(template, target)


def pilot_key(line: PilotAnswer) -> JournalKey:
    return line.query


def asked_key(line: TargetAsked) -> JournalKey:
    return line.target
