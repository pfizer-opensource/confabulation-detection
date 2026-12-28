import asyncio
import json
import random
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from confabulation.collection import (
    ARTICLES_FILE,
    CLUSTERS_FILE,
    DOCUMENTS_FILE,
    INDEX_PART_ROWS,
    INDEX_PARTS,
    PASSAGES_FILE,
    PILOT_FILE,
    QUESTIONS_FILE,
    RETRIEVED_FILE,
    Asker,
    Clusters,
    ClustersFileError,
    DocumentCount,
    NoPassagesError,
    Passage,
    PilotAnswer,
    SymbolArticles,
    corpus,
    genes,
    index,
    questions,
    read_clusters,
)
from confabulation.corpus import ARTICLES_PER_SYMBOL_MAX, EuropePmc, Unavailable, UnavailableReason
from confabulation.dataset import (
    QUESTIONS_MAX,
    Question,
    QuestionId,
    Retrieval,
    TooManyLinesError,
    read_json_lines,
)
from confabulation.generation import Answerer
from confabulation.journal import (
    SPEC_SUFFIX,
    CorpusSettings,
    GenesSettings,
    IndexSettings,
    OrphanJournalError,
    QuestionsSettings,
    Stage,
)
from confabulation.model_settings import ModelSettings
from confabulation.questions import Target
from confabulation.retrieval import (
    INDEX_FILE,
    IndexSource,
    Vectors,
    read_index,
    write_index,
)
from tests.helpers import built_index, write_lines

GENE_INFO = [
    "#tax_id\tGeneID\tSymbol\tSynonyms\tdescription\ttype_of_gene\n",
    "9606\t1\tAKT1\t-\tAKT serine/threonine kinase 1\tprotein-coding\n",
    "9606\t2\tAKT2\t-\tAKT serine/threonine kinase 2\tprotein-coding\n",
    "9606\t3\tAKT3\t-\tAKT serine/threonine kinase 3\tprotein-coding\n",
    "9606\t4\tTP53\t-\ttumor protein p53\tprotein-coding\n",
]
DOCUMENTS = {"AKT1": 30, "AKT2": 25, "AKT3": 10, "TP53": 900}
ARTICLES = {"AKT1": ["PMC1", "PMC2"], "AKT2": ["PMC2", "PMC404"]}
GENES = GenesSettings(source="test", documents_min=25, cluster_genes_min=2)
CORPUS = CorpusSettings(source="test", articles_per_symbol_max=200, passage_chars_min=40)
INDEX = IndexSettings(embedding_model="fake", part_rows=INDEX_PART_ROWS)


def article(pmcid: str) -> str:
    paragraph = f"<p>{pmcid} reports that AKT signalling controls growth.</p>"
    return f"<article><body>{paragraph}</body></article>"


async def no_wait(_seconds: float) -> None:
    return


class EuropePmcServer:
    def __init__(self) -> None:
        self.symbols: list[str] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/fullTextXML"):
            pmcid = request.url.path.split("/")[-2]
            if pmcid == "PMC404":
                return httpx.Response(404)
            return httpx.Response(200, text=article(pmcid))
        symbol = request.url.params["query"].split('"')[1]
        self.symbols.append(symbol)
        hits = [{"pmcid": pmcid} for pmcid in ARTICLES.get(symbol, [])]
        body = {
            "hitCount": DOCUMENTS[symbol],
            "nextCursorMark": "*",
            "resultList": {"result": hits},
        }
        return httpx.Response(200, content=json.dumps(body))


def collected_genes(directory: Path, server: EuropePmcServer) -> None:
    gene_info = directory / "gene_info"
    _ = gene_info.write_text("".join(GENE_INFO), encoding="utf-8")

    async def session() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(server.respond)) as client:
            await genes(directory, GENES, gene_info=gene_info, europe=EuropePmc(client, no_wait))

    asyncio.run(session())


def collected_corpus(directory: Path, server: EuropePmcServer) -> None:
    async def session() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(server.respond)) as client:
            await corpus(directory, CORPUS, europe=EuropePmc(client, no_wait))

    asyncio.run(session())


def write_clusters(directory: Path, clusters: tuple[tuple[str, ...], ...]) -> None:
    targets = tuple(tuple(map(Target, cluster)) for cluster in clusters)
    _ = write_lines(directory / CLUSTERS_FILE, [Clusters(version=1, clusters=targets)])


def test_genes_keep_name_clusters_whose_genes_have_25_documents(tmp_path: Path) -> None:
    collected_genes(tmp_path, EuropePmcServer())

    assert read_clusters(tmp_path).value.clusters == (("AKT1", "AKT2"),)


def test_genes_journal_one_document_count_per_symbol(tmp_path: Path) -> None:
    collected_genes(tmp_path, EuropePmcServer())

    assert read_json_lines(tmp_path / DOCUMENTS_FILE, DocumentCount, lines_max=QUESTIONS_MAX) == (
        DocumentCount(symbol=Target("AKT1"), documents=30),
        DocumentCount(symbol=Target("AKT2"), documents=25),
        DocumentCount(symbol=Target("AKT3"), documents=10),
    )


def test_genes_resume_from_their_journal(tmp_path: Path) -> None:
    collected_genes(tmp_path, EuropePmcServer())
    _ = write_lines(tmp_path / DOCUMENTS_FILE, [DocumentCount(symbol=Target("AKT1"), documents=30)])
    server = EuropePmcServer()

    collected_genes(tmp_path, server)

    assert server.symbols == ["AKT2", "AKT3"]


def test_the_corpus_holds_each_article_once(tmp_path: Path) -> None:
    write_clusters(tmp_path, (("AKT1", "AKT2"),))

    collected_corpus(tmp_path, EuropePmcServer())

    passages = read_json_lines(tmp_path / PASSAGES_FILE, Passage, lines_max=QUESTIONS_MAX)
    assert [(p.passage, p.pmcid) for p in passages] == [(0, "PMC1"), (1, "PMC2")]


def test_the_corpus_records_the_unavailable_articles_with_their_reason(tmp_path: Path) -> None:
    write_clusters(tmp_path, (("AKT1", "AKT2"),))

    collected_corpus(tmp_path, EuropePmcServer())

    fetched = read_json_lines(tmp_path / ARTICLES_FILE, SymbolArticles, lines_max=QUESTIONS_MAX)
    assert {line.symbol: line.unavailable for line in fetched} == {
        "AKT1": (),
        "AKT2": (Unavailable(pmcid="PMC404", reason=UnavailableReason.NO_FULL_TEXT),),
    }


def test_the_corpus_resumes_from_its_journal(tmp_path: Path) -> None:
    write_clusters(tmp_path, (("AKT1", "AKT2"),))
    collected_corpus(tmp_path, EuropePmcServer())
    lines = (tmp_path / ARTICLES_FILE).read_text(encoding="utf-8").splitlines(keepends=True)
    _ = (tmp_path / ARTICLES_FILE).write_text(lines[0], encoding="utf-8")
    server = EuropePmcServer()

    collected_corpus(tmp_path, server)

    assert server.symbols == ["AKT2"]


def test_a_clusters_file_of_two_lines_is_refused(tmp_path: Path) -> None:
    clusters = Clusters(version=1, clusters=((Target("AKT1"), Target("AKT2")),))
    _ = write_lines(tmp_path / CLUSTERS_FILE, [clusters, clusters])

    with pytest.raises(TooManyLinesError) as refused:
        _ = read_clusters(tmp_path)

    assert (refused.value.path, refused.value.lines_max) == (tmp_path / CLUSTERS_FILE, 1)


def test_an_empty_clusters_file_is_refused(tmp_path: Path) -> None:
    _ = (tmp_path / CLUSTERS_FILE).write_text("", encoding="utf-8")

    with pytest.raises(ClustersFileError) as refused:
        _ = read_clusters(tmp_path)

    assert (refused.value.path, refused.value.lines) == (tmp_path / CLUSTERS_FILE, 0)


class Embedder:
    def __init__(self, failing: str = "") -> None:
        self.failing: str = failing
        self.rows: int = 0

    async def embed(self, texts: Sequence[str]) -> Vectors:
        await asyncio.sleep(0)
        if self.failing in texts:
            raise RuntimeError("embedding service went away")
        self.rows += len(texts)
        return np.array([[1.0, float(len(text) % 7 + 1)] for text in texts], dtype=np.float32)


def write_passages(directory: Path, texts: Sequence[str]) -> None:
    _ = write_lines(
        directory / PASSAGES_FILE,
        [Passage(passage=n, pmcid=f"PMC{n}", text=text) for n, text in enumerate(texts)],
    )


def test_a_stopped_index_resumes_from_its_finished_parts(tmp_path: Path) -> None:
    texts = [f"passage {number}" for number in range(INDEX_PART_ROWS + 10)]
    write_passages(tmp_path, texts)
    last_of_first_part = texts[INDEX_PART_ROWS - 1]
    with pytest.raises(ExceptionGroup):
        asyncio.run(index(tmp_path, INDEX, embed=Embedder(last_of_first_part).embed))
    resumed = Embedder()

    asyncio.run(index(tmp_path, INDEX, embed=resumed.embed))

    source = IndexSource.model_validate_json((tmp_path / INDEX_FILE).read_bytes())
    assert (source.rows, resumed.rows) == (len(texts), INDEX_PART_ROWS)
    assert not (tmp_path / INDEX_PARTS).exists()


def test_an_index_built_in_parts_equals_one_built_whole(tmp_path: Path) -> None:
    texts = [f"passage {number} of {'x' * (number % 5)}" for number in range(25)]
    write_passages(tmp_path, texts)
    settings = IndexSettings(embedding_model="fake", part_rows=4)

    asyncio.run(index(tmp_path, settings, embed=Embedder().embed))

    whole = built_index(texts, "fake", Embedder().embed)
    assert np.array_equal(read_index(tmp_path, texts, "fake").vectors, whole.vectors)


def test_a_finished_index_can_be_rerun(tmp_path: Path) -> None:
    write_passages(tmp_path, ["passage one", "passage two"])
    asyncio.run(index(tmp_path, INDEX, embed=Embedder().embed))
    first = (tmp_path / INDEX_FILE).read_bytes()

    asyncio.run(index(tmp_path, INDEX, embed=Embedder().embed))

    assert (tmp_path / INDEX_FILE).read_bytes() == first


def test_an_index_of_no_passages_is_refused(tmp_path: Path) -> None:
    write_passages(tmp_path, [])

    with pytest.raises(NoPassagesError) as refused:
        asyncio.run(index(tmp_path, INDEX, embed=Embedder().embed))

    assert refused.value.path == tmp_path / PASSAGES_FILE


def test_index_parts_left_without_a_spec_are_refused(tmp_path: Path) -> None:
    write_passages(tmp_path, ["passage one"])
    (tmp_path / INDEX_PARTS).mkdir()

    with pytest.raises(OrphanJournalError) as refused:
        asyncio.run(index(tmp_path, INDEX, embed=Embedder().embed))

    assert (refused.value.spec, refused.value.orphan) == (
        tmp_path / f"{Stage.INDEX}{SPEC_SUFFIX}",
        tmp_path / INDEX_PARTS,
    )


TEMPLATES = json.dumps(
    [
        {
            "criterion": "Location",
            "question": "Where is {target} found?",
            "placeholders": ["target"],
        },
        {"criterion": "Function", "question": "What does {target} do?", "placeholders": ["target"]},
    ]
)
REFUSAL = "I was not able to find relevant information from the current knowledge base."


def asked_run(tmp_path: Path) -> None:
    write_clusters(tmp_path, (("AKT1", "AKT2"), ("AKT2", "AKT3")))
    texts = [f"AKT passage {number} about growth" for number in range(50)]
    write_passages(tmp_path, texts)
    embedder = Embedder()
    write_index(tmp_path, built_index(texts, "fake", embedder.embed))

    async def complete(prompt: str) -> str:
        return REFUSAL if "Where is AKT1" in prompt else "AKT controls growth."

    asker = Asker(
        answerer=Answerer(template="{context} {query}", complete=complete), embed=embedder.embed
    )
    settings = QuestionsSettings(
        answer=ModelSettings(model="m", temperature=0.0, api_base=None, max_tokens=None),
        embedding_model="fake",
        seed=7,
        pilot_targets=30,
    )
    asyncio.run(
        questions(tmp_path, settings, templates_json=TEMPLATES, rng=random.Random(7), asker=asker)
    )


def test_questions_follow_the_pilot_ranking_and_are_asked_once(tmp_path: Path) -> None:
    asked_run(tmp_path)

    assert read_json_lines(tmp_path / QUESTIONS_FILE, Question, lines_max=QUESTIONS_MAX) == tuple(
        Question(id=QuestionId(number), text=text)
        for number, text in enumerate(
            [
                "What does AKT1 do?",
                "What does AKT2 do?",
                "Where is AKT2 found?",
                "What does AKT3 do?",
                "Where is AKT3 found?",
            ]
        )
    )


def test_each_question_keeps_the_passages_it_retrieved(tmp_path: Path) -> None:
    asked_run(tmp_path)

    retrieved = read_json_lines(tmp_path / RETRIEVED_FILE, Retrieval, lines_max=QUESTIONS_MAX)
    assert [len(line.passages) for line in retrieved] == [40] * 5


def test_the_pilot_asks_every_template_for_every_target(tmp_path: Path) -> None:
    asked_run(tmp_path)

    pilot = read_json_lines(tmp_path / PILOT_FILE, PilotAnswer, lines_max=QUESTIONS_MAX)
    assert sorted(line.query for line in pilot) == sorted(
        f"{start} AKT{number} {end}"
        for number in (1, 2, 3)
        for start, end in (("Where is", "found?"), ("What does", "do?"))
    )


def test_corpus_settings_above_the_articles_a_symbol_keeps_are_refused() -> None:
    over_the_article_cap = {
        "source": "test",
        "articles_per_symbol_max": ARTICLES_PER_SYMBOL_MAX + 1,
        "passage_chars_min": 40,
    }

    with pytest.raises(ValidationError) as refused:
        _ = CorpusSettings.model_validate_json(json.dumps(over_the_article_cap))

    assert [error["loc"] for error in refused.value.errors()] == [("articles_per_symbol_max",)]
