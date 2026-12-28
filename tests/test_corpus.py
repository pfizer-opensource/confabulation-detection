import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from confabulation.backoff import BACKOFF_SECONDS, REQUEST_ATTEMPTS_MAX
from confabulation.corpus import (
    EUROPE_PMC,
    PAGES_MAX,
    PASSAGES_PER_ARTICLE_MAX,
    RESPONSE_BYTES_MAX,
    Article,
    EuropePmc,
    EuropePmcRefusalError,
    EuropePmcUnreachableError,
    ResponseTooLargeError,
    TooManyPagesError,
    Unavailable,
    UnavailableReason,
    UnreadableSearchError,
    article_passages,
)

ARTICLE = """<article>
<front><abstract>
<p>TP53 binds DNA at <italic>response</italic> elements in many cell types.</p>
</abstract></front>
<body>
<sec><title>Results</title>
<p>Short.</p>
<p>MDM2   degrades TP53
 through ubiquitination in proliferating cells.</p>
</sec>
</body>
<back><ref-list>
<p>Reference paragraphs are not passages even when they are long enough.</p>
</ref-list></back>
</article>"""
EMPTY_RESULTS: dict[str, list[dict[str, str]]] = {"result": []}
PAGES: dict[str, dict[str, object]] = {
    "*": {"hitCount": 3, "nextCursorMark": "a", "resultList": {"result": [{"pmcid": "PMC1"}]}},
    "a": {"hitCount": 3, "nextCursorMark": "b", "resultList": {"result": [{"id": "x"}]}},
    "b": {"hitCount": 3, "nextCursorMark": "b", "resultList": {"result": [{"pmcid": "PMC3"}]}},
}


class Clock:
    def __init__(self) -> None:
        self.waits: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)


def search_page(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=json.dumps(PAGES[request.url.params["cursorMark"]]))


def ids_from(respond: httpx.MockTransport, limit: int) -> list[str]:
    async def session() -> list[str]:
        async with httpx.AsyncClient(transport=respond) as client:
            return await EuropePmc(client, Clock().sleep).open_access_ids("TP53", limit)

    return asyncio.run(session())


def article_from(respond: httpx.MockTransport, clock: Clock) -> Article | Unavailable:
    async def session() -> Article | Unavailable:
        async with httpx.AsyncClient(transport=respond) as client:
            return await EuropePmc(client, clock.sleep).article("PMC1")

    return asyncio.run(session())


def test_article_passages_are_abstract_and_body_paragraphs_of_forty_characters() -> None:
    assert article_passages(ARTICLE) == [
        "TP53 binds DNA at response elements in many cell types.",
        "MDM2 degrades TP53 through ubiquitination in proliferating cells.",
    ]


def test_ids_are_collected_until_the_cursor_stops_moving() -> None:
    assert ids_from(httpx.MockTransport(search_page), 10) == ["PMC1", "PMC3"]


def test_ids_stop_when_the_search_gives_no_next_cursor() -> None:
    def last_page(_: httpx.Request) -> httpx.Response:
        body = {"hitCount": 1, "resultList": {"result": [{"pmcid": "PMC1"}]}}
        return httpx.Response(200, content=json.dumps(body))

    assert ids_from(httpx.MockTransport(last_page), 10) == ["PMC1"]


def test_a_search_asks_for_open_access_articles_naming_the_symbol() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return search_page(request)

    _ = ids_from(httpx.MockTransport(respond), 10)

    assert requests[0].url.params["query"] == '"TP53" AND OPEN_ACCESS:y AND IN_EPMC:y'


def test_ids_stop_at_the_requested_limit() -> None:
    assert ids_from(httpx.MockTransport(search_page), 1) == ["PMC1"]


def test_a_search_that_never_ends_stops_at_the_page_limit() -> None:
    pages: list[str] = []

    def endless(request: httpx.Request) -> httpx.Response:
        pages.append(request.url.params["cursorMark"])
        body = {"hitCount": 1, "nextCursorMark": f"c{len(pages)}", "resultList": EMPTY_RESULTS}
        return httpx.Response(200, content=json.dumps(body))

    with pytest.raises(TooManyPagesError) as stopped:
        _ = ids_from(httpx.MockTransport(endless), 10)

    assert (stopped.value.symbol, stopped.value.pages, len(pages)) == ("TP53", PAGES_MAX, PAGES_MAX)


def test_a_search_reply_without_its_result_list_is_unreadable() -> None:
    def no_results(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps({"hitCount": 0}))

    with pytest.raises(UnreadableSearchError) as refusal:
        _ = ids_from(httpx.MockTransport(no_results), 10)

    assert refusal.value.query == '"TP53" AND OPEN_ACCESS:y AND IN_EPMC:y'


def test_the_document_count_is_the_search_hit_count() -> None:
    async def session() -> int:
        async with httpx.AsyncClient(transport=httpx.MockTransport(search_page)) as client:
            return await EuropePmc(client, Clock().sleep).document_count("TP53")

    assert asyncio.run(session()) == 3


@pytest.mark.parametrize(
    ("status", "body", "article"),
    [
        pytest.param(
            200,
            ARTICLE,
            Article(
                pmcid="PMC1",
                passages=(
                    "TP53 binds DNA at response elements in many cell types.",
                    "MDM2 degrades TP53 through ubiquitination in proliferating cells.",
                ),
            ),
            id="an article",
        ),
        pytest.param(
            404,
            "",
            Unavailable(pmcid="PMC1", reason=UnavailableReason.NO_FULL_TEXT),
            id="no full text",
        ),
        pytest.param(
            200,
            "<article><p>unclosed",
            Unavailable(pmcid="PMC1", reason=UnavailableReason.UNREADABLE_XML),
            id="unreadable XML",
        ),
    ],
)
def test_an_article_is_its_passages_or_unavailable_with_the_reason(
    status: int, body: str, article: Article | Unavailable
) -> None:
    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=body)

    assert article_from(httpx.MockTransport(respond), Clock()) == article


def test_an_article_keeps_only_its_first_passages_past_the_bound() -> None:
    passages = [
        f"Passage {number:05d} about TP53 binding DNA in cells."
        for number in range(PASSAGES_PER_ARTICLE_MAX + 1)
    ]
    body = "".join(f"<p>{passage}</p>" for passage in passages)

    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=f"<article><body>{body}</body></article>")

    article = article_from(httpx.MockTransport(respond), Clock())

    assert article == Article(pmcid="PMC1", passages=tuple(passages[:PASSAGES_PER_ARTICLE_MAX]))


def test_a_server_error_is_retried_until_the_server_answers() -> None:
    statuses = [503, 500]

    def respond(_: httpx.Request) -> httpx.Response:
        if 0 < len(statuses):
            return httpx.Response(statuses.pop(0))
        return httpx.Response(404)

    clock = Clock()

    assert article_from(httpx.MockTransport(respond), clock) == Unavailable(
        pmcid="PMC1", reason=UnavailableReason.NO_FULL_TEXT
    )
    assert clock.waits == [2.0, 4.0]


def test_a_server_that_never_recovers_is_given_up_with_its_last_status() -> None:
    calls: list[httpx.Request] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500)

    clock = Clock()

    with pytest.raises(EuropePmcUnreachableError) as refusal:
        _ = article_from(httpx.MockTransport(refuse), clock)

    assert (refusal.value.url, refusal.value.attempts, refusal.value.failure) == (
        f"{EUROPE_PMC}/PMC1/fullTextXML",
        REQUEST_ATTEMPTS_MAX,
        "status 500",
    )
    assert (len(calls), clock.waits) == (REQUEST_ATTEMPTS_MAX, list(BACKOFF_SECONDS))


def test_a_timeout_is_retried() -> None:
    timeouts = [httpx.ReadTimeout("slow")]

    def respond(request: httpx.Request) -> httpx.Response:
        if 0 < len(timeouts):
            raise timeouts.pop(0)
        return search_page(request)

    assert ids_from(httpx.MockTransport(respond), 1) == ["PMC1"]


def test_a_search_server_error_past_the_retries_is_unreachable() -> None:
    def refuse(_: httpx.Request) -> httpx.Response:
        return httpx.Response(502)

    with pytest.raises(EuropePmcUnreachableError) as refusal:
        _ = ids_from(httpx.MockTransport(refuse), 10)

    assert (refusal.value.url, refusal.value.failure) == (f"{EUROPE_PMC}/search", "status 502")


def test_a_client_error_is_refused_without_retrying() -> None:
    calls: list[httpx.Request] = []

    def forbid(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(403)

    with pytest.raises(EuropePmcRefusalError) as refusal:
        _ = article_from(httpx.MockTransport(forbid), Clock())

    assert (refusal.value.status, len(calls)) == (403, 1)


def test_a_rate_limit_is_retried_with_the_same_backoff() -> None:
    statuses = [429, 429]

    def respond(request: httpx.Request) -> httpx.Response:
        if 0 < len(statuses):
            return httpx.Response(statuses.pop(0))
        return search_page(request)

    clock = Clock()

    async def session() -> list[str]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await EuropePmc(client, clock.sleep).open_access_ids("TP53", 1)

    assert asyncio.run(session()) == ["PMC1"]
    assert clock.waits == [2.0, 4.0]


def test_a_reply_declaring_more_than_the_bound_is_refused() -> None:
    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-length": str(RESPONSE_BYTES_MAX + 1)})

    with pytest.raises(ResponseTooLargeError) as refusal:
        _ = article_from(httpx.MockTransport(respond), Clock())

    assert (refusal.value.url, refusal.value.size_bytes) == (
        f"{EUROPE_PMC}/PMC1/fullTextXML",
        RESPONSE_BYTES_MAX + 1,
    )


CHUNK_BYTES = 1024 * 1024


async def endless_body() -> AsyncIterator[bytes]:
    chunk = b"x" * CHUNK_BYTES
    while True:
        yield chunk


def test_a_reply_streaming_past_the_bound_is_cut_off() -> None:
    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=endless_body())

    with pytest.raises(ResponseTooLargeError) as refusal:
        _ = article_from(httpx.MockTransport(respond), Clock())

    assert refusal.value.size_bytes == RESPONSE_BYTES_MAX + CHUNK_BYTES
