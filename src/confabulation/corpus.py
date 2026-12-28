import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus
from typing import Annotated, ClassVar, Final
from xml.etree.ElementTree import Element, ParseError

import httpx
from defusedxml.ElementTree import fromstring
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from confabulation.backoff import RetriesExhaustedError, Sleep, retried
from confabulation.whitespace import single_spaced

EUROPE_PMC: Final = "https://www.ebi.ac.uk/europepmc/webservices/rest"
PAGE_SIZE: Final = 1000
PAGES_MAX: Final = 50
ARTICLES_PER_SYMBOL_MAX: Final = 200
PASSAGE_CHARS_MIN: Final = 40
PASSAGES_PER_ARTICLE_MAX: Final = 2_000
EUROPE_PMC_REQUESTS_IN_FLIGHT_MAX: Final = 4
TIMEOUT_SECONDS: Final = 60.0
RESPONSE_BYTES_MAX: Final = 64 * 1024 * 1024
CONTENT_LENGTH: Final = "content-length"
DEFAULT_ENCODING: Final = "utf-8"
FIRST_CURSOR: Final = "*"
OPEN_ACCESS: Final = "OPEN_ACCESS:y AND IN_EPMC:y"

LOGGER: Final = logging.getLogger(__name__)


class SearchHit(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    pmcid: str | None = None


class ResultList(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    result: Annotated[tuple[SearchHit, ...], Field(max_length=PAGE_SIZE)]


class Search(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    hit_count: Annotated[int, Field(alias="hitCount", ge=0)]
    next_cursor: Annotated[str | None, Field(alias="nextCursorMark")] = None
    results: Annotated[ResultList, Field(alias="resultList")]


class Article(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    pmcid: str
    passages: Annotated[tuple[str, ...], Field(max_length=PASSAGES_PER_ARTICLE_MAX)]


class UnavailableReason(StrEnum):
    NO_FULL_TEXT = "no full text"
    UNREADABLE_XML = "unreadable XML"


class Unavailable(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    pmcid: str
    reason: UnavailableReason


@dataclass(frozen=True, slots=True, kw_only=True)
class Fetched:
    status: int
    body: bytes
    encoding: str

    @property
    def text(self) -> str:
        return self.body.decode(self.encoding, errors="replace")

    @property
    def succeeded(self) -> bool:
        return HTTPStatus.OK <= self.status < HTTPStatus.MULTIPLE_CHOICES


class EuropePmc:
    def __init__(self, client: httpx.AsyncClient, sleep: Sleep) -> None:
        self.client: httpx.AsyncClient = client
        self.sleep: Sleep = sleep
        self.in_flight: asyncio.Semaphore = asyncio.Semaphore(EUROPE_PMC_REQUESTS_IN_FLIGHT_MAX)

    async def document_count(self, symbol: str) -> int:
        return (await self._searched(_symbol_query(symbol), FIRST_CURSOR, page_size=1)).hit_count

    async def open_access_ids(self, symbol: str, limit: int) -> list[str]:
        ids: list[str] = []
        cursor = FIRST_CURSOR
        for _ in range(PAGES_MAX):
            page = await self._searched(_symbol_query(symbol), cursor, page_size=PAGE_SIZE)
            listed = [hit.pmcid for hit in page.results.result if hit.pmcid is not None]
            if len(listed) < len(page.results.result):
                skipped = len(page.results.result) - len(listed)
                LOGGER.info("%s: skipped %d search hits without a PMC id", symbol, skipped)
            ids.extend(listed)
            if limit <= len(ids):
                return ids[:limit]
            if page.next_cursor is None or page.next_cursor == cursor:
                return ids
            cursor = page.next_cursor
        raise TooManyPagesError(symbol, PAGES_MAX)

    async def article(self, pmcid: str) -> Article | Unavailable:
        url = f"{EUROPE_PMC}/{pmcid}/fullTextXML"
        response = await self._fetched(url, {})
        if response.status == HTTPStatus.NOT_FOUND:
            return Unavailable(pmcid=pmcid, reason=UnavailableReason.NO_FULL_TEXT)
        _refuse_unless_success(url, response)
        try:
            passages = article_passages(response.text)
        except ParseError:
            return Unavailable(pmcid=pmcid, reason=UnavailableReason.UNREADABLE_XML)
        if PASSAGES_PER_ARTICLE_MAX < len(passages):
            dropped = len(passages) - PASSAGES_PER_ARTICLE_MAX
            LOGGER.warning(
                "%s: kept the first %d passages, dropped %d",
                pmcid,
                PASSAGES_PER_ARTICLE_MAX,
                dropped,
            )
        return Article(pmcid=pmcid, passages=tuple(passages[:PASSAGES_PER_ARTICLE_MAX]))

    async def _searched(self, query: str, cursor: str, *, page_size: int) -> Search:
        url = f"{EUROPE_PMC}/search"
        params = {
            "query": query,
            "format": "json",
            "resultType": "lite",
            "pageSize": page_size,
            "cursorMark": cursor,
        }
        response = await self._fetched(url, params)
        _refuse_unless_success(url, response)
        try:
            return Search.model_validate_json(response.body)
        except ValidationError as error:
            raise UnreadableSearchError(query, str(error)) from error

    async def _fetched(self, url: str, params: Mapping[str, str | int]) -> Fetched:
        try:
            return await retried(
                lambda: self._fetched_or_transient(url, params),
                transient=(TransientFetchError,),
                sleep=self.sleep,
            )
        except RetriesExhaustedError as error:
            raise EuropePmcUnreachableError(url, error.attempts, error.last_message) from error

    async def _fetched_or_transient(self, url: str, params: Mapping[str, str | int]) -> Fetched:
        try:
            async with self.in_flight:
                fetched = await self._fetched_once(url, params)
        except httpx.TransportError as error:
            raise TransientFetchError(f"{type(error).__name__}: {error}") from error
        if transient(fetched.status):
            raise TransientFetchError(f"status {fetched.status}")
        return fetched

    async def _fetched_once(self, url: str, params: Mapping[str, str | int]) -> Fetched:
        request = self.client.stream("GET", url, params=params, timeout=TIMEOUT_SECONDS)
        async with request as response:
            encoding = DEFAULT_ENCODING if response.encoding is None else response.encoding
            status = response.status_code
            if transient(status):
                return Fetched(status=status, body=b"", encoding=encoding)
            declared = [
                int(length)
                for length in response.headers.get_list(CONTENT_LENGTH)
                if length.isdigit()
            ]
            if any(RESPONSE_BYTES_MAX < length for length in declared):
                raise ResponseTooLargeError(url, max(declared))
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if RESPONSE_BYTES_MAX < len(body):
                    raise ResponseTooLargeError(url, len(body))
            return Fetched(status=status, body=bytes(body), encoding=encoding)


def transient(status: int) -> bool:
    return status == HTTPStatus.TOO_MANY_REQUESTS or HTTPStatus.INTERNAL_SERVER_ERROR <= status


def _symbol_query(symbol: str) -> str:
    return f'"{symbol}" AND {OPEN_ACCESS}'


def _refuse_unless_success(url: str, response: Fetched) -> None:
    if not response.succeeded:
        raise EuropePmcRefusalError(url, response.status)


class TooManyPagesError(Exception):
    def __init__(self, symbol: str, pages: int) -> None:
        super().__init__(f"{symbol}: more than {pages} result pages")
        self.symbol: str = symbol
        self.pages: int = pages


class UnreadableSearchError(Exception):
    def __init__(self, query: str, reason: str) -> None:
        super().__init__(f"Europe PMC search for {query}: unreadable reply: {reason}")
        self.query: str = query
        self.reason: str = reason


class ResponseTooLargeError(Exception):
    def __init__(self, url: str, size_bytes: int) -> None:
        super().__init__(f"{url}: at least {size_bytes} bytes, more than {RESPONSE_BYTES_MAX}")
        self.url: str = url
        self.size_bytes: int = size_bytes


class TransientFetchError(Exception):
    def __init__(self, failure: str) -> None:
        super().__init__(failure)
        self.failure: str = failure


class EuropePmcUnreachableError(Exception):
    def __init__(self, url: str, attempts: int, failure: str) -> None:
        super().__init__(f"{url}: no answer after {attempts} attempts, the last {failure}")
        self.url: str = url
        self.attempts: int = attempts
        self.failure: str = failure


class EuropePmcRefusalError(Exception):
    def __init__(self, url: str, status: int) -> None:
        super().__init__(f"{url}: refused with status {status}")
        self.url: str = url
        self.status: int = status


def article_passages(xml: str) -> list[str]:
    root = fromstring(xml)
    sections = [*root.iter("abstract"), *root.iter("body")]
    return [
        text
        for section in sections
        for paragraph in section.iter("p")
        if PASSAGE_CHARS_MIN <= len(text := _paragraph_text(paragraph))
    ]


def _paragraph_text(paragraph: Element) -> str:
    return single_spaced("".join(paragraph.itertext()))
