import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Annotated, ClassVar, Final

import litellm
import numpy as np
from litellm.exceptions import (
    APIConnectionError,
    BadGatewayError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from confabulation.backoff import Sleep, retried
from confabulation.model_settings import OUTPUT_TOKENS_MAX, ModelSettings
from confabulation.replies import Complete
from confabulation.retrieval import EMBED_BATCH_MAX, EMBEDDING_SIZE_MAX, Embed, Vectors

MODEL_REQUESTS_IN_FLIGHT_MAX: Final = 16
REQUEST_TIMEOUT_SECONDS: Final = 120.0
CHARS_PER_TOKEN_MAX: Final = 16
REPLY_CHARS_MAX: Final = OUTPUT_TOKENS_MAX * CHARS_PER_TOKEN_MAX
TRANSIENT: Final = (
    RateLimitError,
    Timeout,
    APIConnectionError,
    InternalServerError,
    ServiceUnavailableError,
    BadGatewayError,
)


class Response(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    choices: Annotated[tuple[Choice, ...], Field(min_length=1, max_length=1)]


class Choice(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    message: Message


class Message(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    content: str


class Embeddings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    data: Annotated[tuple[EmbeddingRow, ...], Field(min_length=1, max_length=EMBED_BATCH_MAX)]


class EmbeddingRow(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    index: int
    embedding: Annotated[tuple[float, ...], Field(min_length=1, max_length=EMBEDDING_SIZE_MAX)]


def completer(settings: ModelSettings) -> Complete:
    in_flight = asyncio.Semaphore(MODEL_REQUESTS_IN_FLIGHT_MAX)

    async def send(prompt: str) -> str:
        response = await litellm.acompletion(
            model=settings.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            api_base=settings.api_base,
            timeout=REQUEST_TIMEOUT_SECONDS,
            num_retries=0,
            stream=False,
        )
        assert isinstance(response, litellm.ModelResponse), type(response)
        return reply_text(response)

    async def complete(prompt: str) -> str:
        async with in_flight:
            return await provider_reply(send, prompt, asyncio.sleep)

    return complete


def embedder(model: str, api_base: str | None) -> Embed:
    in_flight = asyncio.Semaphore(MODEL_REQUESTS_IN_FLIGHT_MAX)

    async def send(texts: Sequence[str]) -> Vectors:
        response = await litellm.aembedding(
            model=model,
            input=list(texts),
            api_base=api_base,
            timeout=REQUEST_TIMEOUT_SECONDS,
            num_retries=0,
        )
        return embedding_rows(response, len(texts))

    async def embed(texts: Sequence[str]) -> Vectors:
        async with in_flight:
            return await provider_reply(send, texts, asyncio.sleep)

    return embed


def embedding_rows(response: object, count: int) -> Vectors:
    try:
        parsed = Embeddings.model_validate(response, from_attributes=True)
    except ValidationError as error:
        raise UnreadableResponseError(str(error)) from error
    rows = sorted(parsed.data, key=lambda row: row.index)
    indexes = [row.index for row in rows]
    if indexes != list(range(count)):
        raise UnreadableResponseError(f"embeddings at indexes {indexes} for {count} texts")
    widths = sorted({len(row.embedding) for row in rows})
    if len(widths) != 1:
        raise UnreadableResponseError(f"embeddings of lengths {widths} in one batch")
    return np.array([row.embedding for row in rows], dtype=np.float32)


def reply_text(response: object) -> str:
    try:
        parsed = Response.model_validate(response, from_attributes=True)
    except ValidationError as error:
        raise UnreadableResponseError(str(error)) from error
    (choice,) = parsed.choices
    content = choice.message.content
    if REPLY_CHARS_MAX < len(content):
        raise ReplyTooLongError(len(content))
    return content


class UnreadableResponseError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(f"the model's response has no single text reply: {reason}")
        self.reason: str = reason


class ReplyTooLongError(Exception):
    def __init__(self, chars: int) -> None:
        super().__init__(f"the model's reply has {chars} characters, more than {REPLY_CHARS_MAX}")
        self.chars: int = chars


async def provider_reply[Request, Reply](
    send: Callable[[Request], Awaitable[Reply]], request: Request, sleep: Sleep
) -> Reply:
    try:
        return await retried(lambda: send(request), transient=TRANSIENT, sleep=sleep)
    except BadRequestError as error:
        raise RefusedRequestError(str(error)) from error


class RefusedRequestError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(f"the model refused the request: {reason}")
        self.reason: str = reason
