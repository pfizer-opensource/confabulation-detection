import asyncio
from collections.abc import Sequence

import litellm
import pytest
from litellm.exceptions import (
    APIConnectionError,
    BadGatewayError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from pydantic import ValidationError

from confabulation.backoff import BACKOFF_SECONDS, REQUEST_ATTEMPTS_MAX, RetriesExhaustedError
from confabulation.gateway import (
    REPLY_CHARS_MAX,
    RefusedRequestError,
    ReplyTooLongError,
    UnreadableResponseError,
    embedding_rows,
    provider_reply,
    reply_text,
)

PROVIDER = "openai"
MODEL = "gpt-4.1-mini"


class Provider:
    def __init__(self, failures: Sequence[Exception]) -> None:
        self.failures: Sequence[Exception] = failures
        self.calls: int = 0
        self.waits: list[float] = []

    async def send(self, prompt: str) -> str:
        self.calls += 1
        if self.calls <= len(self.failures):
            raise self.failures[self.calls - 1]
        return f"reply to {prompt}"

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)


def rate_limit() -> RateLimitError:
    return RateLimitError("slow down", llm_provider=PROVIDER, model=MODEL)


def test_a_rate_limit_is_waited_out_and_the_reply_returned() -> None:
    provider = Provider([rate_limit(), rate_limit()])

    reply = asyncio.run(provider_reply(provider.send, "prompt", provider.sleep))

    assert (reply, provider.waits) == ("reply to prompt", [2.0, 4.0])


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(Timeout("slow", llm_provider=PROVIDER, model=MODEL), id="a timeout"),
        pytest.param(
            APIConnectionError("reset", llm_provider=PROVIDER, model=MODEL), id="a lost connection"
        ),
        pytest.param(
            InternalServerError("oops", llm_provider=PROVIDER, model=MODEL), id="a server error"
        ),
        pytest.param(
            ServiceUnavailableError("down", llm_provider=PROVIDER, model=MODEL),
            id="an unavailable service",
        ),
        pytest.param(
            BadGatewayError("proxy", llm_provider=PROVIDER, model=MODEL), id="a bad gateway"
        ),
    ],
)
def test_a_transient_failure_is_sent_again(failure: Exception) -> None:
    provider = Provider([failure])

    reply = asyncio.run(provider_reply(provider.send, "prompt", provider.sleep))

    assert (reply, provider.calls) == ("reply to prompt", 2)


def test_a_provider_that_never_recovers_is_given_up_after_five_attempts() -> None:
    provider = Provider([rate_limit() for _ in range(REQUEST_ATTEMPTS_MAX)])

    with pytest.raises(RetriesExhaustedError) as exhausted:
        _ = asyncio.run(provider_reply(provider.send, "prompt", provider.sleep))

    assert (exhausted.value.attempts, provider.calls) == (5, 5)
    assert provider.waits == list(BACKOFF_SECONDS)


def test_giving_up_names_the_last_failure() -> None:
    provider = Provider([rate_limit() for _ in range(REQUEST_ATTEMPTS_MAX)])

    with pytest.raises(RetriesExhaustedError) as exhausted:
        _ = asyncio.run(provider_reply(provider.send, "prompt", provider.sleep))

    assert (exhausted.value.last_error, exhausted.value.last_message) == (
        "RateLimitError",
        "litellm.RateLimitError: slow down",
    )


def test_a_refused_request_is_not_sent_again() -> None:
    provider = Provider(
        [BadRequestError("context window exceeded", llm_provider=PROVIDER, model=MODEL)]
    )

    with pytest.raises(RefusedRequestError) as refusal:
        _ = asyncio.run(provider_reply(provider.send, "prompt", provider.sleep))

    assert refusal.value.reason == "litellm.BadRequestError: context window exceeded"
    assert (provider.calls, provider.waits) == (1, [])


def test_the_text_of_a_litellm_response_is_the_reply() -> None:
    response = asyncio.run(
        litellm.acompletion(
            model="openai/gpt-4.1-mini",
            messages=[{"role": "user", "content": "grade"}],
            mock_response='["strong"]',
            api_key="offline",
        )
    )

    assert reply_text(response) == '["strong"]'


@pytest.mark.parametrize(
    ("response", "locations"),
    [
        pytest.param(
            {"choices": [{"message": {"content": None}}]},
            [("choices", 0, "message", "content"), ("choices",)],
            id="no text",
        ),
        pytest.param(
            {"choices": [{"message": {"content": "a"}}, {"message": {"content": "b"}}]},
            [("choices",)],
            id="two choices",
        ),
        pytest.param({"choices": []}, [("choices",)], id="no choices"),
    ],
)
def test_a_response_without_one_bounded_text_reply_is_unreadable(
    response: dict[str, object], locations: list[tuple[str | int, ...]]
) -> None:
    with pytest.raises(UnreadableResponseError) as refusal:
        _ = reply_text(response)

    assert isinstance(refusal.value.__cause__, ValidationError)
    assert [error["loc"] for error in refusal.value.__cause__.errors()] == locations


def test_embeddings_are_read_in_input_order() -> None:
    response = litellm.EmbeddingResponse(
        data=[
            {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
            {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
        ],
        model="fake-embedding",
    )

    assert embedding_rows(response, 2).tolist() == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize(
    ("indexes", "reason"),
    [
        pytest.param(
            [0], "embeddings at indexes [0] for 2 texts", id="fewer embeddings than texts"
        ),
        pytest.param([0, 0], "embeddings at indexes [0, 0] for 2 texts", id="an index twice"),
    ],
)
def test_embeddings_that_do_not_cover_every_text_are_unreadable(
    indexes: list[int], reason: str
) -> None:
    response = litellm.EmbeddingResponse(
        data=[{"object": "embedding", "index": index, "embedding": [1.0]} for index in indexes],
        model="fake-embedding",
    )

    with pytest.raises(UnreadableResponseError) as refusal:
        _ = embedding_rows(response, 2)

    assert refusal.value.reason == reason


def test_embeddings_of_different_lengths_are_unreadable() -> None:
    response = litellm.EmbeddingResponse(
        data=[
            {"object": "embedding", "index": 0, "embedding": [1.0]},
            {"object": "embedding", "index": 1, "embedding": [1.0, 0.0]},
        ],
        model="fake-embedding",
    )

    with pytest.raises(UnreadableResponseError) as refusal:
        _ = embedding_rows(response, 2)

    assert refusal.value.reason == "embeddings of lengths [1, 2] in one batch"


def test_a_response_without_embeddings_is_unreadable() -> None:
    with pytest.raises(UnreadableResponseError) as refusal:
        _ = embedding_rows({"data": []}, 1)

    assert isinstance(refusal.value.__cause__, ValidationError)
    assert [error["loc"] for error in refusal.value.__cause__.errors()] == [("data",)]


def test_a_reply_past_its_length_bound_is_too_long() -> None:
    response = {"choices": [{"message": {"content": "x" * (REPLY_CHARS_MAX + 1)}}]}

    with pytest.raises(ReplyTooLongError) as refusal:
        _ = reply_text(response)

    assert refusal.value.chars == REPLY_CHARS_MAX + 1
