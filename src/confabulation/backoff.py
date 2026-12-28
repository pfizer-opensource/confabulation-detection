from collections.abc import Awaitable, Callable
from typing import Final

BACKOFF_SECONDS: Final = (2.0, 4.0, 8.0, 16.0)
REQUEST_ATTEMPTS_MAX: Final = len(BACKOFF_SECONDS) + 1

type Sleep = Callable[[float], Awaitable[None]]


async def retried[Reply](
    send: Callable[[], Awaitable[Reply]], *, transient: tuple[type[Exception], ...], sleep: Sleep
) -> Reply:
    last: Exception | None = None
    for attempt in range(REQUEST_ATTEMPTS_MAX):
        if 0 < attempt:
            await sleep(BACKOFF_SECONDS[attempt - 1])
        try:
            return await send()
        except transient as error:
            last = error
    assert last is not None, "every attempt failed, so one error was kept"
    raise RetriesExhaustedError(
        REQUEST_ATTEMPTS_MAX, last_error=type(last).__name__, last_message=str(last)
    ) from last


class RetriesExhaustedError(Exception):
    def __init__(self, attempts: int, *, last_error: str, last_message: str) -> None:
        super().__init__(
            f"no reply after {attempts} attempts, the last {last_error}: {last_message}"
        )
        self.attempts: int = attempts
        self.last_error: str = last_error
        self.last_message: str = last_message
