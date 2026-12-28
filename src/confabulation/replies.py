import json
import re
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from importlib.resources import files
from typing import Annotated, Final, Never

from pydantic import ConfigDict, Field, ValidationError

REPLY_ATTEMPTS_MAX: Final = 3
REPLY_EXCERPT_CHARS: Final = 200
PLACEHOLDER: Final = re.compile(r"\{(\w+)\}")
FENCED_JSON: Final = re.compile(r"```(?:json)?(.*?)```", re.DOTALL)
TRAILING_COMMA_REPAIRS_MAX: Final = 500
REPLY_FIELD_CHARS_MAX: Final = 16_384
REPLY_CONFIG: Final = ConfigDict(frozen=True, extra="ignore", strict=True)
assert 1 < REPLY_ATTEMPTS_MAX, "a reply refused once is asked again"

type Complete = Callable[[str], Awaitable[str]]
type ReplyText = Annotated[str, Field(max_length=REPLY_FIELD_CHARS_MAX)]


def read_prompt(*path: str) -> str:
    return files("confabulation").joinpath("prompts", *path).read_text(encoding="utf-8")


def read_repair_prompt() -> str:
    return read_prompt("json-repair.txt")


def filled(template: str, values: Mapping[str, str]) -> str:
    placeholders = sorted(PLACEHOLDER.findall(template))
    assert placeholders == sorted(values), (
        f"placeholders {placeholders} for values {sorted(values)}"
    )
    return PLACEHOLDER.sub(lambda found: values[found.group(1)], template)


async def replied[Parsed](
    prompt: str, parse: Callable[[str], Parsed], complete: Complete
) -> Parsed:
    return await attempted(prompt, parse, complete, final_request=lambda _refused: prompt)


async def json_reply[Parsed](
    prompt: str, parse: Callable[[str], Parsed], complete: Complete, *, repair: str
) -> Parsed:
    def final_request(refused: MalformedReplyError) -> str:
        match refused:
            case UndecodableReplyError():
                return filled(
                    repair, {"parser_error": refused.reason, "broken_json": refused.reply}
                )
            case _:
                return prompt

    return await attempted(
        prompt, lambda reply: json_parsed(reply, parse), complete, final_request=final_request
    )


async def attempted[Parsed](
    prompt: str,
    parse: Callable[[str], Parsed],
    complete: Complete,
    *,
    final_request: Callable[[MalformedReplyError], str],
) -> Parsed:
    request, reply = prompt, ""
    refused: MalformedReplyError | None = None
    for attempt in range(REPLY_ATTEMPTS_MAX):
        reply = await complete(request)
        try:
            return parse(reply)
        except MalformedReplyError as error:
            refused = error
            request = final_request(error) if attempt + 2 == REPLY_ATTEMPTS_MAX else prompt
    raise MalformedReplyError(
        reply, f"no usable reply in {REPLY_ATTEMPTS_MAX} attempts"
    ) from refused


class MalformedReplyError(Exception):
    def __init__(self, reply: str, reason: str) -> None:
        super().__init__(f"{reason}: {reply[:REPLY_EXCERPT_CHARS]!r}")
        self.reply: str = reply
        self.reason: str = reason


class UndecodableReplyError(MalformedReplyError):
    pass


def validated[Parsed](reply: str, validate: Callable[[str], Parsed], *, refusal: str) -> Parsed:
    try:
        return validate(reply)
    except ValidationError as error:
        raise MalformedReplyError(reply, refusal) from error


def json_parsed[Parsed](reply: str, parse: Callable[[str], Parsed]) -> Parsed:
    try:
        text = json_text(reply)
    except json.JSONDecodeError as error:
        raise UndecodableReplyError(reply, str(error)) from error
    try:
        return parse(text)
    except MalformedReplyError as error:
        raise MalformedReplyError(reply, error.reason) from error


def json_text(reply: str) -> str:
    fenced = FENCED_JSON.search(reply)
    return single_json((reply if fenced is None else fenced.group(1)).strip())


def single_json(cleaned: str) -> str:
    balanced = balanced_json(cleaned)
    if balanced is None or balanced == cleaned:
        return comma_repaired(cleaned)
    with suppress(json.JSONDecodeError):
        return comma_repaired(cleaned)
    end = cleaned.index(balanced) + len(balanced)
    follower = balanced_json(cleaned[end:])
    if follower is not None and decode_error(follower) is None:
        raise json.JSONDecodeError("another JSON value follows the first", cleaned, end)
    return comma_repaired(balanced)


def comma_repaired(text: str) -> str:
    original = decode_error(text)
    if original is None:
        return text
    error = original
    repaired = text
    for _ in range(TRAILING_COMMA_REPAIRS_MAX):
        if "trailing comma" not in error.msg.lower() or repaired[error.pos : error.pos + 1] != ",":
            raise original
        repaired = repaired[: error.pos] + repaired[error.pos + 1 :]
        error = decode_error(repaired)
        if error is None:
            return repaired
    raise json.JSONDecodeError(
        f"more than {TRAILING_COMMA_REPAIRS_MAX} trailing commas", text, original.pos
    )


def decode_error(text: str) -> json.JSONDecodeError | None:
    def refused(constant: str) -> Never:
        raise json.JSONDecodeError(f"{constant} is not JSON", text, text.index(constant))

    try:
        json.loads(text, parse_constant=refused)
    except json.JSONDecodeError as error:
        return error
    return None


def balanced_json(text: str) -> str | None:
    start = next((index for index, char in enumerate(text) if char in "[{"), None)
    if start is None:
        return None
    depth, in_string, escaped = 0, False, False
    for index, char in enumerate(text[start:], start=start):
        if in_string:
            escaped, in_string = (False, True) if escaped else (char == "\\", char != '"')
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None
