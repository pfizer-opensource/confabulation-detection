import asyncio
import json

import pytest
from pydantic import TypeAdapter, ValidationError

from confabulation.replies import (
    REPLY_ATTEMPTS_MAX,
    TRAILING_COMMA_REPAIRS_MAX,
    MalformedReplyError,
    balanced_json,
    filled,
    json_reply,
    json_text,
    read_repair_prompt,
    replied,
)
from tests.fakes import last_reason, scripted

PARSER_ERROR = "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"
REPAIR_REQUEST = (
    "The text in <broken_json> was intended to be JSON but failed to parse. "
    "Return the complete corrected JSON only. Preserve the intended data and do not add "
    "an explanation, Markdown fences, or any text outside the JSON.\n\n"
    f"<parser_error>{PARSER_ERROR}</parser_error>\n"
    "<broken_json>\n{broken\n</broken_json>"
)


NUMBERS = TypeAdapter(list[int])


def numbers(text: str) -> list[int]:
    try:
        return NUMBERS.validate_json(text)
    except ValidationError as error:
        raise MalformedReplyError(text, "not a list of numbers") from error


def test_a_placeholder_is_replaced_and_json_braces_are_left() -> None:
    assert filled('{"x": 1} {query}', {"query": "q"}) == '{"x": 1} q'


@pytest.mark.parametrize(
    ("template", "values"),
    [
        pytest.param("{query} {other}", {"query": "q"}, id="a placeholder without a value"),
        pytest.param("{query}", {"query": "q", "other": "o"}, id="a value without a placeholder"),
        pytest.param("{query} {query}", {"query": "q"}, id="a placeholder twice"),
    ],
)
def test_a_template_and_values_that_disagree_are_a_programmer_error(
    template: str, values: dict[str, str]
) -> None:
    with pytest.raises(AssertionError, match="placeholders"):
        _ = filled(template, values)


def test_a_reply_unusable_every_time_is_refused_with_the_last_reply() -> None:
    model = scripted([f"reply {attempt}" for attempt in range(REPLY_ATTEMPTS_MAX)])

    def parse(reply: str) -> str:
        raise MalformedReplyError(reply, "unusable")

    with pytest.raises(MalformedReplyError) as refusal:
        _ = asyncio.run(replied("ask", parse, model.complete))

    assert (refusal.value.reply, refusal.value.reason) == (
        f"reply {REPLY_ATTEMPTS_MAX - 1}",
        f"no usable reply in {REPLY_ATTEMPTS_MAX} attempts",
    )


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param('```json\n{"a": 1}\n```', id="fenced"),
        pytest.param('Here it is: {"a": 1} done', id="surrounded"),
        pytest.param('{"a": 1,}', id="trailing comma"),
    ],
)
def test_a_fenced_surrounded_or_trailing_comma_reply_reads_as_its_json(reply: str) -> None:
    assert json.loads(json_text(reply)) == {"a": 1}


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        pytest.param('{"a": 1}{"b": 2}', "another JSON value follows the first", id="two objects"),
        pytest.param("[1] then [2]", "another JSON value follows the first", id="two lists"),
        pytest.param('{"a": NaN}', "NaN is not JSON", id="NaN"),
        pytest.param("[1, -Infinity]", "-Infinity is not JSON", id="infinity"),
    ],
)
def test_a_reply_of_two_json_values_or_a_non_finite_number_is_not_json(
    reply: str, reason: str
) -> None:
    with pytest.raises(json.JSONDecodeError) as refused:
        _ = json_text(reply)

    assert refused.value.msg == reason


def test_prose_with_braces_after_the_json_is_not_a_second_value() -> None:
    assert json.loads(json_text('{"a": 1} then {x}')) == {"a": 1}


@pytest.mark.parametrize(
    ("reply", "parsed"),
    [
        pytest.param('Note {x}\n```\n{"a": 1}\n```', {"a": 1}, id="plain fence"),
        pytest.param('Note {x}\n```json\n{"a": "`"}\n```', {"a": "`"}, id="a backtick inside"),
    ],
)
def test_a_fenced_reply_reads_as_the_json_inside_its_first_fence(
    reply: str, parsed: dict[str, str | int]
) -> None:
    assert json.loads(json_text(reply)) == parsed


def test_a_reply_with_more_trailing_commas_than_the_bound_is_asked_again_and_repaired() -> None:
    reply = "1"
    for _ in range(TRAILING_COMMA_REPAIRS_MAX + 1):
        reply = f"[{reply},]"
    model = scripted([reply, reply, "[1]"])

    parsed = asyncio.run(json_reply("ask", numbers, model.complete, repair=read_repair_prompt()))

    assert (parsed, len(model.prompts)) == ([1], 3)
    assert f"more than {TRAILING_COMMA_REPAIRS_MAX} trailing commas" in model.prompts[2]


def test_braces_and_escaped_quotes_inside_strings_do_not_close_the_json() -> None:
    text = 'note {"a": "}{", "b": "\\"}"} tail'

    assert balanced_json(text) == '{"a": "}{", "b": "\\"}"}'


def test_a_repair_request_from_its_prompt_file_sends_the_bytes_it_always_sent() -> None:
    model = scripted(["{broken", "{broken", "[1]"])

    reply = asyncio.run(
        json_reply("decompose x", numbers, model.complete, repair=read_repair_prompt())
    )

    assert reply == [1]
    assert model.prompts == ["decompose x", "decompose x", REPAIR_REQUEST]


def test_a_repair_reply_that_is_still_unreadable_is_refused_with_the_parser_error() -> None:
    model = scripted(["{broken", "{broken", "{still"])

    with pytest.raises(MalformedReplyError) as refusal:
        _ = asyncio.run(
            json_reply("decompose x", numbers, model.complete, repair=read_repair_prompt())
        )

    assert (refusal.value.reply, refusal.value.reason, last_reason(refusal.value)) == (
        "{still",
        f"no usable reply in {REPLY_ATTEMPTS_MAX} attempts",
        PARSER_ERROR,
    )


def test_a_reply_that_misses_its_schema_is_asked_again_like_undecodable_json() -> None:
    model = scripted(['{"a": 1}', "[2]"])

    reply = asyncio.run(json_reply("ask", numbers, model.complete, repair=read_repair_prompt()))

    assert (reply, model.prompts) == ([2], ["ask", "ask"])


def test_a_reply_that_misses_its_schema_every_time_is_never_sent_for_repair() -> None:
    model = scripted(['{"a": 1}', '{"a": 2}', '```json\n{"a": 3}\n```'])

    with pytest.raises(MalformedReplyError) as refusal:
        _ = asyncio.run(json_reply("ask", numbers, model.complete, repair=read_repair_prompt()))

    assert (refusal.value.reply, last_reason(refusal.value), model.prompts) == (
        '```json\n{"a": 3}\n```',
        "not a list of numbers",
        ["ask", "ask", "ask"],
    )


def test_a_schema_miss_after_two_undecodable_replies_is_refused_with_the_raw_reply() -> None:
    model = scripted(["{broken", "{broken", 'Here: {"a": 1}'])

    with pytest.raises(MalformedReplyError) as refusal:
        _ = asyncio.run(json_reply("ask", numbers, model.complete, repair=read_repair_prompt()))

    assert (refusal.value.reply, last_reason(refusal.value)) == (
        'Here: {"a": 1}',
        "not a list of numbers",
    )
