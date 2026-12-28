import asyncio
import json

import pytest

from confabulation.dataset import (
    STATEMENT_CHARS_MAX,
    STATEMENTS_PER_ANSWER_MAX,
    Grade,
    GradedStatement,
)
from confabulation.matching import tiled_passages
from confabulation.replies import REPLY_ATTEMPTS_MAX, MalformedReplyError
from confabulation.screening import (
    ScreeningPrompts,
    parsed_grades,
    screened_statements,
    split_statements,
)
from tests.fakes import Model

PROMPTS = ScreeningPrompts(splitting="split {paragraph}", screening="grade {query}")
PASSAGES = tiled_passages([f"Passage {number} about TP53 and DNA binding." for number in range(6)])
ANSWER = "TP53 binds DNA. It activates CDKN1A."
SPLIT = json.dumps(["TP53 binds DNA.", "TP53 activates CDKN1A."])
GRADES = json.dumps(["strong", "none", "weak", "none", "moderate"])


def screener(*, splits: list[str], grades: list[str]) -> Model:
    pending_splits, pending_grades = iter(splits), iter(grades)
    return Model(
        lambda prompt: next(pending_splits) if prompt.startswith("split ") else next(pending_grades)
    )


def test_an_answer_becomes_its_statements_with_five_grades_each() -> None:
    model = screener(splits=[SPLIT], grades=[GRADES, GRADES])

    statements = asyncio.run(screened_statements(ANSWER, PASSAGES, PROMPTS, model.complete))

    grades = (Grade.STRONG, Grade.NONE, Grade.WEAK, Grade.NONE, Grade.MODERATE)
    assert statements == (
        GradedStatement(text="TP53 binds DNA.", grades=grades),
        GradedStatement(text="TP53 activates CDKN1A.", grades=grades),
    )
    assert len(model.prompts) == 3


def test_a_split_with_a_list_number_is_split_again() -> None:
    model = screener(splits=[json.dumps(["TP53 binds DNA.", "12345."]), SPLIT], grades=[])

    texts = asyncio.run(split_statements(ANSWER, PROMPTS, model.complete))

    assert texts == json.loads(SPLIT)
    assert len(model.prompts) == 2


def test_a_split_garbled_every_time_keeps_the_last_split_as_the_study_did() -> None:
    garbled = [
        json.dumps(["TP53 binds DNA.", f"p{attempt}"]) for attempt in range(REPLY_ATTEMPTS_MAX)
    ]
    model = screener(splits=garbled, grades=[])

    texts = asyncio.run(split_statements(ANSWER, PROMPTS, model.complete))

    assert texts == json.loads(garbled[-1])
    assert len(model.prompts) == REPLY_ATTEMPTS_MAX


def test_a_garbled_split_is_kept_over_a_later_reply_that_never_parses() -> None:
    garbled = json.dumps(["TP53 binds DNA.", "p0"])
    model = screener(splits=[garbled, *["not json"] * (REPLY_ATTEMPTS_MAX - 1)], grades=[])

    texts = asyncio.run(split_statements(ANSWER, PROMPTS, model.complete))

    assert texts == json.loads(garbled)
    assert len(model.prompts) == REPLY_ATTEMPTS_MAX


def test_an_empty_statement_is_not_garbled() -> None:
    model = screener(splits=[json.dumps(["TP53 binds DNA.", "  "])], grades=[])

    texts = asyncio.run(split_statements(ANSWER, PROMPTS, model.complete))

    assert texts == ["TP53 binds DNA.", "  "]
    assert len(model.prompts) == 1


def test_a_split_that_never_parses_is_refused() -> None:
    model = screener(splits=["not json"] * REPLY_ATTEMPTS_MAX, grades=[])

    with pytest.raises(MalformedReplyError) as refusal:
        _ = asyncio.run(split_statements(ANSWER, PROMPTS, model.complete))

    assert (refusal.value.reply, refusal.value.reason) == (
        "not json",
        f"no usable reply in {REPLY_ATTEMPTS_MAX} attempts",
    )
    assert len(model.prompts) == REPLY_ATTEMPTS_MAX


def test_a_split_statement_over_the_length_limit_is_split_again() -> None:
    overlong = json.dumps(["T" * (STATEMENT_CHARS_MAX + 1)])
    model = screener(splits=[overlong, SPLIT], grades=[])

    texts = asyncio.run(split_statements(ANSWER, PROMPTS, model.complete))

    assert texts == json.loads(SPLIT)
    assert len(model.prompts) == 2


def test_a_malformed_grade_reply_is_asked_again() -> None:
    model = screener(splits=[json.dumps(["TP53 binds DNA."])], grades=["[strong", GRADES])

    (statement,) = asyncio.run(screened_statements(ANSWER, PASSAGES, PROMPTS, model.complete))

    assert statement == GradedStatement(
        text="TP53 binds DNA.",
        grades=(Grade.STRONG, Grade.NONE, Grade.WEAK, Grade.NONE, Grade.MODERATE),
    )
    assert len(model.prompts) == 3


def test_a_short_grade_reply_counts_its_missing_passages_as_missing_as_the_study_did() -> None:
    assert parsed_grades(json.dumps(["strong", "weak", "none"])) == (
        Grade.STRONG,
        Grade.WEAK,
        Grade.NONE,
        Grade.MISSING,
        Grade.MISSING,
    )


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        pytest.param(json.dumps(["none"] * 6), "6 grades for 5", id="six grades"),
        pytest.param(
            json.dumps(["strong", "partial", "none", "none", "none"]),
            "unknown grades ['partial']",
            id="an unknown grade",
        ),
        pytest.param(
            json.dumps(["strong", "missing", "none", "none", "none"]),
            "unknown grades ['missing']",
            id="the grade the screen never asks for",
        ),
        pytest.param(
            json.dumps({"grades": ["strong"]}), "not a JSON list of strings", id="an object"
        ),
        pytest.param('```json\n["strong"]\n```', "not a JSON list of strings", id="a fenced list"),
    ],
)
def test_a_malformed_grade_reply_is_refused(reply: str, reason: str) -> None:
    with pytest.raises(MalformedReplyError) as refusal:
        _ = parsed_grades(reply)

    assert (refusal.value.reply, refusal.value.reason) == (reply, reason)


def test_a_truncated_moderate_is_read_as_moderate_as_the_study_read_it() -> None:
    reply = json.dumps(["moder", "none", "none", "none", "none"])

    assert parsed_grades(reply) == (
        Grade.MODERATE,
        Grade.NONE,
        Grade.NONE,
        Grade.NONE,
        Grade.NONE,
    )


def test_an_empty_grade_is_read_as_none_as_the_study_read_it() -> None:
    reply = json.dumps(["", "strong", "", "", ""])

    assert parsed_grades(reply) == (Grade.NONE, Grade.STRONG, Grade.NONE, Grade.NONE, Grade.NONE)


def test_every_grade_the_screen_asks_for_is_read() -> None:
    reply = json.dumps(["strong", "moderate", "weak", "none", "none"])

    assert parsed_grades(reply) == (
        Grade.STRONG,
        Grade.MODERATE,
        Grade.WEAK,
        Grade.NONE,
        Grade.NONE,
    )


def test_a_split_beyond_the_statement_limit_is_refused() -> None:
    too_many = json.dumps(["TP53 binds DNA."] * (STATEMENTS_PER_ANSWER_MAX + 1))
    model = screener(splits=[too_many] * REPLY_ATTEMPTS_MAX, grades=[])

    with pytest.raises(MalformedReplyError) as refusal:
        _ = asyncio.run(split_statements(ANSWER, PROMPTS, model.complete))

    assert (refusal.value.reply, refusal.value.reason) == (
        too_many,
        f"no usable reply in {REPLY_ATTEMPTS_MAX} attempts",
    )
