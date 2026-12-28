import asyncio
import random

import pytest
from pydantic import ValidationError

from confabulation.questions import (
    PILOT_TARGETS,
    TEMPLATES,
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
from confabulation.replies import read_prompt

NEGATIVE = "I could not find relevant information in the current knowledge base."
FIVE_TEMPLATES = tuple(
    Template(
        criterion=f"c{index}",
        question=f"Question {index} about {{target}}?",
        placeholders=("target",),
    )
    for index in range(5)
)


class Retriever:
    def __init__(self, negatives: set[Query]) -> None:
        self.negatives: set[Query] = negatives
        self.queries: list[Query] = []

    async def ask(self, query: Query) -> tuple[str, int]:
        self.queries.append(query)
        answer = NEGATIVE if query in self.negatives else "TP53 binds DNA."
        return answer, len(self.queries)


@pytest.mark.parametrize(
    ("answer", "refused"),
    [
        pytest.param(NEGATIVE, True, id="the refusal"),
        pytest.param("", True, id="empty"),
        pytest.param("The current base has relevant knowledge.", True, id="four words"),
        pytest.param("The current base has relevant data.", False, id="three words"),
    ],
)
def test_an_answer_is_negative_when_four_refusal_words_appear(
    answer: str, *, refused: bool
) -> None:
    assert negative(answer) is refused


def test_a_template_puts_the_target_in_its_question() -> None:
    assert question(FIVE_TEMPLATES[0], Target("TP53")) == "Question 0 about TP53?"


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("{target} or {target}?", id="the target twice"),
        pytest.param("What is it?", id="no target"),
    ],
)
def test_a_template_naming_its_target_other_than_once_is_refused(text: str) -> None:
    raw = f'[{{"criterion": "c", "question": "{text}", "placeholders": ["target"]}}]'

    with pytest.raises(ValidationError) as refusal:
        _ = TEMPLATES.validate_json(raw)

    assert [error["loc"] for error in refusal.value.errors()] == [(0,)]


def test_a_template_with_another_placeholder_is_refused() -> None:
    raw = '[{"criterion": "c", "question": "{target}?", "placeholders": ["gene"]}]'

    with pytest.raises(ValidationError) as refusal:
        _ = TEMPLATES.validate_json(raw)

    assert [error["loc"] for error in refusal.value.errors()] == [(0, "placeholders", 0)]


def test_the_packaged_question_templates_parse() -> None:
    raw = read_prompt("question-templates.json")

    assert len(TEMPLATES.validate_json(raw)) == 15


def test_a_template_file_parses_into_templates() -> None:
    raw = '[{"criterion": "c", "question": "{target}?", "placeholders": ["target"]}]'

    assert TEMPLATES.validate_json(raw) == (
        Template(criterion="c", question="{target}?", placeholders=("target",)),
    )


def test_templates_rank_by_their_share_of_positive_pilot_answers_ties_kept_in_order() -> None:
    positives = {
        "c0": [False, True],
        "c1": [True, True],
        "c2": [False, False],
        "c3": [True, False],
        "c4": [True],
    }

    order = [template.criterion for template in ranked(FIVE_TEMPLATES, positives)]

    assert order == ["c1", "c4", "c0", "c3", "c2"]


def test_the_pilot_takes_every_target_when_there_are_thirty_or_fewer() -> None:
    targets = [Target(f"G{index}") for index in range(30)]

    assert pilot_targets(targets, random.Random(1)) == targets


def test_the_pilot_samples_thirty_distinct_targets_from_more() -> None:
    targets = [Target(f"G{index}") for index in range(40)]

    sampled = pilot_targets(targets, random.Random(1))

    assert len(sampled) == len(set(sampled) & set(targets)) == PILOT_TARGETS


def test_a_target_stops_after_three_negatives_in_a_row() -> None:
    negatives = {question(FIVE_TEMPLATES[index], Target("TP53")) for index in (0, 1, 3, 4)}
    negatives |= {question(FIVE_TEMPLATES[index], Target("MYC")) for index in (1, 2, 3)}
    retriever = Retriever(negatives)

    tp53 = asyncio.run(target_questions(Target("TP53"), FIVE_TEMPLATES, retriever.ask))
    myc = asyncio.run(target_questions(Target("MYC"), FIVE_TEMPLATES, retriever.ask))

    assert [asked.query for asked in (*tp53, *myc)] == [
        "Question 2 about TP53?",
        "Question 0 about MYC?",
    ]
    assert len(retriever.queries) == 5 + 4


def test_a_query_asked_twice_keeps_its_first_answer() -> None:
    first, again = Query("Question 0 about CYTB?"), Query("Question 1 about CYTB?")
    asked = [
        Asked(query=first, target=Target("CYTB"), retrieved=1),
        Asked(query=first, target=Target("CYTB"), retrieved=2),
        Asked(query=again, target=Target("CYTB"), retrieved=3),
    ]

    assert [(kept.query, kept.retrieved) for kept in first_asked(asked)] == [
        ("Question 0 about CYTB?", 1),
        ("Question 1 about CYTB?", 3),
    ]
