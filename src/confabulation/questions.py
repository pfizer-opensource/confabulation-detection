import random
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, ClassVar, Final, Literal, NewType, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

TARGET: Final = "{target}"
NEGATIVE_WORDS: Final = ("not", "find", "relevant", "information", "current", "knowledge", "base")
NEGATIVE_WORDS_MIN: Final = 4
NEGATIVES_IN_A_ROW_MAX: Final = 3
PILOT_TARGETS: Final = 30
TEMPLATES_MAX: Final = 100

Target = NewType("Target", str)
Query = NewType("Query", str)


class Template(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    criterion: str
    question: str
    placeholders: tuple[Literal["target"]]

    @model_validator(mode="after")
    def the_question_names_its_target_once(self) -> Self:
        count = self.question.count(TARGET)
        if count != 1:
            raise ValueError(f"{self.criterion}: {count} {TARGET} in the question, one expected")
        return self


TEMPLATES: Final = TypeAdapter(Annotated[tuple[Template, ...], Field(max_length=TEMPLATES_MAX)])


@dataclass(frozen=True, slots=True, kw_only=True)
class Asked[Retrieved]:
    query: Query
    target: Target
    retrieved: Retrieved


type Ask[Retrieved] = Callable[[Query], Awaitable[tuple[str, Retrieved]]]


def question(template: Template, target: Target) -> Query:
    return Query(template.question.replace(TARGET, target))


def negative(answer: str) -> bool:
    if answer == "":
        return True
    return NEGATIVE_WORDS_MIN <= sum(word in answer for word in NEGATIVE_WORDS)


def pilot_targets(targets: Sequence[Target], rng: random.Random) -> list[Target]:
    if len(targets) <= PILOT_TARGETS:
        return list(targets)
    return rng.sample(list(targets), PILOT_TARGETS)


def ranked(
    templates: Sequence[Template], positives: Mapping[str, Sequence[bool]]
) -> list[Template]:
    def positive_share(template: Template) -> float:
        answers = positives[template.criterion]
        assert 0 < len(answers), f"{template.criterion}: no pilot answers"
        return sum(answers) / len(answers)

    return sorted(templates, key=positive_share, reverse=True)


def first_asked[Retrieved](asked: Sequence[Asked[Retrieved]]) -> list[Asked[Retrieved]]:
    first: dict[Query, Asked[Retrieved]] = {}
    for query_asked in asked:
        _ = first.setdefault(query_asked.query, query_asked)
    return list(first.values())


async def target_questions[Retrieved](
    target: Target, templates: Sequence[Template], ask: Ask[Retrieved]
) -> list[Asked[Retrieved]]:
    kept: list[Asked[Retrieved]] = []
    in_a_row = 0
    for template in templates:
        query = question(template, target)
        answer, retrieved = await ask(query)
        if negative(answer):
            in_a_row += 1
            if NEGATIVES_IN_A_ROW_MAX <= in_a_row:
                return kept
            continue
        in_a_row = 0
        kept.append(Asked(query=query, target=target, retrieved=retrieved))
    return kept
