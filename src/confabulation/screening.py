import asyncio
import json
import re
from dataclasses import dataclass
from typing import Final

from pydantic import ConfigDict, TypeAdapter

from confabulation.dataset import (
    GRADES_PER_STATEMENT,
    STATEMENT_CHARS_MAX,
    STATEMENT_CHARS_MIN,
    STATEMENTS_PER_ANSWER_MAX,
    Grade,
    GradedStatement,
)
from confabulation.matching import TiledPassages, matched_passages
from confabulation.replies import (
    REPLY_ATTEMPTS_MAX,
    Complete,
    MalformedReplyError,
    filled,
    read_prompt,
    replied,
    validated,
)

LIST_NUMBER: Final = re.compile(r"^\s*\d+\.\s*$")
GRADE_LABELS: Final = {
    **{grade.value: grade for grade in Grade if grade is not Grade.MISSING},
    "moder": Grade.MODERATE,
    "": Grade.NONE,
}
TEXTS: Final = TypeAdapter(list[str], config=ConfigDict(strict=True))


@dataclass(frozen=True, slots=True, kw_only=True)
class ScreeningPrompts:
    splitting: str
    screening: str


def read_screening_prompts() -> ScreeningPrompts:
    return ScreeningPrompts(
        splitting=read_prompt("statement-splitting.txt"),
        screening=read_prompt("support-screening.txt"),
    )


async def screened_statements(
    answer: str, passages: TiledPassages, prompts: ScreeningPrompts, complete: Complete
) -> tuple[GradedStatement, ...]:
    texts = await split_statements(answer, prompts, complete)
    async with asyncio.TaskGroup() as group:
        grading = [
            group.create_task(
                replied(screening_prompt(text, passages, prompts), parsed_grades, complete)
            )
            for text in texts
        ]
    return tuple(
        GradedStatement(text=text, grades=task.result())
        for text, task in zip(texts, grading, strict=True)
    )


async def split_statements(answer: str, prompts: ScreeningPrompts, complete: Complete) -> list[str]:
    prompt = filled(prompts.splitting, {"paragraph": answer})
    kept: list[str] | None = None
    reply = ""
    refused: MalformedReplyError | None = None
    for _ in range(REPLY_ATTEMPTS_MAX):
        reply = await complete(prompt)
        try:
            kept = parsed_split(reply)
        except MalformedReplyError as error:
            refused = error
            continue
        if not any(garbled(text) for text in kept):
            return kept
    if kept is None:
        reason = f"no usable reply in {REPLY_ATTEMPTS_MAX} attempts"
        raise MalformedReplyError(reply, reason) from refused
    return kept


def parsed_split(reply: str) -> list[str]:
    texts = validated(reply, TEXTS.validate_json, refusal="not a JSON list of strings")
    if STATEMENTS_PER_ANSWER_MAX < len(texts):
        raise MalformedReplyError(reply, f"{len(texts)} statements")
    overlong = [len(text) for text in texts if STATEMENT_CHARS_MAX < len(text)]
    if 0 < len(overlong):
        raise MalformedReplyError(
            reply, f"statements of {overlong} characters exceed {STATEMENT_CHARS_MAX}"
        )
    return texts


def garbled(text: str) -> bool:
    stripped = text.strip()
    if stripped == "":
        return False
    return len(stripped) < STATEMENT_CHARS_MIN or LIST_NUMBER.match(stripped) is not None


def screening_prompt(statement: str, passages: TiledPassages, prompts: ScreeningPrompts) -> str:
    matches = matched_passages(statement, passages)
    assert len(matches) == GRADES_PER_STATEMENT, f"{len(matches)} matched passages"
    query = json.dumps(
        {"query": statement, "paragraphs": [passages.texts[match.passage] for match in matches]},
        indent=2,
        ensure_ascii=False,
    )
    return filled(prompts.screening, {"query": query})


def parsed_grades(reply: str) -> tuple[Grade, ...]:
    labels = validated(reply, TEXTS.validate_json, refusal="not a JSON list of strings")
    if GRADES_PER_STATEMENT < len(labels):
        raise MalformedReplyError(reply, f"{len(labels)} grades for {GRADES_PER_STATEMENT}")
    unknown = [label for label in labels if label not in GRADE_LABELS]
    if 0 < len(unknown):
        raise MalformedReplyError(reply, f"unknown grades {unknown}")
    missing = (Grade.MISSING,) * (GRADES_PER_STATEMENT - len(labels))
    return (*(GRADE_LABELS[label] for label in labels), *missing)
