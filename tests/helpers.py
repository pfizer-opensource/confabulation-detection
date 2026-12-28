import asyncio
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from confabulation import flips
from confabulation.dataset import (
    Answer,
    Grade,
    MisinformationType,
    Outcome,
    Question,
    QuestionId,
    Retrieval,
    Statement,
    StatementIndex,
    Subtype,
    UnfaithfulClaim,
)
from confabulation.retrieval import Embed, Index, embedded

STRONG = (Grade.STRONG,) * 5
UNSUPPORTED = (Grade.MODERATE, Grade.WEAK, Grade.NONE, Grade.NONE, Grade.NONE)
FLIP_PROMPTS = flips.FlipPrompts(
    removal=(
        "removal {query}|{context}|{original_response}|{hallucination_details}|{completions_block}"
    ),
    introduction="introduction {statement}|{query}|{response_prefix}|{context}|{completions}",
    repair="repair {parser_error} {broken_json}",
)


def write_lines(path: Path, lines: Sequence[BaseModel]) -> Path:
    _ = path.write_text("".join(f"{line.model_dump_json()}\n" for line in lines), encoding="utf-8")
    return path


def questions_file(directory: Path, questions: Sequence[Question]) -> Path:
    return write_lines(directory / "asked-questions.jsonl", questions)


def retrieved_file(directory: Path, questions: Sequence[int]) -> Path:
    return write_lines(
        directory / "retrieved.jsonl",
        [
            Retrieval(question=QuestionId(number), passages=("TP53 binds DNA.", f"Gene {number}."))
            for number in questions
        ],
    )


def subtyped_answer(question: int, subtypes: Sequence[Subtype | None]) -> Answer:
    judged = [
        Statement(chars=17, extracted_chars=18, repeat_of=None, grades=UNSUPPORTED, evaluable=True)
        for _ in range(len(subtypes))
    ]
    rejected = Statement(
        chars=11, extracted_chars=11, repeat_of=None, grades=UNSUPPORTED, evaluable=False
    )
    return Answer(
        question=QuestionId(question),
        chars=18 * len(subtypes) + 11,
        statements=(*judged, rejected),
        claims=tuple(
            UnfaithfulClaim(
                statement=StatementIndex(index),
                outcome=Outcome.UNFAITHFUL,
                subtype=subtype,
                unwarranted_deduction=None if subtype is None else False,
                misinformation_type=MisinformationType.NOT_SUPPLIED,
            )
            for index, subtype in enumerate(subtypes)
        ),
    )


class RecordingModel:
    def __init__(self, reply: str) -> None:
        self.reply: str = reply
        self.prompts: list[str] = []

    async def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply.format(count=len(self.prompts))


def built_index(texts: Sequence[str], embedding_model: str, embed: Embed) -> Index:
    vectors = asyncio.run(embedded(texts, embed))
    return Index.built(texts, embedding_model=embedding_model, vectors=vectors)
