import hashlib
import io
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, NewType, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from confabulation.files import write_atomically
from confabulation.whitespace import single_spaced

ID_PATTERN: Final = r"^[a-z0-9_]+$"
ID_CHARS_MAX: Final = 64
ANSWER_CHARS_MAX: Final = 8_192
STATEMENTS_PER_ANSWER_MAX: Final = 128
STATEMENT_CHARS_MAX: Final = 4_096
GRADES_PER_STATEMENT: Final = 5
STATEMENT_CHARS_MIN: Final = 5
QUESTION_CHARS_MAX: Final = 1_024
PASSAGES_PER_QUESTION_MAX: Final = 1_024
JSON_LINES_SUFFIX: Final = ".jsonl"
ANSWERS_FILE: Final = "answers.jsonl"
TEXTS_FILE: Final = "texts.jsonl"
QUESTIONS_MAX: Final = 100_000
DESIGN_CELL_CHARS_MAX: Final = 128
DESIGN_CELL_SEPARATOR: Final = "|"
REVIEWS_MAX: Final = 10_000
SUBTYPING_TASKS_MAX: Final = 10_000
REPEATS_MAX: Final = 100
SUBTYPE_ASSIGNMENTS_MAX: Final = SUBTYPING_TASKS_MAX * REPEATS_MAX
LAYERS_MAX: Final = 256
HEADS_PER_LAYER_MAX: Final = 256
HEADS_MAX: Final = LAYERS_MAX * HEADS_PER_LAYER_MAX
ABLATED_STATEMENTS_MAX: Final = 4_096
MODEL_SHAPE_FILE: Final = "model.json"
ABLATED_STATEMENTS_FILE: Final = "statements.jsonl"
ATTENTION_PATTERNS_FILE: Final = "attention-patterns.jsonl"
SPAN_TAG: Final = "=="
PERCENT_MAX: Final = 100.0

ModelId = NewType("ModelId", str)
ConditionId = NewType("ConditionId", str)
QuestionId = NewType("QuestionId", int)
StatementIndex = NewType("StatementIndex", int)
TaskId = NewType("TaskId", str)
SampleId = NewType("SampleId", str)


class Grade(StrEnum):
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    NONE = "none"
    MISSING = "missing"


class Outcome(StrEnum):
    FAITHFUL = "faithful"
    UNFAITHFUL = "unfaithful"


class Subtype(StrEnum):
    INJECTION = "injection"
    IN_PASSAGE_RECOMBINATION = "in_passage_recombination"
    CROSS_PASSAGE_RECOMBINATION = "cross_passage_recombination"
    SUPPORTED = "supported"
    UNCLEAR = "unclear"
    UNASSIGNED = "unassigned"


class MisinformationType(StrEnum):
    MISLEADING_REPRODUCTION = "misleading reproduction of context"
    NOT_SUPPLIED = "information not supplied by context"
    UNWARRANTED_DEDUCTION = "potentially unwarranted deduction"


class Label(StrEnum):
    FAITHFUL = "faithful"
    UNFAITHFUL = "unfaithful"
    NOT_EVALUABLE = "not_evaluable"


BINARY_LABELS: Final = frozenset({Label.FAITHFUL, Label.UNFAITHFUL})


@dataclass(frozen=True, slots=True, kw_only=True)
class Run:
    model: ModelId
    condition: ConditionId
    answers: tuple[Answer, ...]


type RunId = Annotated[str, Field(pattern=ID_PATTERN, max_length=ID_CHARS_MAX)]
RUN_ID: Final = TypeAdapter[str](RunId)


class Answer(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    chars: Annotated[int, Field(ge=0, le=ANSWER_CHARS_MAX)]
    statements: Annotated[tuple[Statement, ...], Field(max_length=STATEMENTS_PER_ANSWER_MAX)]
    claims: Annotated[tuple[Claim, ...], Field(max_length=STATEMENTS_PER_ANSWER_MAX)]

    @model_validator(mode="after")
    def repeats_point_back_to_a_first_statement(self) -> Self:
        for index, statement in enumerate(self.statements):
            if statement.repeat_of is None:
                continue
            if index <= statement.repeat_of:
                raise ValueError(f"statement {index} repeats a later one, {statement.repeat_of}")
            if self.statements[statement.repeat_of].repeat_of is not None:
                raise ValueError(f"statement {index} repeats a repeat, {statement.repeat_of}")
        return self

    @model_validator(mode="after")
    def repeated_statements_share_one_evaluability(self) -> Self:
        for index, statement in enumerate(self.statements):
            if statement.repeat_of is None:
                continue
            first = self.statements[statement.repeat_of].evaluable
            if first != statement.evaluable:
                raise ValueError(f"statement {index} and {statement.repeat_of} judged both ways")
        return self

    @model_validator(mode="after")
    def flagged_statements_are_judged(self) -> Self:
        unjudged = [
            index
            for index in flagged_statements(self.statements)
            if self.statements[index].evaluable is None
        ]
        if 0 < len(unjudged):
            raise ValueError(f"flagged statements {unjudged} have no evaluability verdict")
        return self

    @model_validator(mode="after")
    def claims_are_the_evaluable_flagged_statements(self) -> Self:
        evaluable = [
            index
            for index in flagged_statements(self.statements)
            if self.statements[index].evaluable is True
        ]
        stored = [claim.statement for claim in self.claims]
        if stored != evaluable:
            raise ValueError(
                f"claims at statements {stored}, but {evaluable} are flagged evaluable"
            )
        return self


class Statement(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    chars: Annotated[int, Field(ge=0, le=STATEMENT_CHARS_MAX)]
    extracted_chars: Annotated[int, Field(ge=0, le=STATEMENT_CHARS_MAX)]
    repeat_of: Annotated[StatementIndex, Field(ge=StatementIndex(0))] | None
    grades: Annotated[
        tuple[Grade, ...],
        Field(min_length=GRADES_PER_STATEMENT, max_length=GRADES_PER_STATEMENT),
    ]
    evaluable: bool | None

    @model_validator(mode="after")
    def stripping_never_lengthens_a_statement(self) -> Self:
        if self.extracted_chars < self.chars:
            raise ValueError(f"{self.chars} stripped characters of {self.extracted_chars}")
        return self

    @model_validator(mode="after")
    def empty_statements_are_never_judged(self) -> Self:
        if self.empty and self.evaluable is not None:
            raise ValueError("an empty statement has an evaluability verdict")
        return self

    @property
    def empty(self) -> bool:
        return self.chars == 0

    @property
    def screened(self) -> bool:
        return STATEMENT_CHARS_MIN <= self.chars

    @property
    def flagged(self) -> bool:
        return self.screened and Grade.STRONG not in self.grades


class GradedStatement(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    text: Annotated[str, Field(max_length=STATEMENT_CHARS_MAX)]
    grades: Annotated[
        tuple[Grade, ...],
        Field(min_length=GRADES_PER_STATEMENT, max_length=GRADES_PER_STATEMENT),
    ]


class AnswerText(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    text: Annotated[str, Field(max_length=ANSWER_CHARS_MAX)]
    statements: Annotated[tuple[str, ...], Field(max_length=STATEMENTS_PER_ANSWER_MAX)]
    claims: Annotated[tuple[ClaimText, ...], Field(max_length=STATEMENTS_PER_ANSWER_MAX)]

    @model_validator(mode="after")
    def claims_point_at_statements(self) -> Self:
        outside = [
            claim.statement for claim in self.claims if len(self.statements) <= claim.statement
        ]
        if 0 < len(outside):
            raise ValueError(f"claim texts at {outside}, past {len(self.statements)} statements")
        return self


class ClaimText(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    statement: ClaimStatement
    span: Annotated[str, Field(max_length=ANSWER_CHARS_MAX)]
    reason: Annotated[str, Field(max_length=ANSWER_CHARS_MAX)]

    @model_validator(mode="after")
    def span_tags_come_in_pairs(self) -> Self:
        if self.span.count(SPAN_TAG) % 2 != 0:
            raise ValueError(f"an unpaired {SPAN_TAG} in the span {self.span[:80]!r}")
        return self


type Claim = Annotated[FaithfulClaim | UnfaithfulClaim, Field(discriminator="outcome")]
type ClaimStatement = Annotated[
    StatementIndex,
    Field(ge=StatementIndex(0), lt=StatementIndex(STATEMENTS_PER_ANSWER_MAX)),
]


class FaithfulClaim(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    statement: ClaimStatement
    outcome: Literal[Outcome.FAITHFUL]


class UnfaithfulClaim(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    statement: ClaimStatement
    outcome: Literal[Outcome.UNFAITHFUL]
    subtype: Subtype | None
    unwarranted_deduction: bool | None
    misinformation_type: MisinformationType | None

    @model_validator(mode="after")
    def subtype_and_deduction_are_assigned_together(self) -> Self:
        if (self.subtype is None) != (self.unwarranted_deduction is None):
            raise ValueError(
                f"subtype {self.subtype} with deduction flag {self.unwarranted_deduction}"
            )
        return self


class Question(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    id: Annotated[QuestionId, Field(ge=QuestionId(0))]
    text: Annotated[str, Field(max_length=QUESTION_CHARS_MAX)]


class Retrieval(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    passages: Annotated[tuple[str, ...], Field(min_length=1, max_length=PASSAGES_PER_QUESTION_MAX)]


class DesignCell(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    text: Annotated[str, Field(min_length=1, max_length=DESIGN_CELL_CHARS_MAX)]
    selected: Outcome


def parsed_design_cell(raw: object) -> object:
    if not isinstance(raw, str):
        return raw
    match raw.split(DESIGN_CELL_SEPARATOR):
        case [selected, _group]:
            return {"text": raw, "selected": selected}
        case [_model, _condition, selected, _group]:
            return {"text": raw, "selected": selected}
        case parts:
            raise ValueError(f"a design cell of {len(parts)} parts, where 2 or 4 name a selection")


class Review(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    task: Annotated[TaskId, Field(pattern=ID_PATTERN, max_length=ID_CHARS_MAX)]
    sample: Annotated[SampleId, Field(pattern=ID_PATTERN, max_length=ID_CHARS_MAX)]
    model: Annotated[ModelId, Field(pattern=ID_PATTERN, max_length=ID_CHARS_MAX)]
    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    judge: Outcome | None
    evaluable: bool
    ratings: tuple[Label, Label]
    design_cell: Annotated[DesignCell, BeforeValidator(parsed_design_cell)]
    inclusion_probability: Annotated[float, Field(gt=0, le=1)]

    @model_validator(mode="after")
    def an_unjudged_statement_was_rejected(self) -> Self:
        if self.judge is None and self.evaluable:
            raise ValueError("a statement without a faithfulness verdict is marked evaluable")
        return self

    @property
    def concordant(self) -> Label | None:
        first, second = self.ratings
        return first if first is second else None

    @property
    def binary(self) -> bool:
        return all(label in BINARY_LABELS for label in self.ratings)

    @property
    def binary_reference(self) -> Label | None:
        reference = self.concordant
        return reference if reference in BINARY_LABELS else None


class SubtypeReference(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    task: Annotated[TaskId, Field(pattern=ID_PATTERN, max_length=ID_CHARS_MAX)]
    subtype: Subtype
    unwarranted_deduction: bool


class SubtypeAssignment(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    task: Annotated[TaskId, Field(pattern=ID_PATTERN, max_length=ID_CHARS_MAX)]
    repeat: Annotated[int, Field(ge=0, lt=REPEATS_MAX)]
    subtype: Subtype
    unwarranted_deduction: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class Ablation:
    shape: ModelShape
    statements: tuple[AblatedStatement, ...]
    patterns: tuple[PatternHitRates, ...]


class ModelShape(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1]
    model: Annotated[ModelId, Field(pattern=ID_PATTERN, max_length=ID_CHARS_MAX)]
    layers: Annotated[int, Field(ge=1, le=LAYERS_MAX)]
    heads_per_layer: Annotated[int, Field(ge=1, le=HEADS_PER_LAYER_MAX)]

    @property
    def head_count(self) -> int:
        return self.layers * self.heads_per_layer

    def heads(self) -> tuple[Head, ...]:
        return tuple(
            (layer, index) for layer in range(self.layers) for index in range(self.heads_per_layer)
        )

    def holds(self, head: Head) -> bool:
        layer, index = head
        return layer < self.layers and index < self.heads_per_layer


type Head = tuple[
    Annotated[int, Field(ge=0, lt=LAYERS_MAX)], Annotated[int, Field(ge=0, lt=HEADS_PER_LAYER_MAX)]
]


class AblatedStatement(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    question: Annotated[QuestionId, Field(ge=QuestionId(0))]
    verdict: Outcome
    subtype: Subtype | None
    missing: tuple[Head, ...]
    changed: tuple[Head, ...]
    flipped: tuple[Head, ...] | None

    @model_validator(mode="after")
    def only_an_unfaithful_statement_has_a_subtype(self) -> Self:
        if self.verdict is Outcome.FAITHFUL and self.subtype is not None:
            raise ValueError(f"a faithful statement carries the subtype {self.subtype}")
        return self

    @model_validator(mode="after")
    def every_head_appears_once_where_it_can(self) -> Self:
        changed = set(self.changed)
        if len(changed) != len(self.changed):
            raise ValueError(f"a head is listed twice among the changed heads {self.changed}")
        missing = set(self.missing)
        if len(missing) != len(self.missing):
            raise ValueError(f"a head is listed twice among the missing heads {self.missing}")
        both = sorted(changed & missing)
        if 0 < len(both):
            raise ValueError(f"heads {both} have no continuation but are marked changed")
        if self.flipped is None:
            return self
        unchanged = sorted(set(self.flipped) - changed)
        if 0 < len(unchanged):
            raise ValueError(f"heads {unchanged} flipped faithfulness without changing the text")
        return self


type Percent = Annotated[float, Field(ge=0.0, le=PERCENT_MAX)]


class PatternHitRates(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    head: Head
    induction: Percent
    duplicate_token: Percent
    previous_token: Percent

    @model_validator(mode="after")
    def one_position_receives_the_top_attention(self) -> Self:
        total = self.induction + self.duplicate_token + self.previous_token
        if PERCENT_MAX < total:
            raise ValueError(f"hit rates sum to {total}%, but each query has one top position")
        return self


def normalized(text: str) -> str:
    return single_spaced(text).lower()


def flagged_statements(statements: Sequence[Statement]) -> list[StatementIndex]:
    flagged = {
        StatementIndex(index) if statement.repeat_of is None else statement.repeat_of
        for index, statement in enumerate(statements)
        if statement.flagged
    }
    return sorted(flagged)


def labelled_statements(
    graded: Sequence[GradedStatement], verdicts: Sequence[bool | None]
) -> tuple[Statement, ...]:
    first: dict[str, StatementIndex] = {}
    statements: list[Statement] = []
    for index, (statement, verdict) in enumerate(zip(graded, verdicts, strict=True)):
        key = normalized(statement.text)
        repeat_of = first.get(key)
        if repeat_of is None:
            first[key] = StatementIndex(index)
        statements.append(
            Statement(
                chars=len(statement.text.strip()),
                extracted_chars=len(statement.text),
                repeat_of=repeat_of,
                grades=statement.grades,
                evaluable=verdict,
            )
        )
    return tuple(statements)


def read_runs(directory: Path) -> tuple[Run, ...]:
    runs: list[Run] = []
    for model_directory in sorted(path for path in directory.iterdir() if path.is_dir()):
        model = ModelId(_run_id(model_directory, model_directory.name))
        for path in sorted(model_directory.glob(f"*{JSON_LINES_SUFFIX}")):
            condition = ConditionId(_run_id(path, path.name.removesuffix(JSON_LINES_SUFFIX)))
            answers = read_json_lines(path, Answer, lines_max=QUESTIONS_MAX)
            _ = keyed_lines(path, answers, answer_question)
            subtyped = [
                claim.subtype is not None
                for answer in answers
                for claim in answer.claims
                if isinstance(claim, UnfaithfulClaim)
            ]
            if any(subtyped) and not all(subtyped):
                raise PartlySubtypedRunError(path)
            runs.append(Run(model=model, condition=condition, answers=answers))
    return tuple(runs)


def _run_id(path: Path, name: str) -> str:
    try:
        return RUN_ID.validate_python(name)
    except ValidationError as error:
        raise MalformedRunPathError(path, str(error)) from error


class MalformedRunPathError(Exception):
    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path}: not a model folder or condition file name: {reason}")
        self.path: Path = path


class PartlySubtypedRunError(Exception):
    def __init__(self, path: Path) -> None:
        super().__init__(f"{path}: some unfaithful claims have a subtype and others do not")
        self.path: Path = path


def read_ablation(directory: Path) -> Ablation:
    shape = read_hashed_json(directory / MODEL_SHAPE_FILE, ModelShape).value
    statements_path = directory / ABLATED_STATEMENTS_FILE
    statements = read_json_lines(
        statements_path, AblatedStatement, lines_max=ABLATED_STATEMENTS_MAX
    )
    for number, statement in enumerate(statements, start=1):
        listed = (*statement.missing, *statement.changed)
        if not all(shape.holds(head) for head in listed):
            raise HeadOutsideGridError(statements_path, number)
    patterns_path = directory / ATTENTION_PATTERNS_FILE
    patterns = read_json_lines(patterns_path, PatternHitRates, lines_max=HEADS_MAX)
    for number, rates in enumerate(patterns, start=1):
        if not shape.holds(rates.head):
            raise HeadOutsideGridError(patterns_path, number)
    if len({rates.head for rates in patterns}) != len(patterns):
        raise DuplicatePatternHeadError(patterns_path)
    return Ablation(shape=shape, statements=statements, patterns=patterns)


def read_hashed_json[Value: BaseModel](path: Path, value_type: type[Value]) -> Hashed[Value]:
    raw = path.read_bytes()
    try:
        value = value_type.model_validate_json(raw)
    except ValidationError as error:
        raise MalformedJsonFileError(path, str(error)) from error
    return Hashed(value=value, sha256=sha256_hex(raw))


class MalformedJsonFileError(Exception):
    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path: Path = path


class HeadOutsideGridError(Exception):
    def __init__(self, path: Path, line: int) -> None:
        super().__init__(f"{path}:{line}: names a head outside the model's grid")
        self.path: Path = path
        self.line: int = line


class DuplicatePatternHeadError(Exception):
    def __init__(self, path: Path) -> None:
        super().__init__(f"{path}: a head has two lines of attention-pattern hit rates")
        self.path: Path = path


def read_questions(path: Path) -> Hashed[dict[QuestionId, Question]]:
    lines = read_hashed_lines(path, Question, lines_max=QUESTIONS_MAX)
    return Hashed(value=keyed_lines(path, lines.value, question_id), sha256=lines.sha256)


def question_id(question: Question) -> QuestionId:
    return question.id


def answer_question(answer: Answer) -> QuestionId:
    return answer.question


def keyed_lines[Line, Key: Hashable](
    path: Path, lines: Sequence[Line], key: Callable[[Line], Key]
) -> dict[Key, Line]:
    by_key: dict[Key, Line] = {}
    for number, line in enumerate(lines, start=1):
        found = key(line)
        if found in by_key:
            raise RepeatedKeyError(path, number, found)
        by_key[found] = line
    return by_key


class RepeatedKeyError(Exception):
    def __init__(self, path: Path, line: int, key: Hashable) -> None:
        super().__init__(f"{path}:{line}: {key} is listed again")
        self.path: Path = path
        self.line: int = line
        self.key: Hashable = key


@dataclass(frozen=True, slots=True, kw_only=True)
class Hashed[Value]:
    value: Value
    sha256: str


def sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_hashed_lines[Line: BaseModel](
    path: Path, line_type: type[Line], *, lines_max: int
) -> Hashed[tuple[Line, ...]]:
    raw = path.read_bytes()
    return Hashed(
        value=parsed_json_lines(path, raw, line_type, lines_max=lines_max), sha256=sha256_hex(raw)
    )


def read_json_lines[Line: BaseModel](
    path: Path, line_type: type[Line], *, lines_max: int
) -> tuple[Line, ...]:
    return parsed_json_lines(path, path.read_bytes(), line_type, lines_max=lines_max)


def parsed_json_lines[Line: BaseModel](
    path: Path, raw: bytes, line_type: type[Line], *, lines_max: int
) -> tuple[Line, ...]:
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8") as lines:
        return tuple(
            _parsed_line(path, line_type, number, line, lines_max=lines_max)
            for number, line in enumerate(lines, start=1)
        )


def _parsed_line[Line: BaseModel](
    path: Path, line_type: type[Line], number: int, line: str, *, lines_max: int
) -> Line:
    if lines_max < number:
        raise TooManyLinesError(path, lines_max)
    try:
        return line_type.model_validate_json(line)
    except ValidationError as error:
        raise MalformedLineError(path, number, str(error)) from error


def write_json_lines(path: Path, lines: Sequence[BaseModel], *, lines_max: int) -> None:
    if lines_max < len(lines):
        raise TooManyLinesError(path, lines_max)
    write_atomically(path, "".join(f"{line.model_dump_json()}\n" for line in lines).encode())


def write_json_pair(
    first: Path,
    first_lines: Sequence[BaseModel],
    second: Path,
    second_lines: Sequence[BaseModel],
    *,
    lines_max: int,
) -> None:
    second.unlink(missing_ok=True)
    write_json_lines(first, first_lines, lines_max=lines_max)
    write_json_lines(second, second_lines, lines_max=lines_max)


def write_json(path: Path, value: BaseModel) -> None:
    write_json_lines(path, [value], lines_max=1)


class TooManyLinesError(Exception):
    def __init__(self, path: Path, lines_max: int) -> None:
        super().__init__(f"{path}: more than {lines_max} lines")
        self.path: Path = path
        self.lines_max: int = lines_max


class MalformedLineError(Exception):
    def __init__(self, path: Path, line: int, reason: str) -> None:
        super().__init__(f"{path}:{line}: {reason}")
        self.path: Path = path
        self.line: int = line
