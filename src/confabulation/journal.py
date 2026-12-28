import asyncio
import hashlib
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Generator, Iterable, Mapping, Sequence, Sized
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import IO, Annotated, ClassVar, Final, Literal, TextIO

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from confabulation.corpus import ARTICLES_PER_SYMBOL_MAX
from confabulation.dataset import (
    ID_CHARS_MAX,
    ID_PATTERN,
    Head,
    ModelId,
    QuestionId,
    StatementIndex,
    keyed_lines,
    parsed_json_lines,
    sha256_hex,
    write_json,
)
from confabulation.generation import Condition
from confabulation.model_settings import Device, ModelSettings, Precision

IN_FLIGHT_MAX: Final = 8
LINE_END: Final = b"\n"
FAILED_SUFFIX: Final = ".failed"
SPEC_SUFFIX: Final = ".spec.json"
LOCK_FILE: Final = "stage.lock"
FAILURE_CHARS_MAX: Final = 2_000
LOGGER: Final = logging.getLogger(__name__)

type JournalKey = (
    str | QuestionId | tuple[QuestionId, StatementIndex] | tuple[QuestionId, StatementIndex, Head]
)


class Stage(StrEnum):
    GENES = "genes"
    CORPUS = "corpus"
    INDEX = "index"
    QUESTIONS = "questions"
    GENERATE = "generate"
    SCREEN = "screen"
    JUDGE = "judge"
    SUBTYPE = "subtype"
    ABLATE = "ablate"
    FLIP = "flip"
    AGREE = "agree"
    SYNTHESIZE = "synthesize"


class StageSpec(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1]
    settings: StageSettings
    prompts: dict[str, str]
    inputs: dict[str, str]

    @property
    def stage(self) -> Stage:
        return self.settings.stage


type StageSettings = Annotated[
    GenesSettings
    | CorpusSettings
    | IndexSettings
    | QuestionsSettings
    | GenerateSettings
    | ScreenSettings
    | JudgeSettings
    | SubtypeSettings
    | AblateSettings
    | FlipSettings
    | SynthesizeSettings,
    Field(discriminator="stage"),
]


class GenesSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.GENES] = Stage.GENES
    source: str
    documents_min: int
    cluster_genes_min: int


class CorpusSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.CORPUS] = Stage.CORPUS
    source: str
    articles_per_symbol_max: Annotated[int, Field(ge=1, le=ARTICLES_PER_SYMBOL_MAX)]
    passage_chars_min: int


class IndexSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.INDEX] = Stage.INDEX
    embedding_model: str
    part_rows: Annotated[int, Field(ge=1)]


class QuestionsSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.QUESTIONS] = Stage.QUESTIONS
    answer: ModelSettings
    embedding_model: str
    seed: int
    pilot_targets: int


class LocalModelSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    config_sha256: str
    dtype: Precision
    device: Device
    new_tokens_max: Annotated[int, Field(ge=1)]


class GenerateSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.GENERATE] = Stage.GENERATE
    condition: Condition
    main: ModelSettings | LocalModelSettings


class ScreenSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.SCREEN] = Stage.SCREEN
    main: ModelSettings


class JudgeSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.JUDGE] = Stage.JUDGE
    main: ModelSettings


class SubtypeSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.SUBTYPE] = Stage.SUBTYPE
    main: ModelSettings
    grounding: ModelSettings


class AblateSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.ABLATE] = Stage.ABLATE
    condition: Condition
    main: LocalModelSettings
    model_id: Annotated[ModelId, Field(pattern=ID_PATTERN, max_length=ID_CHARS_MAX)]
    reference_dataset: str
    reference_file: str
    reference_documents: int
    reference_seed: int
    reference_tokens_max: int


class FlipSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.FLIP] = Stage.FLIP
    main: ModelSettings


class SynthesizeSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.SYNTHESIZE] = Stage.SYNTHESIZE
    seed: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Journal[Line: BaseModel]:
    path: Path
    line_type: type[Line]
    key: Callable[[Line], JournalKey]
    lines_max: int


class Failure(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    key: JournalKey
    reason: Annotated[str, Field(max_length=FAILURE_CHARS_MAX)]


@dataclass(frozen=True, slots=True, kw_only=True)
class Recorded[Line: BaseModel]:
    lines: dict[JournalKey, Line]
    failures: dict[JournalKey, Failure]
    lines_bytes: int
    failures_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Journaled[Line: BaseModel]:
    lines: tuple[Line, ...]
    failures: tuple[Failure, ...]


class Appender[Line: BaseModel]:
    def __init__(self, journal: Journal[Line], complete_bytes: int, stack: ExitStack) -> None:
        self._journal: Journal[Line] = journal
        self._complete_bytes: int = complete_bytes
        self._stack: ExitStack = stack
        self._lines: TextIO | None = None

    def append(self, key: JournalKey, line: Line) -> None:
        assert self._journal.key(line) == key, f"{self._journal.key(line)} for {key}"
        lines = self._opened()
        _ = lines.write(f"{line.model_dump_json()}\n")
        lines.flush()
        os.fsync(lines.fileno())

    def _opened(self) -> TextIO:
        if self._lines is None:
            lines = self._stack.enter_context(self._journal.path.open("a", encoding="utf-8"))
            _ = lines.truncate(self._complete_bytes)
            self._lines = lines
        return self._lines


def settle(
    directory: Path,
    settings: StageSettings,
    *,
    prompts: Mapping[str, str],
    inputs: Mapping[str, str],
    partial: Sequence[Path],
) -> None:
    spec = StageSpec(
        version=1,
        settings=settings,
        prompts={name: sha256_hex(text.encode()) for name, text in prompts.items()},
        inputs=dict(inputs),
    )
    path = directory / f"{spec.stage}{SPEC_SUFFIX}"
    if not path.exists():
        orphans = [found for found in partial if found.exists()]
        if 0 < len(orphans):
            raise OrphanJournalError(path, orphans[0])
        write_json(path, spec)
        return
    try:
        recorded = StageSpec.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise SpecMismatchError(path, str(error)) from error
    if recorded != spec:
        raise SpecMismatchError(path, f"recorded {recorded!r}, now {spec!r}")


class SpecMismatchError(Exception):
    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(f"{path}: the stage ran before with other settings: {reason}")
        self.path: Path = path
        self.reason: str = reason


class OrphanJournalError(Exception):
    def __init__(self, spec: Path, orphan: Path) -> None:
        super().__init__(f"{orphan}: left by a run whose spec {spec} is missing")
        self.spec: Path = spec
        self.orphan: Path = orphan


if sys.platform == "win32":
    import msvcrt

    def lock_exclusively(path: Path, lock: IO[bytes]) -> None:
        _ = lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError as error:
            raise RunDirectoryLockedError(path) from error

else:
    import fcntl

    def lock_exclusively(path: Path, lock: IO[bytes]) -> None:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RunDirectoryLockedError(path) from error


@contextmanager
def locked(directory: Path) -> Generator[None]:
    path = directory / LOCK_FILE
    with path.open("a+b") as lock:
        lock_exclusively(path, lock)
        yield


class RunDirectoryLockedError(Exception):
    def __init__(self, path: Path) -> None:
        super().__init__(f"{path}: another stage is writing this run directory")
        self.path: Path = path


def failure_journal[Line: BaseModel](journal: Journal[Line]) -> Journal[Failure]:
    path = journal.path
    return Journal(
        path=path.with_name(f"{path.stem}{FAILED_SUFFIX}{path.suffix}"),
        line_type=Failure,
        key=failure_key,
        lines_max=journal.lines_max,
    )


def failure_key(failure: Failure) -> JournalKey:
    return failure.key


def journal_files[Line: BaseModel](journal: Journal[Line]) -> tuple[Path, Path]:
    return (journal.path, failure_journal(journal).path)


def recorded[Line: BaseModel](journal: Journal[Line]) -> Recorded[Line]:
    failures = failure_journal(journal)
    raw_lines = complete_lines(journal.path)
    raw_failures = complete_lines(failures.path)
    digest = hashlib.sha256(raw_lines)
    digest.update(LINE_END)
    digest.update(raw_failures)
    return Recorded(
        lines=keyed_lines(
            journal.path,
            parsed_json_lines(
                journal.path, raw_lines, journal.line_type, lines_max=journal.lines_max
            ),
            journal.key,
        ),
        failures=keyed_lines(
            failures.path,
            parsed_json_lines(failures.path, raw_failures, Failure, lines_max=failures.lines_max),
            failures.key,
        ),
        lines_bytes=len(raw_lines),
        failures_bytes=len(raw_failures),
        sha256=digest.hexdigest(),
    )


def complete_lines(path: Path) -> bytes:
    if not path.exists():
        return b""
    raw = path.read_bytes()
    return raw[: raw.rfind(LINE_END) + 1]


def finished[Item, Line: BaseModel](
    items: Sequence[Item], item_key: Callable[[Item], JournalKey], journal: Journal[Line]
) -> Recorded[Line]:
    found = recorded(journal)
    missing = [
        key for key in map(item_key, items) if key not in found.lines and key not in found.failures
    ]
    if 0 < len(missing):
        raise UnfinishedStageError(journal.path, len(missing))
    return found


class UnfinishedStageError(Exception):
    def __init__(self, path: Path, missing: int) -> None:
        super().__init__(f"{path}: {missing} lines not finished; rerun that stage first")
        self.path: Path = path
        self.missing: int = missing


async def journaled[Item, Line: BaseModel](
    items: Sequence[Item],
    item_key: Callable[[Item], JournalKey],
    work: Callable[[Item], Awaitable[Line]],
    journal: Journal[Line],
    *,
    unusable: tuple[type[Exception], ...],
) -> Journaled[Line]:
    keys = bounded_keys(journal, items, item_key)
    found = resumed(journal, keys)
    done, failed = dict(found.lines), dict(found.failures)
    writing = asyncio.Lock()
    with ExitStack() as stack:
        lines = Appender(journal, found.lines_bytes, stack)
        failures = Appender(failure_journal(journal), found.failures_bytes, stack)

        async def finish(pair: tuple[Item, JournalKey]) -> None:
            item, key = pair
            try:
                line = await work(item)
            except Exception as error:
                reason = unusable_reason(error, unusable)
                if reason is None:
                    raise
                failure = Failure(key=key, reason=reason)
                async with writing:
                    await appended_in_thread(failures, key, failure)
                failed[key] = failure
                return
            async with writing:
                await appended_in_thread(lines, key, line)
            done[key] = line

        await drained(pending(items, keys, found), finish)
    return reported(journal, keys, done, failed)


def journaled_serially[Item, Line: BaseModel](
    items: Sequence[Item],
    item_key: Callable[[Item], JournalKey],
    work: Callable[[Item], Line],
    journal: Journal[Line],
) -> Journaled[Line]:
    keys = bounded_keys(journal, items, item_key)
    found = resumed(journal, keys)
    done = dict(found.lines)
    with ExitStack() as stack:
        lines = Appender(journal, found.lines_bytes, stack)
        for item, key in pending(items, keys, found):
            line = work(item)
            lines.append(key, line)
            done[key] = line
    return reported(journal, keys, done, found.failures)


async def appended_in_thread[Line: BaseModel](
    appender: Appender[Line], key: JournalKey, line: Line
) -> None:
    appending = asyncio.ensure_future(asyncio.to_thread(appender.append, key, line))
    try:
        await asyncio.shield(appending)
    except asyncio.CancelledError:
        await appending
        raise


async def drained[Item](items: Iterable[Item], work: Callable[[Item], Awaitable[None]]) -> None:
    remaining = iter(items)

    async def worker() -> None:
        for item in remaining:
            await work(item)

    async with asyncio.TaskGroup() as group:
        for _ in range(IN_FLIGHT_MAX):
            _ = group.create_task(worker())


def bounded_keys[Item, Line: BaseModel](
    journal: Journal[Line], items: Sequence[Item], item_key: Callable[[Item], JournalKey]
) -> list[JournalKey]:
    refuse_oversized(journal.path, items, journal.lines_max)
    return [item_key(item) for item in items]


def refuse_oversized(path: Path, items: Sized, lines_max: int) -> None:
    if lines_max < len(items):
        raise TooManyItemsError(path, len(items), lines_max)


class TooManyItemsError(Exception):
    def __init__(self, path: Path, items: int, lines_max: int) -> None:
        super().__init__(f"{path}: {items} items, more than the {lines_max} the file holds")
        self.path: Path = path
        self.items: int = items
        self.lines_max: int = lines_max


def resumed[Line: BaseModel](journal: Journal[Line], keys: Sequence[JournalKey]) -> Recorded[Line]:
    asked: set[JournalKey] = set()
    for key in keys:
        if key in asked:
            raise RepeatedInputError(journal.path, key)
        asked.add(key)
    found = recorded(journal)
    unknown = [key for key in (*found.lines, *found.failures) if key not in asked]
    if 0 < len(unknown):
        raise UnknownKeyError(journal.path, unknown[0])
    both = [key for key in found.lines if key in found.failures]
    if 0 < len(both):
        raise DoneAndFailedError(journal.path, both[0])
    return found


class RepeatedInputError(Exception):
    def __init__(self, path: Path, key: JournalKey) -> None:
        super().__init__(f"{path}: the stage's inputs hold {key} twice")
        self.path: Path = path
        self.key: JournalKey = key


class UnknownKeyError(Exception):
    def __init__(self, path: Path, key: JournalKey) -> None:
        super().__init__(f"{path}: {key} is not among the stage's inputs")
        self.path: Path = path
        self.key: JournalKey = key


class DoneAndFailedError(Exception):
    def __init__(self, path: Path, key: JournalKey) -> None:
        super().__init__(f"{path}: {key} is both done and failed")
        self.path: Path = path
        self.key: JournalKey = key


def pending[Item, Line: BaseModel](
    items: Sequence[Item], keys: Sequence[JournalKey], found: Recorded[Line]
) -> list[tuple[Item, JournalKey]]:
    return [
        (item, key)
        for item, key in zip(items, keys, strict=True)
        if key not in found.lines and key not in found.failures
    ]


def unusable_reason(error: Exception, unusable: tuple[type[Exception], ...]) -> str | None:
    if isinstance(error, unusable):
        return described((error,))
    if isinstance(error, ExceptionGroup):
        matched, rest = error.split(unusable)
        if matched is not None and rest is None:
            return described(leaves(matched))
    return None


def leaves(group: ExceptionGroup[Exception]) -> list[Exception]:
    found: list[Exception] = []
    stack: list[Exception] = [group]
    while 0 < len(stack):
        error = stack.pop()
        if isinstance(error, ExceptionGroup):
            stack.extend(reversed(error.exceptions))
        else:
            found.append(error)
    return found


def described(errors: Sequence[Exception]) -> str:
    reasons = "; ".join(f"{type(error).__name__}: {error}" for error in errors)
    return reasons[:FAILURE_CHARS_MAX]


def reported[Line: BaseModel](
    journal: Journal[Line],
    keys: Sequence[JournalKey],
    done: Mapping[JournalKey, Line],
    failed: Mapping[JournalKey, Failure],
) -> Journaled[Line]:
    failures = tuple(failed[key] for key in keys if key in failed)
    if 0 < len(failures):
        LOGGER.warning(
            "%d of %d failed, see %s", len(failures), len(keys), failure_journal(journal).path
        )
    return Journaled(lines=tuple(done[key] for key in keys if key in done), failures=failures)
