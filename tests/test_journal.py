import asyncio
import logging
from pathlib import Path
from typing import ClassVar, Final

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from confabulation.dataset import (
    TooManyLinesError,
    read_json_lines,
    write_json_lines,
)
from confabulation.journal import (
    FAILURE_CHARS_MAX,
    LOCK_FILE,
    SPEC_SUFFIX,
    DoneAndFailedError,
    Failure,
    Journal,
    Journaled,
    JournalKey,
    LocalModelSettings,
    OrphanJournalError,
    RepeatedInputError,
    RunDirectoryLockedError,
    ScreenSettings,
    SpecMismatchError,
    StageSpec,
    TooManyItemsError,
    UnknownKeyError,
    failure_journal,
    journal_files,
    journaled,
    journaled_serially,
    locked,
    recorded,
    settle,
)
from confabulation.model_settings import ModelSettings
from tests.helpers import write_lines

WORK_LINES_MAX: Final = 8
SETTINGS: Final = ScreenSettings(
    main=ModelSettings(model="local/model", temperature=0.0, api_base=None, max_tokens=None)
)


class Done(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    name: str


class UnusableError(Exception):
    pass


def done_key(line: Done) -> JournalKey:
    return line.name


def name_key(name: str) -> JournalKey:
    return name


def work_journal(directory: Path) -> Journal[Done]:
    return Journal(
        path=directory / "work.jsonl", line_type=Done, key=done_key, lines_max=WORK_LINES_MAX
    )


class Worker:
    def __init__(self, failing: dict[str, Exception]) -> None:
        self.failing: dict[str, Exception] = failing
        self.worked: list[str] = []

    async def work(self, name: str) -> Done:
        self.worked.append(name)
        if name in self.failing:
            raise self.failing[name]
        return Done(name=name)


def run(worker: Worker, journal: Journal[Done], names: list[str]) -> Journaled[Done]:
    return asyncio.run(journaled(names, name_key, worker.work, journal, unusable=(UnusableError,)))


def test_a_serial_journal_resumes_after_its_last_finished_item(tmp_path: Path) -> None:
    journal = work_journal(tmp_path)
    _ = journal.path.write_text('{"name": "a"}\n{"name": "b"}\n{"name": "c', encoding="utf-8")
    worked: list[str] = []

    def work(name: str) -> Done:
        worked.append(name)
        return Done(name=name)

    lines = journaled_serially(["a", "b", "c", "d"], name_key, work, journal)

    assert worked == ["c", "d"]
    assert lines == Journaled(lines=tuple(Done(name=name) for name in "abcd"), failures=())
    assert journal.path.read_text(encoding="utf-8").count("\n") == 4


def test_reading_a_journal_keeps_its_torn_line_on_disk(tmp_path: Path) -> None:
    journal = work_journal(tmp_path)
    content = '{"name": "a"}\n{"name": "b'
    _ = journal.path.write_text(content, encoding="utf-8")

    found = recorded(journal)

    assert found.lines == {"a": Done(name="a")}
    assert journal.path.read_text(encoding="utf-8") == content


def test_an_unusable_reply_is_journaled_as_a_failure_with_its_key_and_reason(
    tmp_path: Path,
) -> None:
    journal = work_journal(tmp_path)

    _ = run(Worker({"b": UnusableError("no list")}), journal, ["a", "b"])

    assert read_json_lines(failure_journal(journal).path, Failure, lines_max=WORK_LINES_MAX) == (
        Failure(key="b", reason="UnusableError: no list"),
    )


def test_a_failed_item_is_left_out_of_the_lines(tmp_path: Path) -> None:
    result = run(Worker({"b": UnusableError("no list")}), work_journal(tmp_path), ["a", "b"])

    assert result == Journaled(
        lines=(Done(name="a"),), failures=(Failure(key="b", reason="UnusableError: no list"),)
    )


def test_a_rerun_does_not_ask_again_for_a_failed_item(tmp_path: Path) -> None:
    journal = work_journal(tmp_path)
    _ = run(Worker({"b": UnusableError("no list")}), journal, ["a", "b", "c"])
    _ = journal.path.write_text('{"name": "a"}\n', encoding="utf-8")
    worker = Worker({})

    _ = run(worker, journal, ["a", "b", "c"])

    assert worker.worked == ["c"]


def test_a_failure_reason_is_cut_at_its_bound(tmp_path: Path) -> None:
    long = "x" * FAILURE_CHARS_MAX

    result = run(Worker({"b": UnusableError(long)}), work_journal(tmp_path), ["a", "b"])

    (failure,) = result.failures
    assert failure.reason == f"UnusableError: {long}"[:FAILURE_CHARS_MAX]


def test_failures_are_reported_once_with_their_count_and_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    journal = work_journal(tmp_path)

    with caplog.at_level(logging.WARNING):
        _ = run(Worker({"b": UnusableError("no list")}), journal, ["a", "b"])

    assert caplog.messages == [f"1 of 2 failed, see {failure_journal(journal).path}"]


def test_a_group_of_unusable_errors_is_journaled_as_one_failure(tmp_path: Path) -> None:
    group = ExceptionGroup("batch", [UnusableError("first"), UnusableError("second")])

    result = run(Worker({"b": group}), work_journal(tmp_path), ["a", "b"])

    assert result.failures == (
        Failure(key="b", reason="UnusableError: first; UnusableError: second"),
    )


def test_a_group_mixing_unusable_and_other_errors_stops_the_stage(tmp_path: Path) -> None:
    group = ExceptionGroup("batch", [UnusableError("first"), RuntimeError("service went away")])
    journal = work_journal(tmp_path)

    with pytest.raises(ExceptionGroup) as stopped:
        _ = run(Worker({"b": group}), journal, ["a", "b"])

    assert stopped.value.exceptions == (group,)
    assert not failure_journal(journal).path.exists()


def test_the_failure_journal_is_created_only_by_a_failure(tmp_path: Path) -> None:
    journal = work_journal(tmp_path)

    _ = run(Worker({}), journal, ["a"])

    assert not failure_journal(journal).path.exists()


def test_a_failed_key_unknown_to_the_stage_is_refused(tmp_path: Path) -> None:
    journal = work_journal(tmp_path)
    _ = write_lines(failure_journal(journal).path, [Failure(key="z", reason="r")])

    with pytest.raises(UnknownKeyError) as refused:
        _ = run(Worker({}), journal, ["a"])

    assert (refused.value.path, refused.value.key) == (journal.path, "z")


def test_a_key_both_done_and_failed_is_refused(tmp_path: Path) -> None:
    journal = work_journal(tmp_path)
    _ = write_lines(journal.path, [Done(name="a")])
    _ = write_lines(failure_journal(journal).path, [Failure(key="a", reason="r")])

    with pytest.raises(DoneAndFailedError) as refused:
        _ = run(Worker({}), journal, ["a"])

    assert (refused.value.path, refused.value.key) == (journal.path, "a")


def test_an_input_given_twice_is_refused(tmp_path: Path) -> None:
    journal = work_journal(tmp_path)

    with pytest.raises(RepeatedInputError) as refused:
        _ = run(Worker({}), journal, ["a", "a"])

    assert (refused.value.path, refused.value.key) == (journal.path, "a")


def test_more_items_than_a_file_holds_are_refused_before_any_work(tmp_path: Path) -> None:
    journal = work_journal(tmp_path)
    worker = Worker({})
    names = [str(number) for number in range(WORK_LINES_MAX + 1)]

    with pytest.raises(TooManyItemsError) as refused:
        _ = run(worker, journal, names)

    assert (refused.value.path, refused.value.items) == (journal.path, WORK_LINES_MAX + 1)
    assert worker.worked == []


def test_a_journal_past_its_line_bound_is_refused_when_read(tmp_path: Path) -> None:
    journal = work_journal(tmp_path)
    _ = write_lines(journal.path, [Done(name=str(number)) for number in range(WORK_LINES_MAX + 1)])

    with pytest.raises(TooManyLinesError) as refused:
        _ = recorded(journal)

    assert (refused.value.path, refused.value.lines_max) == (journal.path, WORK_LINES_MAX)


def test_a_first_run_records_its_spec(tmp_path: Path) -> None:
    settle(tmp_path, SETTINGS, prompts={}, inputs={"generated.jsonl": "abc"}, partial=())

    recorded_spec = StageSpec.model_validate_json((tmp_path / f"screen{SPEC_SUFFIX}").read_bytes())
    assert recorded_spec == StageSpec(
        version=1, settings=SETTINGS, prompts={}, inputs={"generated.jsonl": "abc"}
    )


def test_a_rerun_with_the_same_spec_goes_on(tmp_path: Path) -> None:
    settle(tmp_path, SETTINGS, prompts={}, inputs={"generated.jsonl": "abc"}, partial=())
    spec = (tmp_path / f"screen{SPEC_SUFFIX}").read_bytes()

    settle(tmp_path, SETTINGS, prompts={}, inputs={"generated.jsonl": "abc"}, partial=())

    assert (tmp_path / f"screen{SPEC_SUFFIX}").read_bytes() == spec


def test_a_rerun_on_other_inputs_is_refused(tmp_path: Path) -> None:
    settle(tmp_path, SETTINGS, prompts={}, inputs={"generated.jsonl": "abc"}, partial=())

    with pytest.raises(SpecMismatchError) as refused:
        settle(tmp_path, SETTINGS, prompts={}, inputs={"generated.jsonl": "def"}, partial=())

    before = StageSpec(version=1, settings=SETTINGS, prompts={}, inputs={"generated.jsonl": "abc"})
    after = StageSpec(version=1, settings=SETTINGS, prompts={}, inputs={"generated.jsonl": "def"})
    assert (refused.value.path, refused.value.reason) == (
        tmp_path / f"screen{SPEC_SUFFIX}",
        f"recorded {before!r}, now {after!r}",
    )


def test_an_unreadable_spec_is_refused(tmp_path: Path) -> None:
    path = tmp_path / f"screen{SPEC_SUFFIX}"
    _ = path.write_text('{"version": 1, "sett', encoding="utf-8")

    with pytest.raises(SpecMismatchError) as refused:
        settle(tmp_path, SETTINGS, prompts={}, inputs={}, partial=())

    assert refused.value.path == path
    assert isinstance(refused.value.__cause__, ValidationError)
    assert [error["type"] for error in refused.value.__cause__.errors()] == ["json_invalid"]


@pytest.mark.parametrize(
    "orphan",
    [
        pytest.param(0, id="a journal"),
        pytest.param(1, id="a failure journal"),
    ],
)
def test_a_journal_without_a_spec_is_refused(tmp_path: Path, orphan: int) -> None:
    files = journal_files(work_journal(tmp_path))
    _ = files[orphan].write_text("", encoding="utf-8")

    with pytest.raises(OrphanJournalError) as refused:
        settle(tmp_path, SETTINGS, prompts={}, inputs={}, partial=files)

    assert (refused.value.spec, refused.value.orphan) == (
        tmp_path / f"screen{SPEC_SUFFIX}",
        files[orphan],
    )


def test_a_second_writer_of_a_run_directory_is_refused(tmp_path: Path) -> None:
    with locked(tmp_path), pytest.raises(RunDirectoryLockedError) as refused, locked(tmp_path):
        pass

    assert refused.value.path == tmp_path / LOCK_FILE


def test_a_released_run_directory_can_be_locked_again(tmp_path: Path) -> None:
    with locked(tmp_path):
        pass

    with locked(tmp_path):
        assert (tmp_path / LOCK_FILE).exists()


def test_an_atomic_write_leaves_only_the_target(tmp_path: Path) -> None:
    write_json_lines(tmp_path / "out.jsonl", [Done(name="a")], lines_max=1)

    assert sorted(path.name for path in tmp_path.iterdir()) == ["out.jsonl"]


@pytest.mark.parametrize(
    ("dtype", "device"),
    [
        pytest.param("torch.float16", "cpu", id="a precision the study never ran"),
        pytest.param("torch.bfloat16", "gpu", id="an unknown device"),
    ],
)
def test_local_model_settings_refuse_a_value_outside_their_enums(dtype: str, device: str) -> None:
    raw = {"config_sha256": "c", "dtype": dtype, "device": device, "new_tokens_max": 8}

    with pytest.raises(ValidationError):
        _ = LocalModelSettings.model_validate(raw)
