import asyncio
import hashlib
import json
from pathlib import Path
from typing import Final

import pytest
from pydantic import ValidationError

from confabulation import flips, subtyper
from confabulation.adjudication import JudgingPrompts
from confabulation.dataset import (
    ABLATED_STATEMENTS_MAX,
    ANSWERS_FILE,
    MODEL_SHAPE_FILE,
    QUESTIONS_MAX,
    TEXTS_FILE,
    AblatedStatement,
    Answer,
    AnswerText,
    ClaimText,
    FaithfulClaim,
    GradedStatement,
    HeadOutsideGridError,
    MisinformationType,
    Outcome,
    Question,
    QuestionId,
    RepeatedKeyError,
    Statement,
    StatementIndex,
    Subtype,
    UnfaithfulClaim,
    labelled_statements,
    read_json_lines,
)
from confabulation.evaluability import EvaluabilityPrompts
from confabulation.files import TEMPORARY_SUFFIX
from confabulation.generation import (
    Answerer,
    Condition,
    generation_prompt,
    read_generation_prompt,
)
from confabulation.journal import (
    IN_FLIGHT_MAX,
    SPEC_SUFFIX,
    Failure,
    FlipSettings,
    GenerateSettings,
    JudgeSettings,
    ScreenSettings,
    SpecMismatchError,
    StageSpec,
    SubtypeSettings,
    UnfinishedStageError,
    UnknownKeyError,
)
from confabulation.model_settings import ModelSettings
from confabulation.replies import Complete
from confabulation.runs import (
    ABLATION_FILE,
    CONTINUATIONS_FILE,
    FLIPPED_FILE,
    GENERATED_FILE,
    GENERATING_FILE,
    JUDGED_FILE,
    QUESTIONS_INPUT,
    RETRIEVED_INPUT,
    SCREENED_FILE,
    AblatedContinuations,
    Flipped,
    GeneratedAnswer,
    HeadContinuation,
    Judged,
    Screening,
    UnclaimedAblationError,
    UnmatchedQuestionError,
    UnpairedJudgmentError,
    flip,
    generate,
    judge,
    judged_claim,
    screen,
    subtype,
)
from confabulation.screening import ScreeningPrompts
from tests.helpers import (
    FLIP_PROMPTS,
    STRONG,
    UNSUPPORTED,
    RecordingModel,
    questions_file,
    retrieved_file,
    write_lines,
)

PROMPTS = ScreeningPrompts(splitting="split {paragraph}", screening="grade {query}")
JUDGING_PROMPTS = JudgingPrompts(
    evaluability=EvaluabilityPrompts(
        listing="evaluate {query} {response}\n{statements}",
        corrective="corrective {attempt} {reason} {index} {statement}",
    ),
    faithfulness="judge {full_summary} {statements} {context}",
)
SUBTYPER_PROMPTS = subtyper.SubtypingPrompts(
    decompose="decompose {query}|{response}|{statement}",
    ground="ground {query}|{anchors}|{flagged_content}|{passages}",
    relation="relation {subject}|{predicate}|{object}|{query}|{passages}",
    close_match="close {statement}|{tiles}|{passages}",
    reconsider="reconsider {statement}|{previous_json}|{inconsistency_note}|{tiles}|{passages}",
    repair="repair {parser_error} {broken_json}",
)
PASSAGES = tuple(f"Passage {number} about TP53 and DNA binding." for number in range(6))
QUESTIONS = tuple(
    Question(id=QuestionId(number), text=f"What does gene {number} do?")
    for number in range(IN_FLIGHT_MAX + 1)
)
BEHIND_THE_LIMIT: Final = IN_FLIGHT_MAX
LAST: Final = f"Gene {BEHIND_THE_LIMIT} binds DNA."
UNREADABLE: Final = "Gene 1 binds DNA."
NO_LIST_REPLY: Final = "not a list"


def model_settings(temperature: float) -> ModelSettings:
    return ModelSettings(
        model="local/model", temperature=temperature, api_base=None, max_tokens=None
    )


SCREEN = ScreenSettings(main=model_settings(0.0))
JUDGE = JudgeSettings(main=model_settings(0.0))


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def evaluability_reply(prompt: str) -> str:
    listed = [line for line in prompt.splitlines() if line.startswith("[")]
    entries: list[dict[str, int | str]] = []
    for line in listed:
        number, statement = line[1:].split("] ", 1)
        entries.append(
            {"index": int(number), "statement": statement, "reason": "r", "judgeable": 1}
        )
    return json.dumps(entries)


class Model:
    def __init__(self, failing: str = "", unreadable: str = "") -> None:
        self.failing: str = failing
        self.unreadable: str = unreadable
        self.splits: list[str] = []

    async def complete(self, prompt: str) -> str:
        if prompt.startswith("split "):
            answer = prompt.removeprefix("split ")
            if answer == self.failing:
                raise RuntimeError(answer)
            if answer == self.unreadable:
                return NO_LIST_REPLY
            self.splits.append(answer)
            return json.dumps([answer])
        if prompt.startswith("evaluate "):
            return evaluability_reply(prompt)
        return json.dumps(["strong"] * 5)


def run_directory(tmp_path: Path, answers: int) -> Path:
    _ = write_lines(
        tmp_path / GENERATED_FILE,
        [
            GeneratedAnswer(
                question=QuestionId(number), text=f"Gene {number} binds DNA.", passages=PASSAGES
            )
            for number in range(answers)
        ],
    )
    return tmp_path


def screened(directory: Path) -> list[QuestionId]:
    return [
        line.question
        for line in read_json_lines(directory / SCREENED_FILE, Screening, lines_max=QUESTIONS_MAX)
    ]


def run_screen(directory: Path, model: Model, settings: ScreenSettings = SCREEN) -> None:
    asyncio.run(screen(directory, settings, prompts=PROMPTS, complete=model.complete))


def run_judge(directory: Path, model: Model) -> None:
    asyncio.run(
        judge(
            directory,
            JUDGE,
            questions=questions_file(directory, QUESTIONS),
            prompts=JUDGING_PROMPTS,
            complete=model.complete,
        )
    )


def test_screening_writes_one_journal_line_per_answer(tmp_path: Path) -> None:
    directory = run_directory(tmp_path, 2)

    run_screen(directory, Model())

    assert sorted(screened(directory)) == [0, 1]


def test_screening_records_its_settings_prompts_and_input(tmp_path: Path) -> None:
    directory = run_directory(tmp_path, 2)

    run_screen(directory, Model())

    recorded = StageSpec.model_validate_json((directory / f"screen{SPEC_SUFFIX}").read_bytes())
    assert recorded == StageSpec(
        version=1,
        settings=SCREEN,
        prompts={
            "splitting": sha256_text(PROMPTS.splitting),
            "screening": sha256_text(PROMPTS.screening),
        },
        inputs={GENERATED_FILE: sha256_of(directory / GENERATED_FILE)},
    )


def recorded_prompts(directory: Path, stage: str) -> dict[str, str]:
    path = directory / f"{stage}{SPEC_SUFFIX}"
    return StageSpec.model_validate_json(path.read_bytes()).prompts


def test_judging_records_the_corrective_prompt_in_its_spec(tmp_path: Path) -> None:
    directory = run_directory(tmp_path, 1)
    run_screen(directory, Model())

    run_judge(directory, Model())

    corrective = recorded_prompts(directory, "judge")["corrective"]
    assert corrective == sha256_text(JUDGING_PROMPTS.evaluability.corrective)


def test_subtyping_records_the_repair_prompt_in_its_spec(tmp_path: Path) -> None:
    directory = judged_run(tmp_path, [unflagged(0)])

    run_subtype(directory, Model())

    repair = recorded_prompts(directory, "subtype")["repair"]
    assert repair == sha256_text(SUBTYPER_PROMPTS.repair)


def test_flipping_records_the_repair_prompt_in_its_spec(tmp_path: Path) -> None:
    continuations = [ablated(1, {(0, 0): "TP53 binds RNA. More."})]
    directory = flip_run(
        tmp_path, ("TP53 is a tumour suppressor.", "TP53 binds RNA."), continuations
    )

    run_flip(directory, flip_every_removal)

    assert recorded_prompts(directory, "flip")["repair"] == sha256_text(FLIP_PROMPTS.repair)


def test_a_rerun_cuts_a_torn_line_and_asks_only_for_the_missing_answers(tmp_path: Path) -> None:
    directory = run_directory(tmp_path, BEHIND_THE_LIMIT + 1)
    with pytest.raises(ExceptionGroup):
        run_screen(directory, Model(failing=LAST))
    finished = screened(directory)
    with (directory / SCREENED_FILE).open("a", encoding="utf-8") as journal:
        _ = journal.write('{"question": 2, "statem')
    model = Model()

    run_screen(directory, model)

    assert len(model.splits) == BEHIND_THE_LIMIT + 1 - len(finished)
    assert sorted(screened(directory)) == list(range(BEHIND_THE_LIMIT + 1))


def test_a_failed_call_stops_the_stage_and_keeps_the_finished_lines(tmp_path: Path) -> None:
    directory = run_directory(tmp_path, BEHIND_THE_LIMIT + 1)

    with pytest.raises(ExceptionGroup) as stopped:
        run_screen(directory, Model(failing=LAST))

    assert stopped.group_contains(RuntimeError)
    kept = set(screened(directory))
    assert 0 < len(kept)
    assert kept <= set(range(BEHIND_THE_LIMIT))


def test_an_unusable_reply_lands_in_the_failure_journal(tmp_path: Path) -> None:
    directory = run_directory(tmp_path, 2)

    run_screen(directory, Model(unreadable=UNREADABLE))

    assert read_json_lines(
        directory / "screened.failed.jsonl", Failure, lines_max=QUESTIONS_MAX
    ) == (
        Failure(
            key=QuestionId(1),
            reason=f"MalformedReplyError: no usable reply in 3 attempts: {NO_LIST_REPLY!r}",
        ),
    )
    assert screened(directory) == [0]


def test_a_rerun_does_not_ask_again_for_an_answer_whose_reply_was_unusable(
    tmp_path: Path,
) -> None:
    directory = run_directory(tmp_path, 2)
    run_screen(directory, Model(unreadable=UNREADABLE))
    model = Model()

    run_screen(directory, model)

    assert model.splits == []


def test_judging_counts_a_failed_screening_as_finished_and_leaves_it_out(
    tmp_path: Path,
) -> None:
    directory = run_directory(tmp_path, 2)
    run_screen(directory, Model(unreadable=UNREADABLE))

    run_judge(directory, Model())

    text = "Gene 0 binds DNA."
    assert read_json_lines(directory / JUDGED_FILE, Judged, lines_max=QUESTIONS_MAX) == (
        Judged(
            answer=Answer(
                question=QuestionId(0),
                chars=len(text),
                statements=(
                    Statement(
                        chars=len(text),
                        extracted_chars=len(text),
                        repeat_of=None,
                        grades=STRONG,
                        evaluable=True,
                    ),
                ),
                claims=(),
            ),
            text=AnswerText(question=QuestionId(0), text=text, statements=(text,), claims=()),
        ),
    )


def test_a_rerun_with_other_settings_is_refused(tmp_path: Path) -> None:
    directory = run_directory(tmp_path, 1)
    run_screen(directory, Model())
    warmer = ScreenSettings(main=model_settings(0.7))

    with pytest.raises(SpecMismatchError) as refused:
        run_screen(directory, Model(), warmer)

    assert refused.value.path == directory / f"screen{SPEC_SUFFIX}"


@pytest.mark.parametrize(
    ("questions", "error", "key"),
    [
        pytest.param([0, 5], UnknownKeyError, 5, id="a question never generated"),
        pytest.param([0, 0], RepeatedKeyError, 0, id="a question twice"),
    ],
)
def test_a_journal_that_does_not_fit_the_run_is_refused(
    tmp_path: Path, questions: list[int], error: type[UnknownKeyError | RepeatedKeyError], key: int
) -> None:
    directory = run_directory(tmp_path, 2)
    run_screen(directory, Model())
    statements = (GradedStatement(text="Gene binds DNA.", grades=STRONG),)
    _ = write_lines(
        directory / SCREENED_FILE,
        [Screening(question=QuestionId(number), statements=statements) for number in questions],
    )

    with pytest.raises(error) as refused:
        run_screen(directory, Model())

    assert (refused.value.path, refused.value.key) == (directory / SCREENED_FILE, key)


def test_judging_waits_for_every_answer_to_be_screened(tmp_path: Path) -> None:
    directory = run_directory(tmp_path, BEHIND_THE_LIMIT + 1)
    with pytest.raises(ExceptionGroup):
        run_screen(directory, Model(failing=LAST))

    with pytest.raises(UnfinishedStageError) as stopped:
        run_judge(directory, Model())

    assert stopped.value.missing == BEHIND_THE_LIMIT + 1 - len(screened(directory))
    assert not (directory / f"judge{SPEC_SUFFIX}").exists()


@pytest.mark.parametrize(
    ("question", "statements", "reason"),
    [
        pytest.param(1, ("Gene binds DNA.",), "labels for 0, text for 1", id="another question"),
        pytest.param(0, (), "1 statements, 0 texts", id="a different number of statements"),
    ],
)
def test_a_judged_line_whose_halves_disagree_is_refused(
    question: int, statements: tuple[str, ...], reason: str
) -> None:
    labels = Answer(
        question=QuestionId(0),
        chars=15,
        statements=(
            Statement(chars=15, extracted_chars=15, repeat_of=None, grades=STRONG, evaluable=None),
        ),
        claims=(),
    )
    text = AnswerText(
        question=QuestionId(question), text="Gene binds DNA.", statements=statements, claims=()
    )

    with pytest.raises(ValidationError, match=reason):
        _ = Judged(answer=labels, text=text)


def judged_run(tmp_path: Path, judged: list[Judged]) -> Path:
    directory = run_directory(tmp_path, len(judged))
    _ = write_lines(directory / JUDGED_FILE, list(judged))
    _ = write_lines(
        directory / SCREENED_FILE,
        [
            Screening(
                question=line.answer.question,
                statements=tuple(
                    GradedStatement(text=text, grades=statement.grades)
                    for text, statement in zip(
                        line.text.statements, line.answer.statements, strict=True
                    )
                ),
            )
            for line in judged
        ],
    )
    return directory


def unflagged(number: int) -> Judged:
    text = f"Gene {number} binds DNA."
    return Judged(
        answer=Answer(
            question=QuestionId(number),
            chars=len(text),
            statements=(
                Statement(
                    chars=len(text),
                    extracted_chars=len(text),
                    repeat_of=None,
                    grades=STRONG,
                    evaluable=None,
                ),
            ),
            claims=(),
        ),
        text=AnswerText(
            question=QuestionId(number),
            text=f"Gene {number} binds DNA.",
            statements=(f"Gene {number} binds DNA.",),
            claims=(),
        ),
    )


def run_subtype(directory: Path, model: Model) -> None:
    models = subtyper.Models(main=model.complete, grounding=model.complete)
    settings = SubtypeSettings(main=model_settings(0.0), grounding=model_settings(0.0))
    asyncio.run(
        subtype(
            directory,
            settings,
            questions=questions_file(directory, QUESTIONS),
            prompts=SUBTYPER_PROMPTS,
            models=models,
        )
    )


def test_the_final_answers_follow_the_generated_order(tmp_path: Path) -> None:
    directory = judged_run(tmp_path, [unflagged(1), unflagged(0)])

    run_subtype(directory, Model())

    answers = read_json_lines(directory / ANSWERS_FILE, Answer, lines_max=QUESTIONS_MAX)
    texts = read_json_lines(directory / TEXTS_FILE, AnswerText, lines_max=QUESTIONS_MAX)
    assert [
        (answer.question, text.question) for answer, text in zip(answers, texts, strict=True)
    ] == [
        (0, 0),
        (1, 1),
    ]


def test_the_final_labels_hold_no_answer_text(tmp_path: Path) -> None:
    directory = judged_run(tmp_path, [unflagged(1), unflagged(0)])

    run_subtype(directory, Model())

    labels = [unflagged(0).answer, unflagged(1).answer]
    assert (directory / ANSWERS_FILE).read_text(encoding="utf-8") == "".join(
        f"{answer.model_dump_json()}\n" for answer in labels
    )


def test_the_final_files_leave_no_temporary_file(tmp_path: Path) -> None:
    directory = judged_run(tmp_path, [unflagged(1), unflagged(0)])

    run_subtype(directory, Model())

    assert list(directory.glob(f"*{TEMPORARY_SUFFIX}")) == []


class SubtypingModel:
    async def complete(self, prompt: str) -> str:
        if prompt.startswith("close "):
            return json.dumps(
                {
                    "close_copy": False,
                    "entity_substitution": False,
                    "broader_substitution": False,
                    "broader_substitution_reason": "",
                    "source_passage": [],
                    "source_entity": "",
                    "swapped_entity": "",
                    "swapped_slot": "",
                    "explanation": "",
                }
            )
        assert prompt.startswith("decompose "), prompt
        return json.dumps({"cant_decompose": True, "propositions": [], "reasoning": "a title"})


def test_subtyping_writes_the_subtype_and_deduction_of_an_unfaithful_claim(
    tmp_path: Path,
) -> None:
    statement = "TP53 binds RNA."
    unfaithful = UnfaithfulClaim(
        statement=StatementIndex(0),
        outcome=Outcome.UNFAITHFUL,
        subtype=None,
        unwarranted_deduction=None,
        misinformation_type=MisinformationType.NOT_SUPPLIED,
    )
    labels = labelled_statements([GradedStatement(text=statement, grades=UNSUPPORTED)], [True])
    judged = Judged(
        answer=Answer(
            question=QuestionId(0), chars=len(statement), statements=labels, claims=(unfaithful,)
        ),
        text=AnswerText(
            question=QuestionId(0),
            text=statement,
            statements=(statement,),
            claims=(
                ClaimText(statement=StatementIndex(0), span="TP53 binds ==RNA==.", reason="r"),
            ),
        ),
    )
    directory = judged_run(tmp_path, [judged])
    model = SubtypingModel()
    settings = SubtypeSettings(main=model_settings(0.0), grounding=model_settings(0.0))

    asyncio.run(
        subtype(
            directory,
            settings,
            questions=questions_file(directory, QUESTIONS),
            prompts=SUBTYPER_PROMPTS,
            models=subtyper.Models(main=model.complete, grounding=model.complete),
        )
    )

    (answer,) = read_json_lines(directory / ANSWERS_FILE, Answer, lines_max=QUESTIONS_MAX)
    assert answer.claims == (
        UnfaithfulClaim(
            statement=StatementIndex(0),
            outcome=Outcome.UNFAITHFUL,
            subtype=Subtype.UNCLEAR,
            unwarranted_deduction=False,
            misinformation_type=MisinformationType.NOT_SUPPLIED,
        ),
    )


FLIP = FlipSettings(main=model_settings(0.0))
PREFIX = "TP53 is a tumour suppressor. "


def flip_run(
    tmp_path: Path, statements: tuple[str, str], continuations: list[dict[str, object]]
) -> Path:
    labels = labelled_statements(
        [GradedStatement(text=text, grades=UNSUPPORTED) for text in statements], [True, True]
    )
    first = FaithfulClaim(statement=StatementIndex(0), outcome=Outcome.FAITHFUL)
    unfaithful = UnfaithfulClaim(
        statement=StatementIndex(1),
        outcome=Outcome.UNFAITHFUL,
        subtype=Subtype.INJECTION,
        unwarranted_deduction=False,
        misinformation_type=MisinformationType.NOT_SUPPLIED,
    )
    repeated = labels[1].repeat_of is not None
    answer = Answer(
        question=QuestionId(0),
        chars=len(PREFIX + statements[1]),
        statements=labels,
        claims=(first,) if repeated else (first, unfaithful),
    )
    text = AnswerText(
        question=QuestionId(0),
        text=PREFIX + statements[1],
        statements=statements,
        claims=tuple(
            ClaimText(
                statement=claim.statement, span=f"=={statements[claim.statement]}==", reason="r"
            )
            for claim in answer.claims
        ),
    )
    files = {
        GENERATED_FILE: GeneratedAnswer(
            question=QuestionId(0), text=PREFIX + statements[1], passages=PASSAGES
        ).model_dump_json(),
        ANSWERS_FILE: answer.model_dump_json(),
        TEXTS_FILE: text.model_dump_json(),
        CONTINUATIONS_FILE: "\n".join(json.dumps(line) for line in continuations),
        MODEL_SHAPE_FILE: json.dumps(
            {"version": 1, "model": "m", "layers": 1, "heads_per_layer": 3}
        ),
    }
    for name, content in files.items():
        _ = (tmp_path / name).write_text(f"{content}\n", encoding="utf-8")
    return tmp_path


def ablated(
    statement: int, heads: dict[tuple[int, int], str], question: int = 0
) -> dict[str, object]:
    return {
        "question": question,
        "statement": statement,
        "prefix": PREFIX,
        "continuations": [
            {"head": [layer, head], "text": text} for (layer, head), text in heads.items()
        ],
    }


async def flip_every_removal(prompt: str) -> str:
    count = prompt.count("### Completion ")
    return json.dumps(
        [
            {
                "completion_index": i,
                "removes_original_hallucination": 1,
                "introduces_new_unfaithfulness": 0,
                "is_complete": 1,
                "successful_flip": 1,
                "reasoning": "r",
            }
            for i in range(count)
        ]
    )


def run_flip(directory: Path, complete: Complete) -> None:
    asyncio.run(
        flip(
            directory,
            FLIP,
            questions=questions_file(directory, QUESTIONS),
            prompts=FLIP_PROMPTS,
            complete=complete,
        )
    )


def test_flipping_writes_each_ablated_statements_heads_and_verdict(tmp_path: Path) -> None:
    continuations = [ablated(1, {(0, 0): "TP53 binds RNA. More.", (0, 1): "TP53 binds DNA."})]
    directory = flip_run(
        tmp_path, ("TP53 is a tumour suppressor.", "TP53 binds RNA."), continuations
    )

    run_flip(directory, flip_every_removal)

    assert read_json_lines(
        directory / ABLATION_FILE, AblatedStatement, lines_max=QUESTIONS_MAX
    ) == (
        AblatedStatement(
            question=QuestionId(0),
            verdict=Outcome.UNFAITHFUL,
            subtype=Subtype.INJECTION,
            missing=((0, 2),),
            changed=((0, 1),),
            flipped=((0, 1),),
        ),
    )


def test_a_statement_the_flip_judge_leaves_unjudged_keeps_the_reason_in_its_journal(
    tmp_path: Path,
) -> None:
    every_head_changed = {(0, 0): "MYC binds.", (0, 1): "MDM2 binds.", (0, 2): "BRCA1 binds."}
    directory = flip_run(
        tmp_path,
        ("TP53 is a tumour suppressor.", "TP53 binds RNA."),
        [ablated(1, every_head_changed)],
    )

    run_flip(directory, flip_every_removal)

    (journaled,) = read_json_lines(
        directory / FLIPPED_FILE, Flipped, lines_max=ABLATED_STATEMENTS_MAX
    )
    assert (journaled.unjudged, journaled.ablated.flipped) == (
        flips.Unjudged.EVERY_HEAD_CHANGED,
        None,
    )


def test_a_repeated_statement_takes_the_claim_of_its_first_copy(tmp_path: Path) -> None:
    continuations = [ablated(1, {(0, 0): "TP53 is a tumour suppressor."})]
    directory = flip_run(
        tmp_path, ("TP53 is a tumour suppressor.", "tp53 is a  tumour suppressor."), continuations
    )

    run_flip(directory, flip_every_removal)

    (line,) = read_json_lines(directory / ABLATION_FILE, AblatedStatement, lines_max=QUESTIONS_MAX)
    assert line.verdict is Outcome.FAITHFUL


def test_a_head_outside_the_grid_is_refused_before_any_call(tmp_path: Path) -> None:
    calls = RecordingModel("[]")
    directory = flip_run(
        tmp_path, ("TP53 is a tumour suppressor.", "TP53 binds RNA."), [ablated(1, {(1, 0): "x"})]
    )

    with pytest.raises(HeadOutsideGridError) as refused:
        run_flip(directory, calls.complete)

    assert (refused.value.path, refused.value.line) == (directory / CONTINUATIONS_FILE, 1)
    assert calls.prompts == []
    assert not (directory / f"flip{SPEC_SUFFIX}").exists()


def test_a_statement_the_answer_lacks_is_refused_before_any_call(tmp_path: Path) -> None:
    calls = RecordingModel("[]")
    directory = flip_run(
        tmp_path, ("TP53 is a tumour suppressor.", "TP53 binds RNA."), [ablated(5, {(0, 0): "x"})]
    )

    with pytest.raises(UnclaimedAblationError) as refused:
        run_flip(directory, calls.complete)

    assert (refused.value.question, refused.value.statement) == (0, 5)
    assert calls.prompts == []


def test_a_continuation_for_an_ungenerated_question_is_refused(tmp_path: Path) -> None:
    directory = flip_run(
        tmp_path,
        ("TP53 is a tumour suppressor.", "TP53 binds RNA."),
        [ablated(1, {(0, 0): "x"}, question=1)],
    )

    with pytest.raises(UnmatchedQuestionError) as refused:
        run_flip(directory, RecordingModel("[]").complete)

    assert (refused.value.line, refused.value.question, refused.value.source) == (
        1,
        1,
        GENERATED_FILE,
    )


def test_a_generated_answer_to_an_unasked_question_is_refused_before_any_call(
    tmp_path: Path,
) -> None:
    calls = RecordingModel("[]")
    directory = flip_run(
        tmp_path, ("TP53 is a tumour suppressor.", "TP53 binds RNA."), [ablated(1, {(0, 0): "x"})]
    )

    with pytest.raises(UnmatchedQuestionError) as refused:
        asyncio.run(
            flip(
                directory,
                FLIP,
                questions=questions_file(directory, ()),
                prompts=FLIP_PROMPTS,
                complete=calls.complete,
            )
        )

    assert (refused.value.path, refused.value.question, refused.value.source) == (
        directory / GENERATED_FILE,
        0,
        QUESTIONS_INPUT,
    )
    assert calls.prompts == []


def test_two_answers_for_one_question_are_refused(tmp_path: Path) -> None:
    directory = flip_run(
        tmp_path, ("TP53 is a tumour suppressor.", "TP53 binds RNA."), [ablated(1, {(0, 0): "x"})]
    )
    answers = (directory / ANSWERS_FILE).read_text(encoding="utf-8")
    _ = (directory / ANSWERS_FILE).write_text(answers * 2, encoding="utf-8")

    with pytest.raises(RepeatedKeyError) as refused:
        run_flip(directory, RecordingModel("[]").complete)

    assert (refused.value.path, refused.value.line, refused.value.key) == (
        directory / ANSWERS_FILE,
        2,
        0,
    )


def test_a_statement_without_a_claim_is_unclaimed() -> None:
    answer = Answer(
        question=QuestionId(3),
        chars=15,
        statements=(
            Statement(chars=15, extracted_chars=15, repeat_of=None, grades=STRONG, evaluable=None),
        ),
        claims=(),
    )

    with pytest.raises(UnclaimedAblationError) as refused:
        _ = judged_claim(Path("c.jsonl"), answer, StatementIndex(0))

    assert (refused.value.path, refused.value.question, refused.value.statement) == (
        Path("c.jsonl"),
        3,
        0,
    )


ANSWERING = " answer {count}"


GENERATE = GenerateSettings(condition=Condition.BASELINE, main=model_settings(0.0))


def run_generate(directory: Path, retrieved: Path, model: RecordingModel) -> None:
    answerer = Answerer(
        template=read_generation_prompt(Condition.BASELINE), complete=model.complete
    )
    asyncio.run(
        generate(
            directory,
            GENERATE,
            questions=questions_file(directory, QUESTIONS),
            retrieved=retrieved,
            answerer=answerer,
        )
    )


def test_generation_answers_each_retrieved_question_in_order(tmp_path: Path) -> None:
    model = RecordingModel(ANSWERING)

    run_generate(tmp_path, retrieved_file(tmp_path, [2, 0]), model)

    generated = read_json_lines(tmp_path / GENERATED_FILE, GeneratedAnswer, lines_max=QUESTIONS_MAX)
    assert [(answer.question, answer.passages[1]) for answer in generated] == [
        (2, "Gene 2."),
        (0, "Gene 0."),
    ]
    assert (tmp_path / GENERATING_FILE).exists()


def test_generation_asks_with_the_study_prompt(tmp_path: Path) -> None:
    model = RecordingModel(ANSWERING)

    run_generate(tmp_path, retrieved_file(tmp_path, [2]), model)

    (prompt,) = model.prompts
    assert prompt == generation_prompt(
        read_generation_prompt(Condition.BASELINE),
        "What does gene 2 do?",
        ("TP53 binds DNA.", "Gene 2."),
    )


def test_generation_records_the_bytes_of_its_questions_and_retrievals(tmp_path: Path) -> None:
    retrieved = retrieved_file(tmp_path, [2])

    run_generate(tmp_path, retrieved, RecordingModel(ANSWERING))

    recorded = StageSpec.model_validate_json((tmp_path / f"generate{SPEC_SUFFIX}").read_bytes())
    assert recorded.inputs == {
        QUESTIONS_INPUT: sha256_of(questions_file(tmp_path, QUESTIONS)),
        RETRIEVED_INPUT: sha256_of(retrieved),
    }


def test_a_retrieved_question_missing_from_the_questions_file_is_refused(
    tmp_path: Path,
) -> None:
    model = RecordingModel(ANSWERING)
    retrieved = retrieved_file(tmp_path, [9])

    with pytest.raises(UnmatchedQuestionError) as refused:
        run_generate(tmp_path, retrieved, model)

    assert (refused.value.path, refused.value.line, refused.value.question) == (retrieved, 1, 9)
    assert refused.value.source == QUESTIONS_INPUT
    assert model.prompts == []
    assert not (tmp_path / GENERATED_FILE).exists()


def test_a_questions_file_that_lists_a_question_twice_is_refused(tmp_path: Path) -> None:
    model = RecordingModel(ANSWERING)
    retrieved = retrieved_file(tmp_path, [0])
    twice = (*QUESTIONS, Question(id=QuestionId(0), text="What does gene 0 not do?"))
    answerer = Answerer(
        template=read_generation_prompt(Condition.BASELINE), complete=model.complete
    )

    with pytest.raises(RepeatedKeyError) as refused:
        asyncio.run(
            generate(
                tmp_path,
                GENERATE,
                questions=questions_file(tmp_path, twice),
                retrieved=retrieved,
                answerer=answerer,
            )
        )

    assert (refused.value.line, refused.value.key) == (len(twice), 0)
    assert model.prompts == []


def test_a_judged_line_whose_claims_lack_their_texts_is_refused() -> None:
    statement = "TP53 binds RNA."
    labels = labelled_statements([GradedStatement(text=statement, grades=UNSUPPORTED)], [True])
    claim = FaithfulClaim(statement=StatementIndex(0), outcome=Outcome.FAITHFUL)
    answer = Answer(
        question=QuestionId(0), chars=len(statement), statements=labels, claims=(claim,)
    )
    text = AnswerText(question=QuestionId(0), text=statement, statements=(statement,), claims=())

    with pytest.raises(ValidationError) as refused:
        _ = Judged(answer=answer, text=text)

    assert [detail["msg"] for detail in refused.value.errors()] == [
        "Value error, claims at statements [0], claim texts at []"
    ]


def test_answers_and_texts_that_do_not_pair_are_refused_before_any_call(tmp_path: Path) -> None:
    model = RecordingModel("[]")
    directory = flip_run(
        tmp_path, ("TP53 is a tumour suppressor.", "TP53 binds RNA."), [ablated(1, {(0, 0): "x"})]
    )
    (text,) = read_json_lines(directory / TEXTS_FILE, AnswerText, lines_max=QUESTIONS_MAX)
    _ = write_lines(directory / TEXTS_FILE, [text.model_copy(update={"claims": text.claims[:1]})])

    with pytest.raises(UnpairedJudgmentError) as refused:
        run_flip(directory, model.complete)

    assert (refused.value.path, refused.value.line, refused.value.reason) == (
        directory / ANSWERS_FILE,
        1,
        "Value error, claims at statements [0, 1], claim texts at [0]",
    )
    assert model.prompts == []


@pytest.mark.parametrize(
    ("answer_chars", "chars", "extracted_chars", "reason"),
    [
        pytest.param(14, 15, 15, "answer length 14, text of 15", id="answer"),
        pytest.param(15, 14, 15, "statement lengths [14], texts of lengths [15]", id="stripped"),
        pytest.param(15, 15, 16, "extracted lengths [16], texts of lengths [15]", id="extracted"),
    ],
)
def test_a_judged_line_whose_lengths_do_not_measure_its_texts_is_refused(
    answer_chars: int, chars: int, extracted_chars: int, reason: str
) -> None:
    statement = Statement(
        chars=chars, extracted_chars=extracted_chars, repeat_of=None, grades=STRONG, evaluable=None
    )
    labels = Answer(question=QuestionId(0), chars=answer_chars, statements=(statement,), claims=())
    text = AnswerText(
        question=QuestionId(0), text="Gene binds DNA.", statements=("Gene binds DNA.",), claims=()
    )

    with pytest.raises(ValidationError) as refused:
        _ = Judged(answer=labels, text=text)

    assert [detail["msg"] for detail in refused.value.errors()] == [f"Value error, {reason}"]


def test_a_head_with_two_continuations_is_refused() -> None:
    continuation = HeadContinuation(head=(0, 0), text="TP53 binds DNA.")

    with pytest.raises(ValidationError) as refused:
        _ = AblatedContinuations(
            question=QuestionId(0),
            statement=StatementIndex(1),
            prefix=PREFIX,
            continuations=(continuation, continuation),
        )

    assert [detail["msg"] for detail in refused.value.errors()] == [
        "Value error, a head has two continuations"
    ]
