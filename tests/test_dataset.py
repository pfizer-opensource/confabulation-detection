import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from confabulation.dataset import (
    ANSWER_CHARS_MAX,
    HEADS_PER_LAYER_MAX,
    ID_CHARS_MAX,
    LAYERS_MAX,
    PASSAGES_PER_QUESTION_MAX,
    QUESTIONS_MAX,
    REVIEWS_MAX,
    STATEMENT_CHARS_MAX,
    STATEMENTS_PER_ANSWER_MAX,
    AblatedStatement,
    Answer,
    AnswerText,
    ClaimText,
    ConditionId,
    DesignCell,
    DuplicatePatternHeadError,
    Grade,
    GradedStatement,
    HeadOutsideGridError,
    MalformedJsonFileError,
    MalformedLineError,
    MalformedRunPathError,
    MisinformationType,
    ModelId,
    ModelShape,
    Outcome,
    PartlySubtypedRunError,
    PatternHitRates,
    Question,
    QuestionId,
    RepeatedKeyError,
    Retrieval,
    Review,
    Run,
    Statement,
    StatementIndex,
    Subtype,
    TooManyLinesError,
    UnfaithfulClaim,
    flagged_statements,
    labelled_statements,
    read_ablation,
    read_json_lines,
    read_questions,
    read_runs,
    write_json_lines,
    write_json_pair,
)
from tests.helpers import UNSUPPORTED

SUPPORTED = (Grade.STRONG, Grade.NONE, Grade.NONE, Grade.NONE, Grade.NONE)

SUPPORTED_STATEMENT_JSON: dict[str, object] = {
    "chars": 15,
    "extracted_chars": 15,
    "repeat_of": None,
    "grades": ["strong", "none", "none", "none", "none"],
    "evaluable": None,
}
UNSUPPORTED_STATEMENT_JSON: dict[str, object] = {
    "chars": 15,
    "extracted_chars": 15,
    "repeat_of": None,
    "grades": ["moderate", "weak", "none", "none", "none"],
    "evaluable": True,
}
EMPTY_ANSWER_JSON: dict[str, object] = {"question": 0, "chars": 0, "statements": [], "claims": []}
CLAIM_JSON: dict[str, object] = {
    "statement": 0,
    "outcome": "unfaithful",
    "misinformation_type": "information not supplied by context",
    "unwarranted_deduction": None,
}
ANSWER_TEXT_JSON: dict[str, object] = {
    "question": 0,
    "text": "TP53 binds DNA.",
    "statements": ["TP53 binds DNA."],
    "claims": [{"statement": 0, "span": "TP53 ==binds DNA==.", "reason": "not in the passages"}],
}


def json_lines_file(tmp_path: Path, *lines: object) -> Path:
    path = tmp_path / "lines.jsonl"
    _ = path.write_text("".join(f"{json.dumps(line)}\n" for line in lines), encoding="utf-8")
    return path


def unfaithful_answer_json(question: QuestionId, subtype: str | None) -> dict[str, object]:
    return {
        "question": question,
        "chars": 15,
        "statements": [UNSUPPORTED_STATEMENT_JSON],
        "claims": [
            {
                **CLAIM_JSON,
                "subtype": subtype,
                "unwarranted_deduction": None if subtype is None else False,
            }
        ],
    }


def run_file(root: Path, model: str, condition: str, *answers: object) -> Path:
    path = root / model / f"{condition}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("".join(f"{json.dumps(answer)}\n" for answer in answers), encoding="utf-8")
    return path


def statement(chars: int, grades: tuple[Grade, ...], *, evaluable: bool | None) -> Statement:
    return Statement(
        chars=chars, extracted_chars=chars, repeat_of=None, grades=grades, evaluable=evaluable
    )


def test_a_statement_shorter_than_five_characters_is_never_flagged() -> None:
    assert flagged_statements([statement(4, UNSUPPORTED, evaluable=None)]) == []


def test_a_statement_whose_stripped_length_exceeds_its_extracted_length_is_refused() -> None:
    with pytest.raises(ValidationError) as refused:
        _ = Statement(
            chars=15, extracted_chars=14, repeat_of=None, grades=SUPPORTED, evaluable=None
        )

    assert [detail["msg"] for detail in refused.value.errors()] == [
        "Value error, 15 stripped characters of 14"
    ]


def test_one_strong_grade_supports_a_statement() -> None:
    assert flagged_statements([statement(15, SUPPORTED, evaluable=None)]) == []


def test_a_missing_grade_counts_as_below_strong() -> None:
    grades = (Grade.MISSING, Grade.MODERATE, Grade.NONE, Grade.NONE, Grade.NONE)

    assert flagged_statements([statement(15, grades, evaluable=True)]) == [0]


LABELLED = (
    GradedStatement(text="TP53 binds DNA.", grades=SUPPORTED),
    GradedStatement(text=" ", grades=SUPPORTED),
    GradedStatement(text="tp53  binds DNA. ", grades=UNSUPPORTED),
)


def test_a_statement_is_measured_by_its_stripped_length() -> None:
    statements = labelled_statements(LABELLED, [True, None, True])

    assert [statement.chars for statement in statements] == [15, 0, 16]


def test_a_statement_repeating_an_earlier_text_points_at_its_first_copy() -> None:
    statements = labelled_statements(LABELLED, [True, None, True])

    assert [statement.repeat_of for statement in statements] == [None, None, 0]


def test_copies_of_one_text_are_one_claim_at_the_first_copy_if_any_copy_is_flagged() -> None:
    graded = [
        GradedStatement(text="TP53 binds DNA.", grades=SUPPORTED),
        GradedStatement(text="KRAS is a GTPase.", grades=SUPPORTED),
        GradedStatement(text="tp53  binds DNA. ", grades=UNSUPPORTED),
    ]

    assert flagged_statements(labelled_statements(graded, [True, None, True])) == [0]


def test_a_flagged_statement_judged_not_evaluable_stays_flagged_without_a_claim() -> None:
    answer = Answer(
        question=QuestionId(0),
        chars=15,
        statements=(statement(15, UNSUPPORTED, evaluable=False),),
        claims=(),
    )

    assert flagged_statements(answer.statements) == [StatementIndex(0)]


def test_an_answers_file_reads_back_in_order(tmp_path: Path) -> None:
    flagged_answer = {
        "question": 4,
        "chars": 15,
        "statements": [UNSUPPORTED_STATEMENT_JSON],
        "claims": [{**CLAIM_JSON, "subtype": "injection", "unwarranted_deduction": False}],
    }
    path = json_lines_file(tmp_path, flagged_answer, EMPTY_ANSWER_JSON)

    assert read_json_lines(path, Answer, lines_max=QUESTIONS_MAX) == (
        Answer(
            question=QuestionId(4),
            chars=15,
            statements=(statement(15, UNSUPPORTED, evaluable=True),),
            claims=(
                UnfaithfulClaim(
                    statement=StatementIndex(0),
                    outcome=Outcome.UNFAITHFUL,
                    subtype=Subtype.INJECTION,
                    unwarranted_deduction=False,
                    misinformation_type=MisinformationType.NOT_SUPPLIED,
                ),
            ),
        ),
        Answer(question=QuestionId(0), chars=0, statements=(), claims=()),
    )


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(
            {**EMPTY_ANSWER_JSON, "statements": [UNSUPPORTED_STATEMENT_JSON]},
            id="a flagged statement without a claim",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [{**UNSUPPORTED_STATEMENT_JSON, "evaluable": False}],
                "claims": [{"statement": 0, "outcome": "faithful"}],
            },
            id="a claim on a statement judged not evaluable",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [{**UNSUPPORTED_STATEMENT_JSON, "evaluable": None}],
            },
            id="a flagged statement without an evaluability verdict",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [
                    UNSUPPORTED_STATEMENT_JSON,
                    {**SUPPORTED_STATEMENT_JSON, "repeat_of": 0, "evaluable": False},
                ],
                "claims": [{"statement": 0, "outcome": "faithful"}],
            },
            id="a repeated statement judged both ways",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [
                    {**SUPPORTED_STATEMENT_JSON, "repeat_of": 1},
                    SUPPORTED_STATEMENT_JSON,
                ],
            },
            id="a repeat pointing forward",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [
                    SUPPORTED_STATEMENT_JSON,
                    {**SUPPORTED_STATEMENT_JSON, "repeat_of": 0},
                    {**SUPPORTED_STATEMENT_JSON, "repeat_of": 1},
                ],
            },
            id="a repeat of a repeat",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [{**SUPPORTED_STATEMENT_JSON, "chars": 0, "evaluable": True}],
            },
            id="an empty statement with an evaluability verdict",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [UNSUPPORTED_STATEMENT_JSON],
                "claims": [{"statement": 0, "outcome": "undecided"}],
            },
            id="a claim with an unknown outcome",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [UNSUPPORTED_STATEMENT_JSON],
                "claims": [CLAIM_JSON],
            },
            id="an unfaithful claim without its subtype field",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [UNSUPPORTED_STATEMENT_JSON],
                "claims": [
                    {
                        **CLAIM_JSON,
                        "subtype": "injection",
                        "unwarranted_deduction": False,
                        "span": "TP53 ==binds DNA==",
                    }
                ],
            },
            id="a claim carrying text",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [UNSUPPORTED_STATEMENT_JSON],
                "claims": [{**CLAIM_JSON, "subtype": "injection"}],
            },
            id="a subtype without its deduction flag",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [UNSUPPORTED_STATEMENT_JSON],
                "claims": [{**CLAIM_JSON, "subtype": None, "unwarranted_deduction": False}],
            },
            id="a deduction flag without its subtype",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [{**SUPPORTED_STATEMENT_JSON, "grades": ["strong"]}],
            },
            id="a statement without five grades",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [{**SUPPORTED_STATEMENT_JSON, "chars": STATEMENT_CHARS_MAX + 1}],
            },
            id="a statement past its length bound",
        ),
        pytest.param(
            {
                **EMPTY_ANSWER_JSON,
                "statements": [SUPPORTED_STATEMENT_JSON] * (STATEMENTS_PER_ANSWER_MAX + 1),
            },
            id="an answer past its statement bound",
        ),
        pytest.param({**EMPTY_ANSWER_JSON, "text": "TP53 binds DNA."}, id="answer text"),
        pytest.param({**EMPTY_ANSWER_JSON, "model": "llama"}, id="an unknown field"),
    ],
)
def test_a_malformed_answer_is_refused_with_its_line_number(tmp_path: Path, answer: object) -> None:
    path = json_lines_file(tmp_path, EMPTY_ANSWER_JSON, answer)

    with pytest.raises(MalformedLineError) as refusal:
        _ = read_json_lines(path, Answer, lines_max=QUESTIONS_MAX)

    assert refusal.value.path == path
    assert refusal.value.line == 2


def test_an_answer_text_reads_back(tmp_path: Path) -> None:
    path = json_lines_file(tmp_path, ANSWER_TEXT_JSON)

    (text,) = read_json_lines(path, AnswerText, lines_max=QUESTIONS_MAX)

    assert text.claims == (
        ClaimText(
            statement=StatementIndex(0), span="TP53 ==binds DNA==.", reason="not in the passages"
        ),
    )


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            {
                **ANSWER_TEXT_JSON,
                "claims": [{"statement": 0, "span": "TP53 ==binds", "reason": ""}],
            },
            id="a span with an unpaired tag",
        ),
        pytest.param(
            {**ANSWER_TEXT_JSON, "claims": [{"statement": 1, "span": "", "reason": ""}]},
            id="a claim past the statements",
        ),
        pytest.param(
            {**ANSWER_TEXT_JSON, "text": "x" * (ANSWER_CHARS_MAX + 1)},
            id="an answer past its length bound",
        ),
    ],
)
def test_a_malformed_answer_text_is_refused(tmp_path: Path, text: object) -> None:
    path = json_lines_file(tmp_path, text)

    with pytest.raises(MalformedLineError) as refusal:
        _ = read_json_lines(path, AnswerText, lines_max=QUESTIONS_MAX)

    assert (refusal.value.path, refusal.value.line) == (path, 1)


def test_a_file_past_its_line_bound_is_refused(tmp_path: Path) -> None:
    path = json_lines_file(tmp_path, EMPTY_ANSWER_JSON, EMPTY_ANSWER_JSON, EMPTY_ANSWER_JSON)

    with pytest.raises(TooManyLinesError) as refusal:
        _ = read_json_lines(path, Answer, lines_max=2)

    assert (refusal.value.path, refusal.value.lines_max) == (path, 2)


def test_a_write_past_its_line_bound_is_refused_before_the_file_changes(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    questions = [Question(id=QuestionId(number), text="?") for number in range(3)]

    with pytest.raises(TooManyLinesError) as refusal:
        write_json_lines(path, questions, lines_max=2)

    assert (refusal.value.path, refusal.value.lines_max) == (path, 2)
    assert not path.exists()


def test_runs_are_read_from_model_folders_and_condition_files_in_order(tmp_path: Path) -> None:
    _ = run_file(tmp_path, "qwen3_8b", "baseline", EMPTY_ANSWER_JSON)
    _ = run_file(tmp_path, "llama_3_1_8b", "generic", EMPTY_ANSWER_JSON)
    _ = run_file(tmp_path, "llama_3_1_8b", "baseline")

    runs = read_runs(tmp_path)

    assert [(run.model, run.condition, len(run.answers)) for run in runs] == [
        ("llama_3_1_8b", "baseline", 0),
        ("llama_3_1_8b", "generic", 1),
        ("qwen3_8b", "baseline", 1),
    ]
    assert runs[1] == Run(
        model=ModelId("llama_3_1_8b"),
        condition=ConditionId("generic"),
        answers=(Answer(question=QuestionId(0), chars=0, statements=(), claims=()),),
    )


def test_a_badly_named_model_folder_is_refused_with_its_path(tmp_path: Path) -> None:
    path = run_file(tmp_path, "Llama 3.1", "generic", EMPTY_ANSWER_JSON)

    with pytest.raises(MalformedRunPathError) as refusal:
        _ = read_runs(tmp_path)

    assert refusal.value.path == path.parent


@pytest.mark.parametrize(
    "condition",
    [
        pytest.param("Generic", id="a condition file outside the pattern"),
        pytest.param("x" * (ID_CHARS_MAX + 1), id="a condition past its bound"),
    ],
)
def test_a_badly_named_condition_file_is_refused_with_its_path(
    tmp_path: Path, condition: str
) -> None:
    path = run_file(tmp_path, "llama_3_1_8b", condition, EMPTY_ANSWER_JSON)

    with pytest.raises(MalformedRunPathError) as refusal:
        _ = read_runs(tmp_path)

    assert refusal.value.path == path


def test_a_questions_file_reads_back_in_order(tmp_path: Path) -> None:
    path = json_lines_file(
        tmp_path, {"id": 1, "text": "What regulates OAS1?"}, {"id": 0, "text": "?"}
    )

    assert read_json_lines(path, Question, lines_max=QUESTIONS_MAX) == (
        Question(id=QuestionId(1), text="What regulates OAS1?"),
        Question(id=QuestionId(0), text="?"),
    )


def test_a_question_listed_twice_is_refused_with_its_second_line(tmp_path: Path) -> None:
    path = json_lines_file(
        tmp_path, {"id": 1, "text": "?"}, {"id": 0, "text": "?"}, {"id": 1, "text": "!"}
    )

    with pytest.raises(RepeatedKeyError) as refusal:
        _ = read_questions(path)

    assert (refusal.value.path, refusal.value.line, refusal.value.key) == (path, 3, 1)


def test_a_retrieval_without_passages_is_refused(tmp_path: Path) -> None:
    path = json_lines_file(tmp_path, {"question": 0, "passages": []})

    with pytest.raises(MalformedLineError) as refusal:
        _ = read_json_lines(path, Retrieval, lines_max=QUESTIONS_MAX)

    assert (refusal.value.path, refusal.value.line) == (path, 1)


def test_a_retrieval_past_its_passage_bound_is_refused(tmp_path: Path) -> None:
    passages = ["TP53 binds DNA."] * (PASSAGES_PER_QUESTION_MAX + 1)
    path = json_lines_file(tmp_path, {"question": 0, "passages": passages})

    with pytest.raises(MalformedLineError) as refusal:
        _ = read_json_lines(path, Retrieval, lines_max=QUESTIONS_MAX)

    assert (refusal.value.path, refusal.value.line) == (path, 1)


def test_a_run_with_some_unfaithful_claims_subtyped_and_others_not_is_refused(
    tmp_path: Path,
) -> None:
    path = run_file(
        tmp_path,
        "llama_3_1_8b",
        "generic",
        unfaithful_answer_json(QuestionId(0), "injection"),
        unfaithful_answer_json(QuestionId(1), None),
    )

    with pytest.raises(PartlySubtypedRunError) as refusal:
        _ = read_runs(tmp_path)

    assert refusal.value.path == path


def test_a_review_without_a_verdict_cannot_be_marked_evaluable(tmp_path: Path) -> None:
    review = {
        "task": "a",
        "sample": "five_passage",
        "model": "llama_3_1_8b",
        "question": 0,
        "judge": None,
        "evaluable": True,
        "ratings": ["faithful", "faithful"],
        "design_cell": "faithful|cell",
        "inclusion_probability": 0.5,
    }
    path = json_lines_file(tmp_path, review)

    with pytest.raises(MalformedLineError) as refusal:
        _ = read_json_lines(path, Review, lines_max=REVIEWS_MAX)

    assert (refusal.value.path, refusal.value.line) == (path, 1)


ABLATED_JSON: dict[str, object] = {
    "question": 0,
    "verdict": "unfaithful",
    "subtype": "injection",
    "missing": [],
    "changed": [[0, 1]],
    "flipped": [[0, 1]],
}
PATTERN_JSON: dict[str, object] = {
    "head": [0, 0],
    "induction": 71.6,
    "duplicate_token": 9.4,
    "previous_token": 0.0,
}


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(
            {**ABLATED_JSON, "verdict": "faithful"}, id="a faithful statement with a subtype"
        ),
        pytest.param(
            {**ABLATED_JSON, "flipped": [[1, 1]]}, id="a flip on a head that kept the text"
        ),
        pytest.param(
            {**ABLATED_JSON, "missing": [[0, 1]]}, id="a changed head without a continuation"
        ),
        pytest.param({**ABLATED_JSON, "changed": [[0, 1], [0, 1]]}, id="a changed head twice"),
        pytest.param({**ABLATED_JSON, "missing": [[0, 2], [0, 2]]}, id="a missing head twice"),
    ],
)
def test_a_malformed_ablated_statement_is_refused(tmp_path: Path, line: object) -> None:
    path = json_lines_file(tmp_path, line)

    with pytest.raises(MalformedLineError) as refusal:
        _ = read_json_lines(path, AblatedStatement, lines_max=QUESTIONS_MAX)

    assert (refusal.value.path, refusal.value.line) == (path, 1)


def test_an_ablation_naming_a_head_outside_the_grid_is_refused(tmp_path: Path) -> None:
    ablation_files(tmp_path, statements=[ABLATED_JSON], patterns=[])

    with pytest.raises(HeadOutsideGridError) as refusal:
        _ = read_ablation(tmp_path)

    assert refusal.value.path == tmp_path / "statements.jsonl"
    assert refusal.value.line == 1


def test_an_ablation_naming_a_missing_head_outside_the_grid_is_refused(tmp_path: Path) -> None:
    outside: dict[str, object] = {
        **ABLATED_JSON,
        "missing": [[1, 0]],
        "changed": [],
        "flipped": None,
    }
    ablation_files(tmp_path, statements=[outside], patterns=[])

    with pytest.raises(HeadOutsideGridError) as refusal:
        _ = read_ablation(tmp_path)

    assert (refusal.value.path, refusal.value.line) == (tmp_path / "statements.jsonl", 1)


def test_hit_rates_naming_a_head_outside_the_grid_are_refused(tmp_path: Path) -> None:
    ablation_files(tmp_path, statements=[], patterns=[{**PATTERN_JSON, "head": [0, 1]}])

    with pytest.raises(HeadOutsideGridError) as refusal:
        _ = read_ablation(tmp_path)

    assert refusal.value.path == tmp_path / "attention-patterns.jsonl"
    assert refusal.value.line == 1


def test_a_head_with_two_lines_of_hit_rates_is_refused(tmp_path: Path) -> None:
    ablation_files(tmp_path, statements=[], patterns=[PATTERN_JSON, PATTERN_JSON])

    with pytest.raises(DuplicatePatternHeadError) as refusal:
        _ = read_ablation(tmp_path)

    assert refusal.value.path == tmp_path / "attention-patterns.jsonl"


def test_a_model_shape_of_another_version_is_refused_with_its_path(tmp_path: Path) -> None:
    ablation_files(tmp_path, statements=[], patterns=[])
    shape = {"version": 2, "model": "llama_3_1_8b", "layers": 1, "heads_per_layer": 1}
    _ = (tmp_path / "model.json").write_text(json.dumps(shape), encoding="utf-8")

    with pytest.raises(MalformedJsonFileError) as refusal:
        _ = read_ablation(tmp_path)

    assert refusal.value.path == tmp_path / "model.json"


@pytest.mark.parametrize(
    ("layers", "heads_per_layer"),
    [
        pytest.param(0, 1, id="no layers"),
        pytest.param(LAYERS_MAX + 1, 1, id="layers past the bound"),
        pytest.param(1, 0, id="no heads"),
        pytest.param(1, HEADS_PER_LAYER_MAX + 1, id="heads past the bound"),
    ],
)
def test_a_model_shape_outside_its_bounds_is_refused(
    tmp_path: Path, layers: int, heads_per_layer: int
) -> None:
    ablation_files(tmp_path, statements=[], patterns=[])
    shape = {"version": 1, "model": "m", "layers": layers, "heads_per_layer": heads_per_layer}
    _ = (tmp_path / "model.json").write_text(json.dumps(shape), encoding="utf-8")

    with pytest.raises(MalformedJsonFileError) as refusal:
        _ = read_ablation(tmp_path)

    assert refusal.value.path == tmp_path / "model.json"


def test_a_model_shape_lists_every_head_layer_by_layer() -> None:
    shape = ModelShape(version=1, model=ModelId("m"), layers=2, heads_per_layer=2)

    assert shape.heads() == ((0, 0), (0, 1), (1, 0), (1, 1))


def test_a_model_shape_counts_its_heads_without_listing_them() -> None:
    shape = ModelShape(version=1, model=ModelId("m"), layers=3, heads_per_layer=4)

    assert shape.head_count == 12


@pytest.mark.parametrize(
    "line",
    [
        pytest.param({**PATTERN_JSON, "induction": 100.1}, id="a rate above 100"),
        pytest.param({**PATTERN_JSON, "previous_token": -0.1}, id="a negative rate"),
        pytest.param(
            {**PATTERN_JSON, "induction": 60.0, "duplicate_token": 40.1},
            id="rates summing above 100",
        ),
    ],
)
def test_malformed_hit_rates_are_refused(tmp_path: Path, line: object) -> None:
    path = json_lines_file(tmp_path, line)

    with pytest.raises(MalformedLineError) as refusal:
        _ = read_json_lines(path, PatternHitRates, lines_max=QUESTIONS_MAX)

    assert (refusal.value.path, refusal.value.line) == (path, 1)


def ablation_files(
    directory: Path, *, statements: Sequence[object], patterns: Sequence[object]
) -> None:
    shape = {"version": 1, "model": "llama_3_1_8b", "layers": 1, "heads_per_layer": 1}
    _ = (directory / "model.json").write_text(json.dumps(shape), encoding="utf-8")
    for name, lines in (("statements.jsonl", statements), ("attention-patterns.jsonl", patterns)):
        _ = (directory / name).write_text(
            "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
        )


def test_a_pair_whose_second_write_fails_leaves_no_stale_second_file(tmp_path: Path) -> None:
    first, second = tmp_path / "questions.jsonl", tmp_path / "retrieved.jsonl"
    question = Question(id=QuestionId(0), text="?")
    retrieval = Retrieval(question=QuestionId(0), passages=("TP53 binds DNA.",))
    write_json_pair(first, [question], second, [retrieval], lines_max=1)

    with pytest.raises(TooManyLinesError):
        write_json_pair(first, [question], second, [retrieval, retrieval], lines_max=1)

    assert read_json_lines(first, Question, lines_max=1) == (question,)
    assert not second.exists()


def test_a_run_that_answers_a_question_twice_is_refused(tmp_path: Path) -> None:
    path = run_file(tmp_path, "llama_3_1_8b", "generic", EMPTY_ANSWER_JSON, EMPTY_ANSWER_JSON)

    with pytest.raises(RepeatedKeyError) as refusal:
        _ = read_runs(tmp_path)

    assert (refusal.value.path, refusal.value.line, refusal.value.key) == (path, 2, 0)


@pytest.mark.parametrize(
    "design_cell",
    [
        pytest.param("cell", id="no selection"),
        pytest.param("undecided|cell", id="a selection that is no outcome"),
        pytest.param("llama_3_1_8b|baseline|cell", id="three parts"),
    ],
)
def test_a_review_whose_design_cell_names_no_selection_is_refused(
    tmp_path: Path, design_cell: str
) -> None:
    review = {
        "task": "a",
        "sample": "five_passage",
        "model": "llama_3_1_8b",
        "question": 0,
        "judge": "faithful",
        "evaluable": True,
        "ratings": ["faithful", "faithful"],
        "design_cell": design_cell,
        "inclusion_probability": 0.5,
    }
    path = json_lines_file(tmp_path, review)

    with pytest.raises(MalformedLineError) as refusal:
        _ = read_json_lines(path, Review, lines_max=REVIEWS_MAX)

    assert (refusal.value.path, refusal.value.line) == (path, 1)


@pytest.mark.parametrize(
    ("design_cell", "selected"),
    [
        pytest.param("unfaithful|no_batch2_group", Outcome.UNFAITHFUL, id="five passages"),
        pytest.param(
            "qwen3_8b|baseline|faithful|forty_passage_batch2_qwen_5",
            Outcome.FAITHFUL,
            id="forty passages",
        ),
    ],
)
def test_a_design_cell_names_the_outcome_its_statement_was_selected_for(
    design_cell: str, selected: Outcome
) -> None:
    review = Review.model_validate(
        {
            "task": "a",
            "sample": "five_passage",
            "model": "qwen3_8b",
            "question": 0,
            "judge": "faithful",
            "evaluable": True,
            "ratings": ["faithful", "faithful"],
            "design_cell": design_cell,
            "inclusion_probability": 0.5,
        }
    )

    assert review.design_cell == DesignCell(text=design_cell, selected=selected)
