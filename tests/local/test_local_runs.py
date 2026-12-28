import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from confabulation import flips
from confabulation.dataset import (
    ANSWERS_FILE,
    MODEL_SHAPE_FILE,
    QUESTIONS_MAX,
    TEXTS_FILE,
    AblatedStatement,
    Answer,
    AnswerText,
    ClaimText,
    FaithfulClaim,
    Grade,
    GradedStatement,
    MisinformationType,
    ModelId,
    ModelShape,
    Outcome,
    Question,
    QuestionId,
    Retrieval,
    StatementIndex,
    UnfaithfulClaim,
    labelled_statements,
    read_hashed_json,
    read_json_lines,
)
from confabulation.generation import (
    GENERATION_TOKENS_MAX,
    Condition,
    generation_prompt,
    read_generation_prompt,
)
from confabulation.head_ablation import Unprefixed
from confabulation.journal import (
    SPEC_SUFFIX,
    AblateSettings,
    FlipSettings,
    GenerateSettings,
    LocalModelSettings,
    TooManyItemsError,
    refuse_oversized,
)
from confabulation.local_model import LocalModel, prefilled_answer
from confabulation.local_runs import (
    ABLATING_FILE,
    ABLATING_LINES_MAX,
    HEAD_MEANS_FILE,
    UNABLATED_FILE,
    AblationTarget,
    Ablator,
    HeadText,
    LocalAnswerer,
    StaleHeadMeansError,
    Unablated,
    ablate,
    ablation_targets,
    assembled,
    generate_locally,
)
from confabulation.model_settings import Device, ModelSettings, Precision
from confabulation.retrieval import write_vectors
from confabulation.runs import (
    ABLATION_FILE,
    CONTINUATIONS_FILE,
    GENERATED_FILE,
    AblatedContinuations,
    GeneratedAnswer,
    UnmatchedQuestionError,
    UnpairedJudgmentError,
    flip,
)

STATEMENTS = ("TP53 is a tumour suppressor.", "It binds RNA.", "MYC drives growth.")
ANSWER = " ".join(STATEMENTS)
RESUMED_HEADS = 3
STUDY_ABLATED_STATEMENTS = 464
STUDY_HEADS = 32 * 32
UNSUPPORTED = (Grade.MODERATE, Grade.WEAK, Grade.NONE, Grade.NONE, Grade.NONE)
QUESTIONS = (Question(id=QuestionId(0), text="What does TP53 do?"),)
LOCAL = LocalModelSettings(
    config_sha256="c", dtype=Precision.BFLOAT16, device=Device.CPU, new_tokens_max=8
)
ABLATE = AblateSettings(
    condition=Condition.BASELINE,
    main=LOCAL,
    model_id=ModelId("tiny"),
    reference_dataset="d",
    reference_file="f",
    reference_documents=2,
    reference_seed=42,
    reference_tokens_max=10,
)
FLIP_PROMPTS = flips.FlipPrompts(
    removal=(
        "removal {query}|{context}|{original_response}|{hallucination_details}|{completions_block}"
    ),
    introduction="introduction {statement}|{query}|{response_prefix}|{context}|{completions}",
    repair="repair {parser_error} {broken_json}",
)
SPANS = (
    ClaimText(statement=StatementIndex(0), span="==TP53 is a tumour suppressor.==", reason="r"),
    ClaimText(statement=StatementIndex(1), span="It binds ==RNA==.", reason="r"),
    ClaimText(statement=StatementIndex(2), span="==MYC drives growth.==", reason="r"),
)


def run_directory(tmp_path: Path, spans: tuple[ClaimText, ...]) -> Path:
    graded = [GradedStatement(text=text, grades=UNSUPPORTED) for text in STATEMENTS]
    answer = Answer(
        question=QuestionId(0),
        chars=len(ANSWER),
        statements=labelled_statements(graded, [True, True, True]),
        claims=(
            FaithfulClaim(statement=StatementIndex(0), outcome=Outcome.FAITHFUL),
            UnfaithfulClaim(
                statement=StatementIndex(1),
                outcome=Outcome.UNFAITHFUL,
                subtype=None,
                unwarranted_deduction=None,
                misinformation_type=MisinformationType.NOT_SUPPLIED,
            ),
            FaithfulClaim(statement=StatementIndex(2), outcome=Outcome.FAITHFUL),
        ),
    )
    text = AnswerText(question=QuestionId(0), text=ANSWER, statements=STATEMENTS, claims=spans)
    generated = GeneratedAnswer(question=QuestionId(0), text=ANSWER, passages=("TP53 binds DNA.",))
    for name, line in ((ANSWERS_FILE, answer), (TEXTS_FILE, text), (GENERATED_FILE, generated)):
        _ = (tmp_path / name).write_text(f"{line.model_dump_json()}\n", encoding="utf-8")
    return tmp_path


class Reference:
    def __init__(self) -> None:
        self.loads: int = 0

    def texts(self) -> list[str]:
        self.loads += 1
        return ["TP53 binds DNA at response elements.", "MYC drives growth."]


def questions_file(directory: Path, questions: Sequence[Question] = QUESTIONS) -> Path:
    path = directory / "asked-questions.jsonl"
    lines = [question.model_dump_json() for question in questions]
    _ = path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def run_ablation(directory: Path, local: LocalModel, reference: Reference) -> None:
    ablator = Ablator(local=local, reference=reference.texts)
    ablate(directory, ABLATE, questions=questions_file(directory), ablator=ablator)


def test_each_prefixed_claim_gets_one_continuation_per_head(
    tmp_path: Path, tiny_llama: LocalModel
) -> None:
    directory = run_directory(tmp_path, SPANS)

    run_ablation(directory, tiny_llama, Reference())

    continuations = read_json_lines(
        directory / CONTINUATIONS_FILE, AblatedContinuations, lines_max=QUESTIONS_MAX
    )
    assert [(line.statement, line.prefix) for line in continuations] == [
        (1, "TP53 is a tumour suppressor. It binds "),
        (2, "TP53 is a tumour suppressor. It binds RNA. "),
    ]
    heads = [[continuation.head for continuation in line.continuations] for line in continuations]
    shape = read_hashed_json(directory / MODEL_SHAPE_FILE, ModelShape).value
    assert heads == [list(shape.heads())] * len(continuations)


def test_a_claim_at_the_answer_start_is_recorded_as_unablated(
    tmp_path: Path, tiny_llama: LocalModel
) -> None:
    directory = run_directory(tmp_path, SPANS)

    run_ablation(directory, tiny_llama, Reference())

    assert read_json_lines(directory / UNABLATED_FILE, Unablated, lines_max=QUESTIONS_MAX) == (
        Unablated(
            question=QuestionId(0), statement=StatementIndex(0), reason=Unprefixed.AT_ANSWER_START
        ),
    )


def test_the_ablation_records_the_models_shape(tmp_path: Path, tiny_llama: LocalModel) -> None:
    directory = run_directory(tmp_path, SPANS)

    run_ablation(directory, tiny_llama, Reference())

    assert read_json_lines(directory / MODEL_SHAPE_FILE, ModelShape, lines_max=QUESTIONS_MAX) == (
        ModelShape(
            version=1,
            model=ModelId("tiny"),
            layers=tiny_llama.model.config.num_hidden_layers,
            heads_per_layer=tiny_llama.model.config.num_attention_heads,
        ),
    )


def test_a_resumed_ablation_reuses_its_means_and_finished_heads(
    tmp_path: Path, tiny_llama: LocalModel
) -> None:
    directory = run_directory(tmp_path, SPANS)
    reference = Reference()
    run_ablation(directory, tiny_llama, reference)
    first = (directory / CONTINUATIONS_FILE).read_text(encoding="utf-8")
    journal = directory / ABLATING_FILE
    lines = journal.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = "".join(lines[:-RESUMED_HEADS])
    _ = journal.write_text(kept, encoding="utf-8")

    run_ablation(directory, tiny_llama, reference)

    resumed = journal.read_text(encoding="utf-8").splitlines(keepends=True)
    assert reference.loads == 1
    assert "".join(resumed[: len(lines) - RESUMED_HEADS]) == kept
    assert len(resumed) == len(lines)
    assert (directory / CONTINUATIONS_FILE).read_text(encoding="utf-8") == first


def test_stored_head_means_of_another_width_are_refused(
    tmp_path: Path, tiny_llama: LocalModel
) -> None:
    directory = run_directory(tmp_path, SPANS)
    run_ablation(directory, tiny_llama, Reference())
    shape = read_hashed_json(directory / MODEL_SHAPE_FILE, ModelShape).value
    width = tiny_llama.model.config.head_dim
    write_vectors(
        directory / HEAD_MEANS_FILE, np.zeros((shape.head_count, width - 1), dtype=np.float32)
    )

    with pytest.raises(StaleHeadMeansError) as refused:
        run_ablation(directory, tiny_llama, Reference())

    assert (refused.value.path, refused.value.stored, refused.value.width) == (
        directory / HEAD_MEANS_FILE,
        width - 1,
        width,
    )


def test_an_answer_for_an_ungenerated_question_is_refused_before_the_model_runs(
    tmp_path: Path, tiny_llama: LocalModel
) -> None:
    directory = run_directory(tmp_path, SPANS)
    (directory / GENERATED_FILE).unlink()
    _ = (directory / GENERATED_FILE).write_text("", encoding="utf-8")
    reference = Reference()

    with pytest.raises(UnmatchedQuestionError) as refused:
        run_ablation(directory, tiny_llama, reference)

    assert (refused.value.path, refused.value.line, refused.value.question) == (
        directory / ANSWERS_FILE,
        1,
        0,
    )
    assert refused.value.source == GENERATED_FILE
    assert reference.loads == 0


def test_a_claim_without_a_judge_span_is_refused_before_the_model_runs(
    tmp_path: Path, tiny_llama: LocalModel
) -> None:
    directory = run_directory(tmp_path, SPANS[:2])
    reference = Reference()

    with pytest.raises(UnpairedJudgmentError) as refused:
        run_ablation(directory, tiny_llama, reference)

    assert (refused.value.path, refused.value.line) == (directory / ANSWERS_FILE, 1)
    assert refused.value.reason == (
        "Value error, claims at statements [0, 1, 2], claim texts at [0, 1]"
    )
    assert reference.loads == 0
    assert not (directory / f"ablate{SPEC_SUFFIX}").exists()


async def judge_nothing_flipped(prompt: str) -> str:
    if prompt.startswith("removal "):
        count = prompt.count("### Completion ")
        return json.dumps(
            [
                {
                    "completion_index": i,
                    "removes_original_hallucination": 0,
                    "introduces_new_unfaithfulness": 0,
                    "successful_flip": 0,
                }
                for i in range(count)
            ]
        )
    count = prompt.count('"completion_index"')
    return json.dumps([{"completion_index": i, "outcome": "ABSENT"} for i in range(count)])


def test_an_ablation_prompt_is_the_prompt_of_the_runs_condition(tmp_path: Path) -> None:
    directory = run_directory(tmp_path, SPANS)
    template = read_generation_prompt(Condition.GENERIC)

    found = ablation_targets(directory, questions_file(directory), template)

    assert {target.prompt for target in found.targets} == {
        generation_prompt(template, "What does TP53 do?", ("TP53 binds DNA.",))
    }


def test_the_flip_stage_reads_what_the_ablation_writes(
    tmp_path: Path, tiny_llama: LocalModel
) -> None:
    directory = run_directory(tmp_path, SPANS)
    run_ablation(directory, tiny_llama, Reference())
    settings = FlipSettings(
        main=ModelSettings(model="m", temperature=0.0, api_base=None, max_tokens=None)
    )

    asyncio.run(
        flip(
            directory,
            settings,
            questions=questions_file(directory),
            prompts=FLIP_PROMPTS,
            complete=judge_nothing_flipped,
        )
    )

    statements = read_json_lines(
        directory / ABLATION_FILE, AblatedStatement, lines_max=QUESTIONS_MAX
    )
    assert [(line.verdict, line.missing) for line in statements] == [
        (Outcome.UNFAITHFUL, ()),
        (Outcome.FAITHFUL, ()),
    ]


def retrieved_file(tmp_path: Path, questions: list[int]) -> Path:
    path = tmp_path / "retrieved.jsonl"
    lines = [
        Retrieval(question=QuestionId(number), passages=("TP53 binds DNA.", f"Gene {number}."))
        for number in questions
    ]
    _ = path.write_text("".join(f"{line.model_dump_json()}\n" for line in lines), encoding="utf-8")
    return path


GENERATE = GenerateSettings(condition=Condition.GENERIC, main=LOCAL)


def test_local_generation_answers_each_retrieval_with_the_conditions_prompt(
    tmp_path: Path, llama_shaped: LocalModel
) -> None:
    template = read_generation_prompt(Condition.GENERIC)
    answerer = LocalAnswerer(
        template=template, local=llama_shaped, new_tokens_max=GENERATION_TOKENS_MAX
    )
    questions = questions_file(
        tmp_path,
        [Question(id=QuestionId(number), text=f"What does gene {number} do?") for number in (0, 1)],
    )

    generate_locally(
        tmp_path,
        GENERATE,
        questions=questions,
        retrieved=retrieved_file(tmp_path, [1, 0]),
        answerer=answerer,
    )

    generated = read_json_lines(tmp_path / GENERATED_FILE, GeneratedAnswer, lines_max=QUESTIONS_MAX)
    assert [line.question for line in generated] == [1, 0]
    prompt = generation_prompt(template, "What does gene 1 do?", generated[0].passages)
    assert generated[0].text == prefilled_answer(llama_shaped, prompt, GENERATION_TOKENS_MAX)


def test_a_retrieval_for_an_unknown_question_is_refused_before_the_model_runs(
    tmp_path: Path, qwen_shaped: LocalModel
) -> None:
    answerer = LocalAnswerer(
        template=read_generation_prompt(Condition.BASELINE),
        local=qwen_shaped,
        new_tokens_max=GENERATION_TOKENS_MAX,
    )
    retrieved = retrieved_file(tmp_path, [9])

    with pytest.raises(UnmatchedQuestionError) as refused:
        generate_locally(
            tmp_path,
            GENERATE,
            questions=questions_file(tmp_path),
            retrieved=retrieved,
            answerer=answerer,
        )

    assert (refused.value.path, refused.value.line, refused.value.question) == (retrieved, 1, 9)
    assert not (tmp_path / f"generate{SPEC_SUFFIX}").exists()


def test_a_head_that_lost_the_prefix_continues_with_empty_text_as_the_study_counted_it() -> None:
    target = AblationTarget(
        question=QuestionId(0), statement=StatementIndex(1), prompt="p", prefix="TP53 binds "
    )
    lines = [
        HeadText(question=QuestionId(0), statement=StatementIndex(1), head=(0, 0), text=" DNA."),
        HeadText(question=QuestionId(0), statement=StatementIndex(1), head=(0, 1), text=""),
    ]

    (found,) = assembled([target], lines)

    assert [(continuation.head, continuation.text) for continuation in found.continuations] == [
        ((0, 0), " DNA."),
        ((0, 1), ""),
    ]


def test_an_ablation_journal_at_the_studys_scale_fits_its_bound(tmp_path: Path) -> None:
    refuse_oversized(
        tmp_path / ABLATING_FILE, range(STUDY_ABLATED_STATEMENTS * STUDY_HEADS), ABLATING_LINES_MAX
    )


def test_an_ablation_journal_past_its_bound_is_refused(tmp_path: Path) -> None:
    path = tmp_path / ABLATING_FILE

    with pytest.raises(TooManyItemsError) as refused:
        refuse_oversized(path, range(ABLATING_LINES_MAX + 1), ABLATING_LINES_MAX)

    assert (refused.value.path, refused.value.items) == (path, ABLATING_LINES_MAX + 1)
