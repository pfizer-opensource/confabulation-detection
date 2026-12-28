from pathlib import Path

import pytest

from confabulation.generation import Condition
from confabulation.journal import Stage
from confabulation.main import (
    AgreeCommand,
    CorpusCommand,
    FlipCommand,
    GenerateCommand,
    GenesCommand,
    IndexCommand,
    JudgeCommand,
    ModelFlags,
    QuestionsCommand,
    ScreenCommand,
    StageCommand,
    SubtypeCommand,
    parsed_command,
)

MODEL = ["--model", "openai/m", "--temperature", "0"]
FLAGS = ModelFlags(model="openai/m", temperature=0.0)
QUESTIONS = ["--questions", "q.jsonl"]
RUN = Path("runs/a")
INVALID_CONDITION = (
    "confabulation generate: error: argument --condition: invalid choice: 'generic_everything'"
)
CONDITIONS = ", ".join(repr(str(condition)) for condition in Condition)
GENERATE = [
    "generate",
    "runs/a",
    *MODEL,
    *QUESTIONS,
    "--retrieved",
    "r.jsonl",
    "--condition",
    "generic_injection",
]


@pytest.mark.parametrize(
    ("arguments", "command"),
    [
        pytest.param(
            ["genes", "c", "--gene-info", "gene_info"],
            GenesCommand(stage=Stage.GENES, directory=Path("c"), gene_info=Path("gene_info")),
            id="genes",
        ),
        pytest.param(
            ["corpus", "c"], CorpusCommand(stage=Stage.CORPUS, directory=Path("c")), id="corpus"
        ),
        pytest.param(
            ["index", "c", "--embedding-model", "openai/e", "--api-base", "http://h"],
            IndexCommand(
                stage=Stage.INDEX,
                directory=Path("c"),
                embedding_model="openai/e",
                api_base="http://h",
            ),
            id="index",
        ),
        pytest.param(
            ["questions", "c", *MODEL, "--embedding-model", "openai/e", "--seed", "7"],
            QuestionsCommand(
                stage=Stage.QUESTIONS,
                directory=Path("c"),
                main=FLAGS,
                embedding_model="openai/e",
                seed=7,
            ),
            id="questions",
        ),
        pytest.param(
            GENERATE,
            GenerateCommand(
                stage=Stage.GENERATE,
                directory=RUN,
                main=FLAGS,
                questions=Path("q.jsonl"),
                retrieved=Path("r.jsonl"),
                condition=Condition.GENERIC_INJECTION,
            ),
            id="generate",
        ),
        pytest.param(
            ["screen", "runs/a", *MODEL, "--api-base", "http://h"],
            ScreenCommand(
                stage=Stage.SCREEN,
                directory=RUN,
                main=ModelFlags(model="openai/m", temperature=0.0, api_base="http://h"),
            ),
            id="screen",
        ),
        pytest.param(
            ["judge", "runs/a", *MODEL, *QUESTIONS],
            JudgeCommand(stage=Stage.JUDGE, directory=RUN, main=FLAGS, questions=Path("q.jsonl")),
            id="judge",
        ),
        pytest.param(
            ["subtype", "runs/a", *MODEL, *QUESTIONS, "--grounding-model", "openai/g"],
            SubtypeCommand(
                stage=Stage.SUBTYPE,
                directory=RUN,
                main=FLAGS,
                questions=Path("q.jsonl"),
                grounding_model="openai/g",
            ),
            id="subtype",
        ),
        pytest.param(
            ["flip", "runs/a", *MODEL, *QUESTIONS],
            FlipCommand(stage=Stage.FLIP, directory=RUN, main=FLAGS, questions=Path("q.jsonl")),
            id="flip",
        ),
        pytest.param(
            ["agree", "runs/a", "--reference", "data/answers/m/baseline.jsonl"],
            AgreeCommand(
                stage=Stage.AGREE, directory=RUN, reference=Path("data/answers/m/baseline.jsonl")
            ),
            id="agree",
        ),
    ],
)
def test_each_stage_parses_into_its_command(arguments: list[str], command: StageCommand) -> None:
    assert parsed_command(arguments) == command


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        pytest.param(
            ["genes", "c"],
            "confabulation genes: error: the following arguments are required: --gene-info",
            id="a missing flag",
        ),
        pytest.param(
            [*GENERATE[:-1], "generic_everything"],
            f"{INVALID_CONDITION} (choose from {CONDITIONS})",
            id="an unknown condition",
        ),
        pytest.param(
            ["genes", "c", "--gene-info", "g", "--api-base", "http://h"],
            "confabulation: error: unrecognized arguments: --api-base http://h",
            id="an api base on a stage without a model",
        ),
        pytest.param(
            ["questions", "c", *MODEL, "--embedding-model", "e", "--seed", "seven"],
            "confabulation: error: 1 validation error for QuestionsCommand\nseed",
            id="a seed that is not a number",
        ),
    ],
)
def test_a_malformed_command_line_is_refused(
    arguments: list[str], error: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as refused:
        _ = parsed_command(arguments)

    assert refused.value.code == 2
    assert error_lines(capsys.readouterr().err, len(error.splitlines())) == error


def error_lines(err: str, count: int) -> str:
    lines = err.splitlines()
    (first,) = [number for number, line in enumerate(lines) if ": error: " in line]
    return "\n".join(lines[first : first + count])
