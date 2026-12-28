from pathlib import Path

import pytest

from confabulation.dataset import ModelId
from confabulation.generation import Condition
from confabulation.journal import Stage
from confabulation.local_main import (
    AblateCommand,
    GenerateCommand,
    LocalModelFlags,
    MissingModelConfigError,
    parsed_command,
)
from confabulation.model_settings import Device

MODEL = ["--questions", "q.jsonl", "--condition", "baseline", "--model-path", "models/llama"]
ABLATE = [
    "ablate",
    "runs/a",
    *MODEL,
    "--model-id",
    "llama_3_1_8b",
    "--reference-dataset",
    "monology/pile-uncopyrighted",
    "--reference-file",
    "test.jsonl.zst",
]


def ablate_command(device: Device) -> AblateCommand:
    return AblateCommand(
        stage=Stage.ABLATE,
        directory=Path("runs/a"),
        questions=Path("q.jsonl"),
        condition=Condition.BASELINE,
        local=LocalModelFlags(model_path=Path("models/llama"), device=device),
        model_id=ModelId("llama_3_1_8b"),
        reference_dataset="monology/pile-uncopyrighted",
        reference_file="test.jsonl.zst",
    )


def test_the_ablation_runs_on_the_named_device() -> None:
    assert parsed_command([*ABLATE, "--device", "cpu"], device=Device.MPS) == ablate_command(
        Device.CPU
    )


def test_without_a_device_the_ablation_takes_the_default_one() -> None:
    assert parsed_command(ABLATE, device=Device.XPU) == ablate_command(Device.XPU)


def test_local_generation_parses_its_retrievals_and_condition() -> None:
    arguments = ["generate", "runs/a", *MODEL, "--retrieved", "r.jsonl", "--device", "mps"]

    assert parsed_command(arguments, device=Device.CPU) == GenerateCommand(
        stage=Stage.GENERATE,
        directory=Path("runs/a"),
        questions=Path("q.jsonl"),
        condition=Condition.BASELINE,
        local=LocalModelFlags(model_path=Path("models/llama"), device=Device.MPS),
        retrieved=Path("r.jsonl"),
    )


def test_a_model_id_outside_the_id_pattern_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    arguments = [*ABLATE, "--model-id", "Llama-3.1"]

    with pytest.raises(SystemExit) as refused:
        _ = parsed_command(arguments, device=Device.CPU)

    assert refused.value.code == 2
    lines = capsys.readouterr().err.splitlines()
    (first,) = [number for number, line in enumerate(lines) if ": error: " in line]
    assert lines[first : first + 2] == [
        "confabulation-local: error: 1 validation error for AblateCommand",
        "model_id",
    ]


def test_a_model_path_without_a_config_is_refused_with_its_path(tmp_path: Path) -> None:
    flags = LocalModelFlags(model_path=tmp_path, device=Device.CPU)

    with pytest.raises(MissingModelConfigError) as refused:
        _ = flags.settings(new_tokens_max=8)

    assert refused.value.path == tmp_path / "config.json"
