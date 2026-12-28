import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from confabulation.arguments import parsed_arguments
from confabulation.dataset import ID_CHARS_MAX, ID_PATTERN, ModelId, sha256_hex
from confabulation.generation import GENERATION_TOKENS_MAX, Condition, read_generation_prompt
from confabulation.head_ablation import (
    REFERENCE_DOCUMENTS,
    REFERENCE_SEED,
    REFERENCE_TOKENS_MAX,
    reference_sample,
)
from confabulation.journal import (
    AblateSettings,
    GenerateSettings,
    LocalModelSettings,
    Stage,
    locked,
)
from confabulation.local_model import DTYPE, NEW_TOKENS_MAX, fastest_device, load_model
from confabulation.local_runs import Ablator, LocalAnswerer, ablate, generate_locally
from confabulation.model_settings import Device, Precision

MODEL_CONFIG_FILE: Final = "config.json"
REFERENCE_CACHE: Final = "reference-cache"
DEVICE_FIELD: Final = "device"


class LocalModelFlags(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    model_path: Path
    device: Device

    def settings(self, *, new_tokens_max: int) -> LocalModelSettings:
        path = self.model_path / MODEL_CONFIG_FILE
        try:
            config = path.read_bytes()
        except FileNotFoundError as error:
            raise MissingModelConfigError(path) from error
        return LocalModelSettings(
            config_sha256=sha256_hex(config),
            dtype=Precision(str(DTYPE)),
            device=self.device,
            new_tokens_max=new_tokens_max,
        )


class MissingModelConfigError(Exception):
    def __init__(self, path: Path) -> None:
        super().__init__(f"{path}: no model config; point --model-path at a saved model")
        self.path: Path = path


class LocalStageCommand(Protocol):
    @property
    def directory(self) -> Path: ...

    def run(self) -> None: ...


class GenerateCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.GENERATE]
    directory: Path
    questions: Path
    condition: Condition
    local: LocalModelFlags
    retrieved: Path

    def run(self) -> None:
        model = self.local.settings(new_tokens_max=GENERATION_TOKENS_MAX)
        settings = GenerateSettings(condition=self.condition, main=model)
        answerer = LocalAnswerer(
            template=read_generation_prompt(settings.condition),
            local=load_model(self.local.model_path, self.local.device),
            new_tokens_max=model.new_tokens_max,
        )
        generate_locally(
            self.directory,
            settings,
            questions=self.questions,
            retrieved=self.retrieved,
            answerer=answerer,
        )


class AblateCommand(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    stage: Literal[Stage.ABLATE]
    directory: Path
    questions: Path
    condition: Condition
    local: LocalModelFlags
    model_id: Annotated[ModelId, Field(pattern=ID_PATTERN, max_length=ID_CHARS_MAX)]
    reference_dataset: str
    reference_file: str

    def run(self) -> None:
        settings = AblateSettings(
            condition=self.condition,
            main=self.local.settings(new_tokens_max=NEW_TOKENS_MAX),
            model_id=self.model_id,
            reference_dataset=self.reference_dataset,
            reference_file=self.reference_file,
            reference_documents=REFERENCE_DOCUMENTS,
            reference_seed=REFERENCE_SEED,
            reference_tokens_max=REFERENCE_TOKENS_MAX,
        )
        ablator = Ablator(
            local=load_model(self.local.model_path, self.local.device),
            reference=lambda: reference_sample(
                settings.reference_dataset,
                settings.reference_file,
                self.directory / REFERENCE_CACHE,
                seed=settings.reference_seed,
            ),
        )
        ablate(self.directory, settings, questions=self.questions, ablator=ablator)


DESCRIPTIONS: Final = {
    "directory": "the run directory the stage reads and writes",
    "questions": "questions.jsonl the answers were asked from",
    "condition": "prompt condition of the run",
    "model_path": "directory of the saved model and tokenizer",
    "device": "torch device to run the model on",
    "retrieved": "retrieved.jsonl holding each question's passages",
    "model_id": "id the ablation records for the model",
    "reference_dataset": "Hugging Face dataset the head means are taken over",
    "reference_file": "file of that dataset to read",
}
COMMANDS: Final = (GenerateCommand, AblateCommand)


def main() -> None:
    execute(parsed_command(sys.argv[1:], device=fastest_device()))


def parsed_command(arguments: Sequence[str], *, device: Device) -> LocalStageCommand:
    return parsed_arguments(
        "confabulation-local",
        COMMANDS,
        arguments,
        defaults={DEVICE_FIELD: device.value},
        descriptions=DESCRIPTIONS,
    )


def execute(command: LocalStageCommand) -> None:
    with locked(command.directory):
        command.run()
