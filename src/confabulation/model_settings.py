from enum import StrEnum
from typing import Annotated, ClassVar, Final

from pydantic import BaseModel, ConfigDict, Field

OUTPUT_TOKENS_MAX: Final = 65_536
TEMPERATURE_MAX: Final = 2.0


class Device(StrEnum):
    CUDA = "cuda"
    XPU = "xpu"
    MPS = "mps"
    CPU = "cpu"


class Precision(StrEnum):
    BFLOAT16 = "torch.bfloat16"


class ModelSettings(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    model: Annotated[str, Field(min_length=1)]
    temperature: Annotated[float, Field(ge=0.0, le=TEMPERATURE_MAX)]
    api_base: str | None
    max_tokens: Annotated[int, Field(ge=1, le=OUTPUT_TOKENS_MAX)] | None
