from dataclasses import dataclass
from operator import methodcaller
from pathlib import Path
from typing import Final, NotRequired, TypedDict, Unpack

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationMixin, PreTrainedModel
from transformers.tokenization_utils_base import BatchEncoding, PreTrainedTokenizerBase

from confabulation.model_settings import Device

ANSWER_MARKER: Final = "###Answer:\n..."
ANSWER_OPENING: Final = f" {ANSWER_MARKER}"
TEMPLATE_END_PIECES: Final = (
    "<|eot_id|>",
    "<|start_header_id|>",
    "assistant",
    "<|end_header_id|>",
    "\n",
    "<end_of_turn>",
    "<start_of_turn>",
    "model",
    " ",
    "\n\n",
    "</s>",
)
DTYPE: Final = torch.bfloat16
NO_THINKING: Final = "/no_think\n"
EMPTY_THINKING: Final = "\nassistant\n<think>\n\n</think>\n\n"
END_OF_TURN: Final = "<|eot_id|>"
THINKING_MODEL_TYPES: Final = frozenset({"qwen3"})
NEW_TOKENS_MAX: Final = 100
NEW_TOKENS_MIN: Final = 2
DECODED_SHOWN_CHARS: Final = 200
ENDING_SHOWN_CHARS: Final = 80
NO_NEW_TEXT: Final = ""
PREFIX_ENDINGS: Final = (
    "\n\n",
    ".\n",
    ". ",
    "\n.",
    "!",
    "?",
    ".",
    " ",
    '." ',
    '."',
    '!"',
    '?"',
    '!" ',
    '?" ',
    ".  ",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class LocalModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    template_end_tokens: frozenset[int]
    generation_end_tokens: tuple[int, ...]

    @property
    def thinks(self) -> bool:
        return self.model.config.model_type in THINKING_MODEL_TYPES


class NewTokens(TypedDict):
    max_new_tokens: int
    min_new_tokens: NotRequired[int]


def fastest_device() -> Device:
    if torch.cuda.is_available():
        return Device.CUDA
    if torch.xpu.is_available():
        return Device.XPU
    if torch.backends.mps.is_available():
        return Device.MPS
    return Device.CPU


def load_model(path: Path, device: Device) -> LocalModel:
    target = torch.device(device.value)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=DTYPE, local_files_only=True)
    assert isinstance(model, PreTrainedModel), type(model)
    assert isinstance(model, GenerationMixin), f"{type(model).__name__} cannot generate"
    moved = methodcaller("to", target)(model)
    assert moved is model, "the model moved to a copy"
    _ = model.eval()
    _ = model.requires_grad_(requires_grad=False)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    assert isinstance(tokenizer, PreTrainedTokenizerBase), type(tokenizer)
    return LocalModel(
        model=model,
        tokenizer=tokenizer,
        device=target,
        template_end_tokens=frozenset(template_end_tokens(tokenizer)),
        generation_end_tokens=end_tokens(tokenizer),
    )


def template_end_tokens(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    pieces = tokenizer(list(TEMPLATE_END_PIECES))
    assert isinstance(pieces, BatchEncoding), type(pieces)
    listed: object = pieces["input_ids"]
    assert isinstance(listed, list), type(listed)
    return [token for piece in listed for token in token_ids(piece)]


def token_ids(raw: object) -> list[int]:
    assert isinstance(raw, list), type(raw)
    tokens: list[int] = []
    for token in raw:
        assert isinstance(token, int), type(token)
        tokens.append(token)
    return tokens


def prefilled_answer(local: LocalModel, prompt: str, new_tokens_max: int) -> str:
    assert 0 < new_tokens_max, new_tokens_max
    ids = prefilled_prompt_ids(local, prompt)
    return prefilled_text(greedy_decoded(local, ids, max_new_tokens=new_tokens_max))


def greedy_decoded(local: LocalModel, ids: torch.Tensor, **new_tokens: Unpack[NewTokens]) -> str:
    generate = methodcaller(
        "generate",
        ids,
        do_sample=False,
        num_beams=1,
        top_p=None,
        temperature=None,
        pad_token_id=local.tokenizer.eos_token_id,
        eos_token_id=list(local.generation_end_tokens),
        attention_mask=torch.ones_like(ids),
        **new_tokens,
    )
    with torch.no_grad():
        generated: object = generate(local.model)
    assert isinstance(generated, torch.Tensor), type(generated)
    decoded = local.tokenizer.decode(generated[0], skip_special_tokens=True)
    assert isinstance(decoded, str), type(decoded)
    return decoded


def prefilled_text(decoded: str) -> str:
    assert ANSWER_MARKER in decoded, (
        f"the pre-filled {ANSWER_MARKER!r} is missing from {decoded[-DECODED_SHOWN_CHARS:]!r}"
    )
    return text_up_to_repeat(decoded, ANSWER_MARKER)


def text_up_to_repeat(text: str, marker: str) -> str:
    assert marker in text, f"{marker!r} not in {text!r}"
    return text.partition(marker)[2].partition(marker)[0]


def prefilled_prompt_ids(local: LocalModel, prompt: str) -> torch.Tensor:
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": ANSWER_OPENING},
    ]
    encoded = local.tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True
    )
    assert isinstance(encoded, BatchEncoding), type(encoded)
    ids = token_ids(encoded["input_ids"])
    while 0 < len(ids) and ids[-1] in local.template_end_tokens:
        _ = ids.pop()
    shown = local.tokenizer.decode(ids)
    assert isinstance(shown, str), type(shown)
    if not shown.endswith(ANSWER_MARKER):
        raise UncontinuedAnswerError(local.model.config.model_type, shown[-ENDING_SHOWN_CHARS:])
    return torch.tensor([ids], device=local.device)


class UncontinuedAnswerError(Exception):
    def __init__(self, model_type: str, ending: str) -> None:
        reason = f"the template adds {ending!r}, which the study's generation cannot strip"
        super().__init__(
            f"{model_type}: the model would start a new turn after the pre-filled answer: {reason}"
        )
        self.model_type: str = model_type
        self.ending: str = ending


def continuation(local: LocalModel, prompt: str, prefix: str) -> str:
    prefix = trimmed_prefix(prefix)
    ids = prompt_ids(local, prompt, prefix)
    decoded = greedy_decoded(
        local, ids, max_new_tokens=NEW_TOKENS_MAX, min_new_tokens=NEW_TOKENS_MIN
    )
    return new_text(answer_part(decoded), prefix)


def trimmed_prefix(prefix: str) -> str:
    for ending in PREFIX_ENDINGS:
        prefix = prefix.removesuffix(ending)
    return prefix


def prompt_ids(local: LocalModel, prompt: str, prefix: str) -> torch.Tensor:
    opening = NO_THINKING if local.thinks else ""
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": f"{opening}{ANSWER_MARKER}{prefix}"},
    ]
    encoded = local.tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        continue_final_message=True,
        tokenize=True,
        return_dict=True,
    )
    assert isinstance(encoded, BatchEncoding), type(encoded)
    return torch.tensor([token_ids(encoded["input_ids"])], device=local.device)


def end_tokens(tokenizer: PreTrainedTokenizerBase) -> tuple[int, ...]:
    end = tokenizer.eos_token_id
    if not isinstance(end, int):
        raise MissingEndTokenError(type(tokenizer).__name__)
    end_of_turn = tokenizer.get_vocab().get(END_OF_TURN)
    return (end,) if end_of_turn is None else (end, end_of_turn)


class MissingEndTokenError(Exception):
    def __init__(self, tokenizer: str) -> None:
        super().__init__(f"generation with {tokenizer} would never stop early: it has no end token")
        self.tokenizer: str = tokenizer


def answer_part(decoded: str) -> str:
    return prefilled_text(decoded).replace(EMPTY_THINKING, "")


def new_text(answer: str, prefix: str) -> str:
    if prefix == "":
        return answer
    if prefix in answer:
        return text_up_to_repeat(answer, prefix)
    if prefix.endswith("\n\n"):
        return text_after(answer, prefix.removesuffix("\n\n"))
    if prefix.endswith("\n"):
        return text_after(answer, prefix.removesuffix("\n").strip())
    return NO_NEW_TEXT


def text_after(answer: str, prefix: str) -> str:
    if prefix == "" or prefix not in answer:
        return NO_NEW_TEXT
    return text_up_to_repeat(answer, prefix)
