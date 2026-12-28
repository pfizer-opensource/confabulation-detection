from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from confabulation.local_model import LocalModel, load_model
from confabulation.model_settings import Device

LAYERS = 2
HEADS = 4
HEAD_WIDTH = 4
HIDDEN = HEADS * HEAD_WIDTH


@dataclass(frozen=True, slots=True, kw_only=True)
class ChatFormat:
    begin: str
    end: str
    markers: tuple[str, ...]
    template: str


PLAIN = ChatFormat(
    begin="<|begin|>",
    end="<|end|>",
    markers=("<|user|>", "<|assistant|>"),
    template=(
        "{{ bos_token }}{% for message in messages %}"
        "{{ '<|' + message['role'] + '|>' + message['content'] }}"
        "{% if not loop.last %}{{ '<|end|>' }}{% endif %}{% endfor %}"
    ),
)
LLAMA_SHAPED = ChatFormat(
    begin="<|begin_of_text|>",
    end="<|eot_id|>",
    markers=("<|start_header_id|>", "<|end_header_id|>"),
    template=(
        "{{ bos_token }}{% for message in messages %}"
        "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
        "{{ message['content'] }}<|eot_id|>{% endfor %}"
        "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n"
        "{% endif %}"
    ),
)
THINKING_SHAPED = ChatFormat(
    begin=LLAMA_SHAPED.begin,
    end=LLAMA_SHAPED.end,
    markers=LLAMA_SHAPED.markers,
    template=(
        "{{ bos_token }}{% for message in messages %}"
        "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
        "{{ message['content'] }}<|eot_id|>{% endfor %}"
        "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n<think>"
        "{% endif %}"
    ),
)
QWEN_SHAPED = ChatFormat(
    begin="<|endoftext|>",
    end="<|im_end|>",
    markers=("<|im_start|>",),
    template=(
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
        "{{ message['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    ),
)


def byte_tokenizer(chat: ChatFormat) -> PreTrainedTokenizerFast:
    vocabulary = {
        character: index
        for index, character in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))
    }
    for token in (chat.begin, *chat.markers, chat.end):
        vocabulary[token] = len(vocabulary)
    tokenizer = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, chat_template=chat.template)
    _ = fast.add_special_tokens(
        {
            "bos_token": chat.begin,
            "eos_token": chat.end,
            "additional_special_tokens": list(chat.markers),
        }
    )
    return fast


def llama(vocabulary: int) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=vocabulary,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS // 2,
        head_dim=HEAD_WIDTH,
    )
    return LlamaForCausalLM(config)


def qwen3(vocabulary: int) -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=vocabulary,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS // 2,
        head_dim=HEAD_WIDTH,
    )
    return Qwen3ForCausalLM(config)


def saved_model(
    directory: Path,
    build: Callable[[int], LlamaForCausalLM | Qwen3ForCausalLM],
    chat: ChatFormat,
) -> Path:
    tokenizer = byte_tokenizer(chat)
    _ = torch.manual_seed(0)
    build(len(tokenizer)).save_pretrained(directory)
    _ = tokenizer.save_pretrained(directory)
    return directory


@pytest.fixture
def fresh_tokenizer() -> PreTrainedTokenizerFast:
    return byte_tokenizer(PLAIN)


@pytest.fixture(scope="session")
def tiny_llama_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return saved_model(tmp_path_factory.mktemp("tiny-llama"), llama, PLAIN)


@pytest.fixture(scope="session")
def tiny_llama(tiny_llama_path: Path) -> LocalModel:
    return load_model(tiny_llama_path, Device.CPU)


@pytest.fixture(scope="session")
def tiny_qwen3(tmp_path_factory: pytest.TempPathFactory) -> LocalModel:
    return load_model(saved_model(tmp_path_factory.mktemp("tiny-qwen3"), qwen3, PLAIN), Device.CPU)


@pytest.fixture(scope="session")
def llama_shaped(tmp_path_factory: pytest.TempPathFactory) -> LocalModel:
    directory = saved_model(tmp_path_factory.mktemp("llama-shaped"), llama, LLAMA_SHAPED)
    return load_model(directory, Device.CPU)


@pytest.fixture(scope="session")
def qwen_shaped(tmp_path_factory: pytest.TempPathFactory) -> LocalModel:
    directory = saved_model(tmp_path_factory.mktemp("qwen-shaped"), qwen3, QWEN_SHAPED)
    return load_model(directory, Device.CPU)


@pytest.fixture(scope="session")
def thinking_shaped(tmp_path_factory: pytest.TempPathFactory) -> LocalModel:
    directory = saved_model(tmp_path_factory.mktemp("thinking-shaped"), llama, THINKING_SHAPED)
    return load_model(directory, Device.CPU)
