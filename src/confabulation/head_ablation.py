from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final

import numpy as np
import torch
from datasets.arrow_dataset import Dataset
from datasets.load import load_dataset
from numpy.typing import NDArray
from torch import nn
from transformers import PreTrainedModel

from confabulation.dataset import SPAN_TAG, Head
from confabulation.local_model import DTYPE, LocalModel, continuation

REFERENCE_TOKENS_MAX: Final = 1_000
REFERENCE_DOCUMENTS: Final = 1_000
REFERENCE_SEED: Final = 42
REFERENCE_FIELD: Final = "text"
ATTENTION_WORDS: Final = ("attn", "attention")
OUTPUT_PROJECTIONS: Final = ("o_proj", "out_proj")
MEANS_DIMENSIONS: Final = 3
MIXED_DIMENSIONS: Final = 3
SPAN_PIECES_MIN: Final = 2

type PreHook = Callable[[nn.Module, tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...] | None]


class Unprefixed(StrEnum):
    NO_TAGGED_SPAN = "no tagged span"
    TAGGED_SPAN_NOT_IN_ANSWER = "tagged span not in answer"
    SPAN_NOT_IN_ANSWER = "span not in answer"
    AT_ANSWER_START = "at answer start"


@dataclass(frozen=True, slots=True, kw_only=True)
class Prefix:
    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class MeanAblation:
    outputs: tuple[nn.Module, ...]
    means: torch.Tensor


def ablation_prefix(answer: str, span: str) -> Prefix | Unprefixed:
    pieces = span.split(SPAN_TAG)
    if len(pieces) < SPAN_PIECES_MIN:
        return Unprefixed.NO_TAGGED_SPAN
    lead, tagged = pieces[0], pieces[1]
    if tagged not in answer:
        return Unprefixed.TAGGED_SPAN_NOT_IN_ANSWER
    start = answer.index(tagged)
    if lead != "":
        whole = span.replace(SPAN_TAG, "")
        if whole not in answer:
            return Unprefixed.SPAN_NOT_IN_ANSWER
        start = answer.index(whole) + len(lead)
    if start == 0:
        return Unprefixed.AT_ANSWER_START
    return Prefix(text=answer[:start])


def reference_sample(dataset: str, data_file: str, cache: Path, *, seed: int) -> list[str]:
    documents = load_dataset(dataset, data_files=data_file, split="train", cache_dir=str(cache))
    assert isinstance(documents, Dataset), type(documents)
    shuffled = documents.shuffle(seed=seed)
    assert isinstance(shuffled, Dataset), type(shuffled)
    if len(shuffled) < REFERENCE_DOCUMENTS:
        raise ShortReferenceError(data_file, len(shuffled))
    chosen = shuffled.select(range(REFERENCE_DOCUMENTS))
    texts: list[str] = []
    for text in chosen[REFERENCE_FIELD]:
        assert isinstance(text, str), f"a reference document is {type(text).__name__}"
        texts.append(text)
    return texts


class ShortReferenceError(Exception):
    def __init__(self, data_file: str, documents: int) -> None:
        super().__init__(
            f"{data_file}: {documents} documents, fewer than the {REFERENCE_DOCUMENTS} means need"
        )
        self.data_file: str = data_file
        self.documents: int = documents


def head_means(local: LocalModel, texts: Sequence[str]) -> torch.Tensor:
    assert 0 < len(texts), "head means need reference text"
    outputs = attention_outputs(local)
    heads = heads_per_layer(local)
    per_text: list[list[torch.Tensor]] = [[] for _ in outputs]

    def recorder(layer: int) -> PreHook:
        def record(_: nn.Module, arguments: tuple[torch.Tensor, ...]) -> None:
            mixed = arguments[0]
            assert len(mixed) == 1, f"a batch of {len(mixed)} texts"
            per_text[layer].append(by_head(mixed[0], heads).mean(dim=0))

        return record

    handles = [
        output.register_forward_pre_hook(recorder(layer)) for layer, output in enumerate(outputs)
    ]
    try:
        with torch.no_grad():
            for text in texts:
                encoded = local.tokenizer(
                    text, return_tensors="pt", max_length=REFERENCE_TOKENS_MAX, truncation=True
                ).to(local.device)
                _ = local.model(**encoded)
    finally:
        for handle in handles:
            handle.remove()
    means = torch.stack([torch.stack(layer_means).mean(dim=0) for layer_means in per_text])
    assert means.shape[:2] == (len(outputs), heads), f"means {tuple(means.shape)}"
    return means


def means_as_rows(means: torch.Tensor) -> NDArray[np.float32]:
    assert means.ndim == MEANS_DIMENSIONS, f"means {tuple(means.shape)}"
    layers, heads, width = means.shape
    flat = means.to(device="cpu", dtype=torch.float32).reshape(layers * heads, width)
    return np.ascontiguousarray(flat.numpy(), dtype=np.float32)


def means_from_rows(
    rows: NDArray[np.float32], layers: int, heads: int, device: torch.device
) -> torch.Tensor:
    assert len(rows) == layers * heads, f"{len(rows)} rows for {layers} layers of {heads} heads"
    flat = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.float32))
    return flat.view(layers, heads, -1).to(dtype=DTYPE, device=device)


def mean_ablation(local: LocalModel, means: torch.Tensor) -> MeanAblation:
    outputs = tuple(attention_outputs(local))
    heads = heads_per_layer(local)
    assert means.ndim == MEANS_DIMENSIONS, f"means {tuple(means.shape)}"
    assert means.shape[:2] == (len(outputs), heads), f"means {tuple(means.shape)}"
    return MeanAblation(outputs=outputs, means=means)


def ablated_continuation(
    local: LocalModel, ablation: MeanAblation, head: Head, prompt: str, prefix: str
) -> str:
    with ablated(ablation, head):
        return continuation(local, prompt, prefix)


@contextmanager
def ablated(ablation: MeanAblation, head: Head) -> Generator[None]:
    layer, index = head
    layers, heads = ablation.means.shape[:2]
    assert 0 <= layer < layers, f"layer {layer} of {layers}"
    assert 0 <= index < heads, f"head {index} of {heads}"
    mean = ablation.means[layer, index]

    def ablate_head(_: nn.Module, arguments: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return (newest_position_replaced(arguments[0], index, mean), *arguments[1:])

    handle = ablation.outputs[layer].register_forward_pre_hook(ablate_head)
    try:
        yield
    finally:
        handle.remove()


def newest_position_replaced(mixed: torch.Tensor, head: int, mean: torch.Tensor) -> torch.Tensor:
    assert mixed.ndim == MIXED_DIMENSIONS, f"mixed {tuple(mixed.shape)}"
    assert mean.ndim == 1, f"mean {tuple(mean.shape)}"
    width = len(mean)
    assert (head + 1) * width <= mixed.shape[-1], (
        f"head {head} of width {width} in {mixed.shape[-1]}"
    )
    replaced = mixed.clone()
    replaced[0, -1, head * width : (head + 1) * width] = mean
    return replaced


def by_head(mixed: torch.Tensor, heads: int) -> torch.Tensor:
    width = mixed.shape[-1]
    assert width % heads == 0, f"{width} features do not split into {heads} heads"
    return mixed.view(-1, heads, width // heads)


def attention_outputs(local: LocalModel) -> list[nn.Module]:
    layers = local.model.get_decoder().layers
    assert isinstance(layers, nn.ModuleList), type(layers)
    return [attention_output(layer) for layer in layers]


def attention_output(layer: nn.Module) -> nn.Module:
    named = list(layer.named_modules())
    for name, module in named:
        parts = name.split(".")
        inside_attention = 1 < len(parts) and any(word in parts[-2] for word in ATTENTION_WORDS)
        if inside_attention and parts[-1] in OUTPUT_PROJECTIONS:
            return module
    raise MissingAttentionOutputError(type(layer).__name__, [name for name, _ in named])


class MissingAttentionOutputError(Exception):
    def __init__(self, layer: str, modules: list[str]) -> None:
        super().__init__(f"{layer} has no attention output projection among {modules}")
        self.layer: str = layer
        self.modules: list[str] = modules


def heads_per_layer(local: LocalModel) -> int:
    decoder = local.model.get_decoder()
    assert isinstance(decoder, PreTrainedModel), type(decoder)
    heads = decoder.config.num_attention_heads
    assert isinstance(heads, int), heads
    return heads


def head_width(local: LocalModel) -> int:
    heads = heads_per_layer(local)
    widths = sorted({input_features(output) for output in attention_outputs(local)})
    if len(widths) != 1:
        raise UnevenAttentionError(widths)
    (features,) = widths
    assert features % heads == 0, f"{features} features do not split into {heads} heads"
    return features // heads


def input_features(output: nn.Module) -> int:
    features = output.in_features
    assert isinstance(features, int), f"{type(output).__name__} has no input width"
    return features


class UnevenAttentionError(Exception):
    def __init__(self, widths: list[int]) -> None:
        needed = "single-head ablation as the study ran it needs one attention output width"
        super().__init__(f"{needed}, and the layers take {widths} features")
        self.widths: list[int] = widths
