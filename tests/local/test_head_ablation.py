import json
from pathlib import Path

import pytest
import torch

from confabulation.head_ablation import (
    REFERENCE_DOCUMENTS,
    REFERENCE_SEED,
    REFERENCE_TOKENS_MAX,
    MissingAttentionOutputError,
    Prefix,
    ShortReferenceError,
    UnevenAttentionError,
    Unprefixed,
    ablated,
    ablated_continuation,
    ablation_prefix,
    attention_output,
    attention_outputs,
    head_means,
    head_width,
    mean_ablation,
    means_as_rows,
    means_from_rows,
    newest_position_replaced,
    reference_sample,
)
from confabulation.local_model import DTYPE, LocalModel, continuation, load_model
from confabulation.model_settings import Device

ANSWER = "TP53 is a tumour suppressor. It binds DNA at response elements."


@pytest.mark.parametrize(
    ("span", "prefix"),
    [
        pytest.param(
            "==It binds DNA== at response elements.",
            Prefix(text="TP53 is a tumour suppressor. "),
            id="tag at the statement start",
        ),
        pytest.param(
            "It binds ==DNA== at response elements.",
            Prefix(text="TP53 is a tumour suppressor. It binds "),
            id="tag inside the statement",
        ),
        pytest.param("It binds DNA at response elements.", Unprefixed.NO_TAGGED_SPAN, id="no tag"),
        pytest.param(
            "It binds ==RNA==.",
            Unprefixed.TAGGED_SPAN_NOT_IN_ANSWER,
            id="tagged words not in the answer",
        ),
        pytest.param(
            "It cuts ==DNA== at response elements.",
            Unprefixed.SPAN_NOT_IN_ANSWER,
            id="span not in the answer",
        ),
        pytest.param(
            "==TP53== is a tumour suppressor.",
            Unprefixed.AT_ANSWER_START,
            id="nothing before the tag",
        ),
    ],
)
def test_the_prefix_is_the_answer_before_the_first_tagged_words(
    span: str, prefix: Prefix | Unprefixed
) -> None:
    assert ablation_prefix(ANSWER, span) == prefix


def mixed_features() -> torch.Tensor:
    return torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8)


def test_only_the_heads_slice_at_the_newest_position_is_replaced() -> None:
    mean = torch.tensor([-1.0, -2.0])

    replaced = newest_position_replaced(mixed_features(), 2, mean)

    expected = mixed_features()
    expected[0, -1, 4:6] = mean
    assert torch.equal(replaced, expected)


def test_replacing_a_heads_slice_leaves_the_input_unchanged() -> None:
    mixed = mixed_features()

    _ = newest_position_replaced(mixed, 2, torch.tensor([-1.0, -2.0]))

    assert torch.equal(mixed, mixed_features())


def recorded_inputs(local: LocalModel, output: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    seen: list[torch.Tensor] = []

    def record(_: torch.nn.Module, arguments: tuple[torch.Tensor, ...]) -> None:
        seen.append(arguments[0].clone())

    handle = output.register_forward_pre_hook(record)
    try:
        with torch.no_grad():
            _ = local.model(ids)
    finally:
        handle.remove()
    (mixed,) = seen
    return mixed


def test_an_ablated_head_feeds_its_mean_into_the_attention_output(tiny_llama: LocalModel) -> None:
    means = head_means(tiny_llama, ["TP53 binds DNA.", "MYC drives growth."])
    output = attention_outputs(tiny_llama)[1]
    ids = tiny_llama.tokenizer("What does TP53 do?", return_tensors="pt")["input_ids"]

    with ablated(mean_ablation(tiny_llama, means), (1, 3)):
        ablated_input = recorded_inputs(tiny_llama, output, ids)
    plain_input = recorded_inputs(tiny_llama, output, ids)

    expected = plain_input.clone()
    expected[0, -1, 12:16] = means[1, 3]
    assert torch.equal(ablated_input, expected)


def test_some_head_ablation_changes_the_continuation(tiny_llama: LocalModel) -> None:
    means = head_means(tiny_llama, ["TP53 binds DNA."])
    ablation = mean_ablation(tiny_llama, means)
    plain = continuation(tiny_llama, "What does TP53 do?", "TP53 binds ")

    changed = [
        ablated_continuation(
            tiny_llama, ablation, (layer, head), "What does TP53 do?", "TP53 binds "
        )
        for layer in range(2)
        for head in range(4)
    ]

    assert any(text != plain for text in changed)


def test_leaving_an_ablation_restores_the_plain_continuation(tiny_llama: LocalModel) -> None:
    means = head_means(tiny_llama, ["TP53 binds DNA."])
    ablation = mean_ablation(tiny_llama, means)
    plain = continuation(tiny_llama, "What does TP53 do?", "TP53 binds ")

    for layer in range(2):
        for head in range(4):
            _ = ablated_continuation(
                tiny_llama, ablation, (layer, head), "What does TP53 do?", "TP53 binds "
            )

    assert continuation(tiny_llama, "What does TP53 do?", "TP53 binds ") == plain


def test_a_head_mean_averages_its_attention_output_input_over_positions(
    tiny_llama: LocalModel,
) -> None:
    text = "TP53 binds DNA at response elements."
    ids = tiny_llama.tokenizer(text, return_tensors="pt")["input_ids"]

    mixed = recorded_inputs(tiny_llama, attention_outputs(tiny_llama)[0], ids)

    assert torch.equal(head_means(tiny_llama, [text])[0], mixed[0].view(-1, 4, 4).mean(dim=0))


def test_a_head_mean_averages_texts_after_averaging_positions(tiny_llama: LocalModel) -> None:
    first = head_means(tiny_llama, ["TP53 binds DNA at response elements."])
    second = head_means(tiny_llama, ["MYC drives growth."])

    both = head_means(tiny_llama, ["TP53 binds DNA at response elements.", "MYC drives growth."])

    assert torch.equal(both, ((first.float() + second.float()) / 2).to(DTYPE))


def test_head_means_keep_the_model_dtype(tiny_llama: LocalModel) -> None:
    assert head_means(tiny_llama, ["MYC drives growth."]).dtype == DTYPE


def test_reference_text_is_cut_at_the_token_limit(tiny_llama: LocalModel) -> None:
    long = "TP53 " * REFERENCE_TOKENS_MAX

    assert torch.equal(
        head_means(tiny_llama, [long]), head_means(tiny_llama, [long[:REFERENCE_TOKENS_MAX]])
    )


def test_means_survive_a_round_trip_through_their_file_rows(tiny_llama: LocalModel) -> None:
    means = head_means(tiny_llama, ["TP53 binds DNA."])

    rows = means_as_rows(means)

    assert torch.equal(means_from_rows(rows, 2, 4, tiny_llama.device), means)


def test_a_model_whose_layers_differ_in_head_width_is_refused(tiny_llama_path: Path) -> None:
    local = load_model(tiny_llama_path, Device.CPU)
    attention = local.model.get_submodule("model.layers.1.self_attn")
    attention.o_proj = torch.nn.Linear(8, 16, bias=False)

    with pytest.raises(UnevenAttentionError) as refused:
        _ = head_width(local)

    assert refused.value.widths == [8, 16]


def test_a_head_width_is_the_attention_output_width_over_the_head_count(
    tiny_llama: LocalModel,
) -> None:
    assert head_width(tiny_llama) == 4


def test_an_attention_output_is_the_output_projection_inside_attention() -> None:
    projection = torch.nn.Linear(2, 2)
    layer = torch.nn.ModuleDict({"self_attn": torch.nn.ModuleDict({"o_proj": projection})})

    assert attention_output(layer) is projection


def test_an_output_projection_outside_attention_is_not_taken_for_one() -> None:
    layer = torch.nn.ModuleDict({"mlp": torch.nn.ModuleDict({"out_proj": torch.nn.Linear(2, 2)})})

    with pytest.raises(MissingAttentionOutputError) as missing:
        _ = attention_output(layer)

    assert (missing.value.layer, missing.value.modules) == (
        "ModuleDict",
        ["", "mlp", "mlp.out_proj"],
    )


def test_a_layer_without_an_output_projection_is_named_missing() -> None:
    with pytest.raises(MissingAttentionOutputError) as missing:
        _ = attention_output(torch.nn.Sequential(torch.nn.Linear(2, 2)))

    assert (missing.value.layer, missing.value.modules) == ("Sequential", ["", "0"])


DOCUMENTS = [f"document {number}" for number in range(REFERENCE_DOCUMENTS + 3)]


def reference_source(directory: Path) -> Path:
    source = directory / "source"
    source.mkdir()
    lines = "".join(f"{json.dumps({'text': text})}\n" for text in DOCUMENTS)
    _ = (source / "docs.jsonl").write_text(lines, encoding="utf-8")
    return source


def test_the_reference_sample_holds_the_document_limit_of_distinct_documents(
    tmp_path: Path,
) -> None:
    source = reference_source(tmp_path)

    sample = reference_sample(str(source), "docs.jsonl", tmp_path / "cache", seed=REFERENCE_SEED)

    assert len(set(sample)) == REFERENCE_DOCUMENTS


def test_the_same_seed_draws_the_same_reference_sample(tmp_path: Path) -> None:
    source, cache = reference_source(tmp_path), tmp_path / "cache"

    first = reference_sample(str(source), "docs.jsonl", cache, seed=REFERENCE_SEED)

    assert reference_sample(str(source), "docs.jsonl", cache, seed=REFERENCE_SEED) == first


def test_the_reference_sample_is_shuffled_out_of_file_order(tmp_path: Path) -> None:
    source = reference_source(tmp_path)

    sample = reference_sample(str(source), "docs.jsonl", tmp_path / "cache", seed=REFERENCE_SEED)

    assert sample != DOCUMENTS[:REFERENCE_DOCUMENTS]


def test_another_seed_draws_another_reference_sample(tmp_path: Path) -> None:
    source, cache = reference_source(tmp_path), tmp_path / "cache"

    first = reference_sample(str(source), "docs.jsonl", cache, seed=REFERENCE_SEED)

    assert reference_sample(str(source), "docs.jsonl", cache, seed=REFERENCE_SEED + 1) != first


def test_the_reference_documents_are_cached_in_the_given_directory(tmp_path: Path) -> None:
    source, cache = reference_source(tmp_path), tmp_path / "cache"

    _ = reference_sample(str(source), "docs.jsonl", cache, seed=REFERENCE_SEED)

    assert any(cache.iterdir())


def test_a_reference_file_short_of_the_document_limit_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _ = (source / "docs.jsonl").write_text('{"text": "document 0"}\n', encoding="utf-8")

    with pytest.raises(ShortReferenceError) as refused:
        _ = reference_sample(str(source), "docs.jsonl", tmp_path / "cache", seed=REFERENCE_SEED)

    assert (refused.value.data_file, refused.value.documents) == ("docs.jsonl", 1)
