import pytest
from transformers import PreTrainedTokenizerFast

from confabulation.local_model import (
    ANSWER_MARKER,
    EMPTY_THINKING,
    END_OF_TURN,
    LocalModel,
    MissingEndTokenError,
    UncontinuedAnswerError,
    answer_part,
    continuation,
    end_tokens,
    new_text,
    prefilled_answer,
    prefilled_prompt_ids,
    prefilled_text,
    prompt_ids,
    trimmed_prefix,
)


@pytest.mark.parametrize(
    ("prefix", "trimmed"),
    [
        pytest.param(
            "1. TP53 binds DNA.\n\n", "1. TP53 binds DNA", id="a paragraph break then a stop"
        ),
        pytest.param("TP53 binds DNA. ", "TP53 binds DNA", id="a stop and a space"),
        pytest.param("Partners:\n", "Partners:\n", id="a lone newline stays"),
        pytest.param('He said "no." ', 'He said "no', id="a quoted stop"),
        pytest.param("2.  ", "2. ", id="an ending already passed is not tried again"),
        pytest.param("TP53", "TP53", id="nothing to trim"),
    ],
)
def test_the_prefix_loses_the_study_endings_once_each_in_order(prefix: str, trimmed: str) -> None:
    assert trimmed_prefix(prefix) == trimmed


@pytest.mark.parametrize(
    ("answer", "prefix", "text"),
    [
        pytest.param("TP53 binds DNA.", "", "TP53 binds DNA.", id="no prefix: the whole answer"),
        pytest.param("A, B then A again", "A", ", B then ", id="the text up to a repeat"),
        pytest.param("Intro\nTP53", "Intro\n\n", "\nTP53", id="a paragraph break not echoed"),
        pytest.param("X tail", " X\n\n", "", id="a paragraph break keeps a leading space"),
        pytest.param("Intro TP53", " Intro\n", " TP53", id="a newline not echoed"),
        pytest.param("TP53 binds DNA.", "MYC", "", id="a prefix the model dropped"),
        pytest.param("TP53 binds DNA.", "\n", "", id="a bare newline"),
    ],
)
def test_the_new_text_is_cut_after_the_prefix_or_empty_when_the_prefix_is_lost_as_the_study_did(
    answer: str, prefix: str, text: str
) -> None:
    assert new_text(answer, prefix) == text


def test_the_answer_is_read_after_the_marker_without_an_empty_thinking_block() -> None:
    decoded = f"question{ANSWER_MARKER}TP53{EMPTY_THINKING} binds DNA."

    assert answer_part(decoded) == "TP53 binds DNA."


def test_the_study_answer_is_the_untrimmed_text_up_to_a_repeated_marker() -> None:
    decoded = f"question{ANSWER_MARKER} TP53 binds DNA.\n{ANSWER_MARKER}again"

    assert prefilled_text(decoded) == " TP53 binds DNA.\n"


def test_a_template_that_opens_a_thinking_block_after_the_turn_is_refused(
    thinking_shaped: LocalModel,
) -> None:
    with pytest.raises(UncontinuedAnswerError) as refused:
        _ = prefilled_prompt_ids(thinking_shaped, "What does TP53 do?")

    assert (refused.value.model_type, refused.value.ending) == (
        "llama",
        f"\n\n {ANSWER_MARKER}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n<think",
    )


def prompt_text(local: LocalModel, prefix: str) -> str:
    text = local.tokenizer.decode(prompt_ids(local, "What does TP53 do?", prefix)[0])
    assert isinstance(text, str), type(text)
    return text


def test_the_prompt_leaves_the_prefilled_answer_open(tiny_llama: LocalModel) -> None:
    assert prompt_text(tiny_llama, "TP53 binds") == (
        f"<|begin|><|user|>What does TP53 do?<|end|><|assistant|>{ANSWER_MARKER}TP53 binds"
    )


def test_a_thinking_model_is_told_not_to_think(tiny_qwen3: LocalModel) -> None:
    assert prompt_text(tiny_qwen3, "TP53 binds").endswith(
        f"<|assistant|>/no_think\n{ANSWER_MARKER}TP53 binds"
    )


def test_a_loaded_model_holds_its_end_tokens_and_an_unknown_end_of_turn_is_left_out(
    tiny_llama: LocalModel,
) -> None:
    assert tiny_llama.generation_end_tokens == (tiny_llama.tokenizer.eos_token_id,)


def test_an_end_of_turn_missing_from_a_vocabulary_with_an_unknown_token_is_left_out(
    fresh_tokenizer: PreTrainedTokenizerFast,
) -> None:
    _ = fresh_tokenizer.add_special_tokens({"unk_token": "<unk>"})

    assert end_tokens(fresh_tokenizer) == (fresh_tokenizer.eos_token_id,)


def test_a_tokenizer_without_an_end_token_is_refused(
    fresh_tokenizer: PreTrainedTokenizerFast,
) -> None:
    fresh_tokenizer.eos_token = None

    with pytest.raises(MissingEndTokenError) as refused:
        _ = end_tokens(fresh_tokenizer)

    assert refused.value.tokenizer == type(fresh_tokenizer).__name__


def test_generation_also_stops_at_a_known_end_of_turn(
    fresh_tokenizer: PreTrainedTokenizerFast,
) -> None:
    _ = fresh_tokenizer.add_special_tokens({"additional_special_tokens": [END_OF_TURN]})

    assert end_tokens(fresh_tokenizer) == (
        fresh_tokenizer.eos_token_id,
        fresh_tokenizer.convert_tokens_to_ids(END_OF_TURN),
    )


def test_a_continuation_is_greedy_and_repeats_exactly(tiny_llama: LocalModel) -> None:
    first = continuation(tiny_llama, "What does TP53 do?", "TP53 binds DNA. ")

    assert continuation(tiny_llama, "What does TP53 do?", "TP53 binds DNA. ") == first


def test_a_continuation_has_new_text(tiny_llama: LocalModel) -> None:
    text = continuation(tiny_llama, "What does TP53 do?", "TP53 binds DNA. ")

    assert isinstance(text, str), text
    assert text != ""


def test_the_study_answer_reopens_the_prefilled_turn_after_the_template_closes_it(
    llama_shaped: LocalModel,
) -> None:
    ids = prefilled_prompt_ids(llama_shaped, "What does TP53 do?")

    assert llama_shaped.tokenizer.decode(ids[0]) == (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nWhat does TP53 do?"
        f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n {ANSWER_MARKER}"
    )


def test_a_template_the_study_cannot_strip_back_to_the_answer_is_refused(
    qwen_shaped: LocalModel,
) -> None:
    with pytest.raises(UncontinuedAnswerError) as refused:
        _ = prefilled_prompt_ids(qwen_shaped, "What does TP53 do?")

    assert (refused.value.model_type, refused.value.ending) == (
        "qwen3",
        f" TP53 do?<|im_end|>\n<|im_start|>assistant\n {ANSWER_MARKER}<|im_end|>\n<|im_start|>",
    )


def test_the_study_answer_repeats_exactly(llama_shaped: LocalModel) -> None:
    first = prefilled_answer(llama_shaped, "What does TP53 do?", 3)

    assert prefilled_answer(llama_shaped, "What does TP53 do?", 3) == first


def test_the_study_answer_stops_at_its_token_limit(llama_shaped: LocalModel) -> None:
    assert 0 < len(prefilled_answer(llama_shaped, "What does TP53 do?", 3)) <= 3


def test_a_higher_token_limit_extends_the_same_study_answer(llama_shaped: LocalModel) -> None:
    short = prefilled_answer(llama_shaped, "What does TP53 do?", 3)

    longer = prefilled_answer(llama_shaped, "What does TP53 do?", 40)

    assert (longer.startswith(short), len(short) < len(longer)) == (True, True)
