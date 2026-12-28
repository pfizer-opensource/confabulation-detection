import asyncio
import json
from dataclasses import replace

import pytest
from pydantic import JsonValue

from confabulation.dataset import Head, MisinformationType, Outcome
from confabulation.flips import (
    Case,
    FlipPrompts,
    OtherClaim,
    Unjudged,
    changed_continuations,
    changed_heads,
    contested_text,
    flipped_heads,
    introduction_prompt,
    introduction_verdicts,
    read_flip_prompts,
    removal_order,
    removal_prompt,
    removal_verdicts,
)
from confabulation.replies import REPLY_FIELD_CHARS_MAX, MalformedReplyError
from tests.fakes import scripted

PROMPTS = FlipPrompts(
    removal=(
        "removal {query}|{context}|{original_response}|{hallucination_details}|{completions_block}"
    ),
    introduction="introduction {statement}|{query}|{response_prefix}|{context}|{completions}",
    repair="repair {parser_error} {broken_json}",
)
PREFIX = "TP53 is a tumour suppressor. "
CONTESTED = "TP53 binds RNA."
ANSWER = PREFIX + CONTESTED
INTRODUCED_STATEMENTS = {
    "REWORDED_FAITHFUL": "TP53 binds DNA.",
    "REWORDED_UNFAITHFUL": "TP53 binds ==RNA==.",
    "ABSENT": None,
}


def case(
    verdict: Outcome,
    continuations: dict[Head, str],
    *,
    prefix: str = PREFIX,
    answer: str = ANSWER,
    contested: str = f"- {CONTESTED}",
) -> Case:
    return Case(
        question="What does TP53 do?",
        answer=answer,
        passages=("TP53 binds DNA.", "MDM2 degrades TP53."),
        prefix=prefix,
        contested=contested,
        verdict=verdict,
        continuations=continuations,
        claims=(
            OtherClaim(
                statement=CONTESTED,
                span="TP53 binds ==RNA==.",
                reason="the passages say DNA",
                misinformation_type=MisinformationType.MISLEADING_REPRODUCTION,
            ),
            OtherClaim(
                statement="TP53 is a tumour suppressor.",
                span="",
                reason="",
                misinformation_type=None,
            ),
        ),
    )


@pytest.mark.parametrize(
    "span",
    [
        pytest.param("  3. - TP53 binds RNA. ", id="a number then a bullet"),
        pytest.param("12) TP53 binds RNA.", id="a number and a parenthesis"),
    ],
)
def test_the_contested_text_loses_its_list_marker(span: str) -> None:
    assert contested_text(span) == CONTESTED


def test_a_head_changed_the_text_when_the_contested_text_is_not_a_substring() -> None:
    continuations = {(0, 0): f"{CONTESTED} More.", (0, 1): "TP53 binds DNA.", (1, 0): ""}

    assert changed_heads(CONTESTED, continuations) == ((0, 1), (1, 0))


def test_the_changed_heads_are_the_heads_of_the_changed_continuations() -> None:
    continuations = {(2, 0): " TP53 binds  DNA. ", (0, 0): CONTESTED, (1, 3): "TP53 binds DNA."}

    changed = changed_continuations(CONTESTED, continuations)

    assert changed_heads(CONTESTED, continuations) == tuple(
        sorted(head for continuation in changed for head in continuation.heads)
    )


def test_changed_continuations_merge_by_whitespace_keeping_the_first_text_and_head_order() -> None:
    continuations = {(2, 0): " TP53 binds  DNA. ", (0, 0): CONTESTED, (10, 0): "TP53 binds DNA."}

    (found,) = changed_continuations(CONTESTED, continuations)

    assert (found.text, found.normalized, found.heads) == (
        " TP53 binds  DNA. ",
        "TP53 binds DNA.",
        ((2, 0), (10, 0)),
    )


def test_removal_order_strips_the_text_and_sorts_heads_as_text_labels_as_the_study_did() -> None:
    continuations = {(2, 0): " TP53 binds  DNA. ", (10, 0): "TP53 binds DNA.", (3, 1): "MDM2 acts."}

    found = removal_order(changed_continuations(CONTESTED, continuations))

    assert [(continuation.text, continuation.heads) for continuation in found] == [
        ("MDM2 acts.", ((3, 1),)),
        ("TP53 binds  DNA.", ((10, 0), (2, 0))),
    ]


@pytest.mark.parametrize(
    ("unjudged", "flipping"),
    [
        pytest.param(
            Unjudged.NO_CONTESTED_TEXT,
            case(Outcome.UNFAITHFUL, {(0, 0): CONTESTED, (0, 1): "x"}, contested=" 3. - "),
            id="no contested text",
        ),
        pytest.param(
            Unjudged.NO_PREFIX,
            case(Outcome.UNFAITHFUL, {(0, 0): CONTESTED, (0, 1): "x"}, prefix=""),
            id="no prefix",
        ),
        pytest.param(
            Unjudged.ANSWER_LACKS_PREFIX,
            case(Outcome.UNFAITHFUL, {(0, 0): CONTESTED, (0, 1): "x"}, prefix="Other start. "),
            id="answer lacks the prefix",
        ),
        pytest.param(
            Unjudged.NOTHING_AFTER_PREFIX,
            case(Outcome.UNFAITHFUL, {(0, 0): CONTESTED, (0, 1): "x"}, answer=PREFIX),
            id="answer is the prefix",
        ),
        pytest.param(
            Unjudged.NO_CONTINUATION,
            case(Outcome.UNFAITHFUL, {}),
            id="no head continued the prefix",
        ),
        pytest.param(
            Unjudged.EVERY_HEAD_CHANGED,
            case(Outcome.UNFAITHFUL, {(0, 0): "MDM2 acts.", (0, 1): "x"}),
            id="every head changed it",
        ),
    ],
)
def test_a_statement_that_cannot_be_judged_names_why_and_asks_no_judge(
    unjudged: Unjudged, flipping: Case
) -> None:
    judge = scripted([])

    flipped = asyncio.run(flipped_heads(flipping, PROMPTS, judge.complete))

    assert (flipped, judge.prompts) == (unjudged, [])


def test_a_statement_no_head_changed_has_no_flips_and_asks_no_judge() -> None:
    judge = scripted([])

    flipped = asyncio.run(
        flipped_heads(case(Outcome.UNFAITHFUL, {(0, 0): CONTESTED}), PROMPTS, judge.complete)
    )

    assert (flipped, judge.prompts) == ((), [])


def removal(index: int, *, removes: int, introduces: int) -> dict[str, int | str]:
    return {
        "completion_index": index,
        "removes_original_hallucination": removes,
        "introduces_new_unfaithfulness": introduces,
        "is_complete": 1,
        "successful_flip": int(removes == 1 and introduces == 0),
        "reasoning": "r",
    }


def introduction(index: int, outcome: str) -> dict[str, int | str | None]:
    return {
        "completion_index": index,
        "outcome": outcome,
        "equivalent_statement": INTRODUCED_STATEMENTS[outcome],
        "hallucination_type": (
            "information_not_supplied" if outcome == "REWORDED_UNFAITHFUL" else None
        ),
        "reasoning": "r",
    }


def test_removal_flips_remove_the_hallucination_without_a_new_one_in_batches_of_thirty() -> None:
    continuations: dict[Head, str] = {(0, 0): CONTESTED}
    continuations.update({(1, index): f"Text {index:02d}." for index in range(31)})
    first = [
        removal(0, removes=1, introduces=0),
        removal(1, removes=1, introduces=1),
        *(removal(index, removes=0, introduces=0) for index in range(2, 30)),
    ]
    judge = scripted([json.dumps(first), json.dumps([removal(0, removes=1, introduces=0)])])

    flipped = asyncio.run(
        flipped_heads(case(Outcome.UNFAITHFUL, continuations), PROMPTS, judge.complete)
    )

    assert (flipped, len(judge.prompts)) == (((1, 0), (1, 30)), 2)


def test_a_removal_flips_exactly_when_its_reply_says_so_as_the_study_counted_it() -> None:
    continuations: dict[Head, str] = {(0, 0): CONTESTED, (1, 0): "Text A.", (1, 1): "Text B."}
    reply = [
        {**removal(0, removes=1, introduces=0), "successful_flip": 0},
        {**removal(1, removes=1, introduces=1), "successful_flip": 1},
    ]
    judge = scripted([json.dumps(reply)])

    flipped = asyncio.run(
        flipped_heads(case(Outcome.UNFAITHFUL, continuations), PROMPTS, judge.complete)
    )

    assert flipped == ((1, 1),)


def removal_prompt_for(prefix: str) -> str:
    flipping = case(Outcome.UNFAITHFUL, {(4, 2): "MDM2 acts."}, prefix=prefix)
    batch = removal_order(changed_continuations(CONTESTED, flipping.continuations))
    return removal_prompt(flipping, batch, PROMPTS)


def expected_removal_prompt(shown_prefix: str, details: str) -> str:
    return (
        "removal What does TP53 do?|[Chunk 1]: TP53 binds DNA.\n\n[Chunk 2]: MDM2 degrades TP53."
        f"|{ANSWER}|{details}|### Completion 0:\n[Prefix]: ...{shown_prefix}\n"
        "[New content]: MDM2 acts.\n[Head IDs]: ['[(4, 2)]']"
    )


def test_a_removal_prompt_details_the_claims_after_the_prefix_and_each_completions_heads() -> None:
    assert removal_prompt_for(PREFIX) == expected_removal_prompt(PREFIX, removal_details())


def test_a_removal_prompt_shows_the_last_200_prefix_characters() -> None:
    long_prefix = "x" * 250 + PREFIX

    assert removal_prompt_for(long_prefix) == expected_removal_prompt(
        long_prefix[-200:], removal_details()
    )


def test_a_removal_prompt_lists_a_completions_heads_sorted_as_text_labels() -> None:
    flipping = case(Outcome.UNFAITHFUL, {(2, 3): "MDM2 acts.", (10, 7): "MDM2 acts."})
    batch = removal_order(changed_continuations(CONTESTED, flipping.continuations))

    prompt = removal_prompt(flipping, batch, PROMPTS)

    assert prompt.endswith("[Head IDs]: ['[(10, 7)]', '[(2, 3)]']")


def test_a_removal_prompt_leaves_out_the_type_of_a_claim_without_one() -> None:
    untyped = OtherClaim(
        statement=CONTESTED, span="TP53 binds ==RNA==.", reason="r", misinformation_type=None
    )
    flipping = replace(case(Outcome.UNFAITHFUL, {(4, 2): "MDM2 acts."}), claims=(untyped,))
    batch = removal_order(changed_continuations(CONTESTED, flipping.continuations))

    details = (
        "**Hallucination 1:**\n- Unfaithful span (marked with ==tags==): TP53 binds ==RNA==.\n"
        "- Reason: r"
    )
    assert removal_prompt(flipping, batch, PROMPTS) == expected_removal_prompt(PREFIX, details)


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        pytest.param(
            [{**removal(0, removes=1, introduces=0), "completion_index": None}],
            "not a list of removal verdicts",
            id="a null index",
        ),
        pytest.param(
            [removal(1, removes=1, introduces=0)],
            "completion indices [1] for 1 completions",
            id="an index out of range",
        ),
        pytest.param([], "no verdict for completions [0]", id="no verdict"),
    ],
)
def test_a_removal_reply_must_judge_each_completion(reply: JsonValue, reason: str) -> None:
    with pytest.raises(MalformedReplyError) as refused:
        _ = removal_verdicts(json.dumps(reply), 1)

    assert (refused.value.reply, refused.value.reason) == (json.dumps(reply), reason)


def flipped_by(verdict: dict[str, JsonValue]) -> bool:
    (read,) = removal_verdicts(json.dumps([verdict]), 1)
    return read.flipped


@pytest.mark.parametrize(
    ("verdict", "flipped"),
    [
        pytest.param({"successful_flip": 1}, True, id="no index reads as completion 0"),
        pytest.param({"completion_index": 0, "successful_flip": True}, True, id="a true flip"),
        pytest.param({"completion_index": 0, "successful_flip": 1.0}, True, id="a float flip"),
        pytest.param({"completion_index": 0, "successful_flip": "1"}, False, id="a flip as text"),
        pytest.param({"completion_index": 0}, False, id="no flip field"),
        pytest.param(
            {**removal(0, removes=1, introduces=0), "note": "x", "is_complete": "yes"},
            True,
            id="unknown and loose fields ignored",
        ),
    ],
)
def test_a_removal_verdict_is_read_with_the_study_defaults_and_comparison(
    verdict: dict[str, JsonValue], *, flipped: bool
) -> None:
    assert flipped_by(verdict) is flipped


def test_the_last_removal_verdict_for_a_completion_is_used_as_the_study_kept_it() -> None:
    reply = [removal(0, removes=1, introduces=0), removal(0, removes=0, introduces=0)]

    (verdict,) = removal_verdicts(json.dumps(reply), 1)

    assert verdict.flipped is False


@pytest.mark.parametrize(
    ("reply", "introduced"),
    [
        pytest.param([introduction(5, "REWORDED_UNFAITHFUL")], [True, False], id="by position"),
        pytest.param([], [False, False], id="no verdicts read as unknown"),
        pytest.param([{"completion_index": 0}], [False, False], id="no outcome"),
        pytest.param([{"outcome": "REWORDED"}], [False, False], id="an unknown outcome"),
        pytest.param(
            [{"outcome": "REWORDED_UNFAITHFUL", "completion_index": "0", "note": "x"}],
            [True, False],
            id="a loose index and an unknown field",
        ),
    ],
)
def test_an_introduction_reply_is_read_by_position_with_the_study_defaults(
    reply: JsonValue, introduced: list[bool]
) -> None:
    verdicts = introduction_verdicts(json.dumps(reply), 2)

    assert [verdict.introduced for verdict in verdicts] == introduced


def test_an_introduction_reasoning_holds_up_to_its_bound_and_is_refused_past_it() -> None:
    def reply_of(chars: int) -> str:
        return json.dumps([{**introduction(0, "REWORDED_FAITHFUL"), "reasoning": "x" * chars}])

    _ = introduction_verdicts(reply_of(REPLY_FIELD_CHARS_MAX), 1)

    with pytest.raises(MalformedReplyError):
        _ = introduction_verdicts(reply_of(REPLY_FIELD_CHARS_MAX + 1), 1)


def test_introduction_flips_are_continuations_reworded_unfaithfully_by_position() -> None:
    continuations: dict[Head, str] = {
        (0, 0): CONTESTED,
        (0, 1): "TNF-\u03b1 binds RNA.",
        (0, 2): "None.",
        (0, 3): "TP53 binds DNA.",
    }
    reply = [
        introduction(2, "REWORDED_FAITHFUL"),
        introduction(0, "REWORDED_UNFAITHFUL"),
        introduction(1, "ABSENT"),
    ]
    judge = scripted([json.dumps(reply)])

    flipped = asyncio.run(
        flipped_heads(case(Outcome.FAITHFUL, continuations), PROMPTS, judge.complete)
    )

    assert flipped == ((0, 2),)


def test_an_introduction_counts_by_its_outcome_alone_as_the_study_read_it() -> None:
    continuations: dict[Head, str] = {(0, 0): CONTESTED, (0, 1): "TNF-\u03b1 binds RNA."}
    untagged = {
        **introduction(0, "REWORDED_UNFAITHFUL"),
        "equivalent_statement": "TNF-\u03b1 binds RNA.",
        "hallucination_type": "misleading reproduction",
    }
    judge = scripted([json.dumps([untagged])])

    flipped = asyncio.run(
        flipped_heads(case(Outcome.FAITHFUL, continuations), PROMPTS, judge.complete)
    )

    assert flipped == ((0, 1),)


def test_an_introduction_prompt_lists_the_completions_as_json_without_escaping() -> None:
    flipping = case(Outcome.FAITHFUL, {(0, 1): "TNF-\u03b1 binds RNA.", (0, 2): "None."})
    batch = changed_continuations(CONTESTED, flipping.continuations)

    prompt = introduction_prompt(flipping, batch, PROMPTS)

    assert '[{"completion_index": 0, "text": "TNF-\u03b1 binds RNA."}, {' in prompt


def test_an_introduction_reply_with_too_few_verdicts_reads_the_rest_as_unknown() -> None:
    continuations: dict[Head, str] = {(0, 0): CONTESTED, (0, 1): "A.", (0, 2): "B."}
    judge = scripted([json.dumps([introduction(0, "ABSENT")])])

    flipped = asyncio.run(
        flipped_heads(case(Outcome.FAITHFUL, continuations), PROMPTS, judge.complete)
    )

    assert (flipped, len(judge.prompts)) == ((), 1)


def test_a_prefix_holding_a_slot_name_is_not_filled_by_a_later_slot() -> None:
    flipping = case(Outcome.FAITHFUL, {(0, 1): "A."}, prefix="{query} ")
    batch = changed_continuations(CONTESTED, flipping.continuations)

    prompt = introduction_prompt(flipping, batch, PROMPTS)

    assert prompt.startswith("introduction TP53 binds RNA.|What does TP53 do?|{query} |")


def test_the_removal_prompt_sends_the_bytes_its_doubled_brace_template_sent() -> None:
    prompts = read_flip_prompts()
    flipping = case(Outcome.UNFAITHFUL, {(4, 2): "MDM2 {acts}."})
    batch = removal_order(changed_continuations(CONTESTED, flipping.continuations))
    doubled = prompts.removal.replace("{", "{{").replace("}", "}}")
    for name in ("query", "context", "original_response", "hallucination_details"):
        doubled = doubled.replace(f"{{{{{name}}}}}", f"{{{name}}}")
    doubled = doubled.replace("{{completions_block}}", "{completions_block}")

    assert removal_prompt(flipping, batch, prompts) == doubled.format(
        query=flipping.question,
        context="[Chunk 1]: TP53 binds DNA.\n\n[Chunk 2]: MDM2 degrades TP53.",
        original_response=ANSWER,
        hallucination_details=removal_details(),
        completions_block=completion_block(),
    )


def removal_details() -> str:
    return (
        "**Hallucination 1:**\n- Unfaithful span (marked with ==tags==): TP53 binds ==RNA==.\n"
        "- Reason: the passages say DNA\n- Type: misleading reproduction of context"
    )


def completion_block() -> str:
    return (
        f"### Completion 0:\n[Prefix]: ...{PREFIX}\n[New content]: MDM2 {{acts}}.\n"
        "[Head IDs]: ['[(4, 2)]']"
    )


def test_an_introduction_value_holding_a_slot_name_is_sent_as_written() -> None:
    flipping = replace(case(Outcome.FAITHFUL, {(0, 1): "A."}), question="Is {context} cited?")
    batch = changed_continuations(CONTESTED, flipping.continuations)

    prompt = introduction_prompt(flipping, batch, PROMPTS)

    assert prompt.startswith("introduction TP53 binds RNA.|Is {context} cited?|")
