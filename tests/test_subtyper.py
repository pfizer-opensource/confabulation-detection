import asyncio
import json
from collections.abc import Callable
from dataclasses import replace

import pytest

from confabulation.dataset import Subtype
from confabulation.replies import (
    REPLY_ATTEMPTS_MAX,
    REPLY_FIELD_CHARS_MAX,
    MalformedReplyError,
    read_prompt,
)
from confabulation.subtyper import (
    ANCHORS_MAX,
    FORMS_MAX,
    PASSAGES_CITED_MAX,
    PROPOSITIONS_MAX,
    SELECTOR_SPANS_MAX,
    Assignment,
    CloseMatch,
    Decomposition,
    Grounding,
    Models,
    Relation,
    SubtypingPrompts,
    Task,
    anchor_passages,
    assignment,
    flagged_spans,
    groundings,
    read_subtyping_prompts,
    typed,
)
from confabulation.typology import PassageNumber, Passages
from tests.fakes import Model, by_kind, last_reason

PROMPTS = SubtypingPrompts(
    decompose="decompose {query}|{response}|{statement}",
    ground="ground {query}|{anchors}|{flagged_content}|{passages}",
    relation="relation {subject}|{predicate}|{object}|{query}|{passages}",
    close_match="close {statement}|{tiles}|{passages}",
    reconsider="reconsider {statement}|{previous_json}|{inconsistency_note}|{tiles}|{passages}",
    repair="repair {parser_error} {broken_json}",
)
TASK = Task(
    question="What does TP53 do?",
    answer="TP53 binds DNA.",
    statement="TP53 binds DNA",
    flagged_spans=(),
    passages=Passages(texts=("BRCA1 repairs breaks.", "TP53 binds DNA in the nucleus.")),
)
NO_CLOSE_MATCH: dict[str, object] = {
    "close_copy": False,
    "entity_substitution": False,
    "broader_substitution": False,
    "broader_substitution_reason": "",
    "source_passage": [],
    "source_entity": "",
    "swapped_entity": "",
    "swapped_slot": "object",
    "explanation": "no single sentence",
}
NO_MATCH = json.dumps(NO_CLOSE_MATCH)
TILE_TWO = "- Passage 2 | 14 characters\n  claim: 'TP53 binds DNA'\n  passage: 'TP53 binds DNA'"
PASSAGE_TWO = "[Passage 2] TP53 binds DNA in the nucleus."
UNDECOMPOSED = json.dumps({"cant_decompose": True, "propositions": [], "reasoning": "a title"})


def close_match(**fields: object) -> str:
    return json.dumps({**NO_CLOSE_MATCH, **fields})


def decomposition(*propositions: dict[str, object]) -> str:
    return json.dumps(
        {"cant_decompose": False, "propositions": list(propositions), "reasoning": "one claim"}
    )


def relation(*, asserted: bool, passages: list[object]) -> str:
    return json.dumps(
        {"asserts_relation": asserted, "passages": passages, "quote": "", "explanation": ""}
    )


def proposition(subject: str, object_: str | None, **extra: object) -> dict[str, object]:
    return {
        "subject": subject,
        "predicate": "binds",
        "object": object_,
        "subject_anchors": [subject],
        "object_anchors": [] if object_ is None else [object_],
        **extra,
    }


def grounding(*anchors: str) -> str:
    return json.dumps(
        [
            {"anchor": anchor, "attested_forms": [], "attested_selectors": [], "reasoning": ""}
            for anchor in anchors
        ]
    )


def assigned(model: Model) -> Assignment:
    return asyncio.run(
        assignment(TASK, PROMPTS, Models(main=model.complete, grounding=model.complete))
    )


def test_the_grounding_prompt_holds_the_shared_rules_in_place_of_their_placeholder() -> None:
    ground = read_prompt("subtyping", "ground.txt")
    rules = read_prompt("subtyping", "grounding-rules.md")
    before, after = ground.split("{shared_rules}")

    assert read_subtyping_prompts().ground == before + rules + after


def test_a_statement_that_cannot_be_decomposed_takes_its_deduction_from_the_close_match() -> None:
    broader = close_match(
        close_copy=True,
        broader_substitution=True,
        source_passage=[2],
        source_entity="DNA",
        swapped_entity="chromatin",
    )
    model = by_kind({"close": [broader], "decompose": [UNDECOMPOSED]})

    assert assigned(model) == Assignment(subtype=Subtype.UNCLEAR, unwarranted_deduction=True)
    assert len(model.asked("close")) == 1


def test_a_statement_decomposed_into_nothing_is_unclear_as_the_study_read_it() -> None:
    nothing = json.dumps({"cant_decompose": False, "propositions": [], "reasoning": "a list item"})
    model = by_kind({"close": [NO_MATCH], "decompose": [nothing]})

    assert assigned(model) == Assignment(subtype=Subtype.UNCLEAR, unwarranted_deduction=False)
    assert len(model.asked("decompose")) == 1


def test_an_entity_found_in_no_passage_is_an_injection() -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("TP53", "BRCA9"))],
            "ground": [grounding("TP53", "BRCA9")],
        }
    )

    assert assigned(model).subtype is Subtype.INJECTION
    assert model.asked("relation") == []


@pytest.mark.parametrize(
    ("asserted", "subtype"),
    [
        pytest.param(True, Subtype.SUPPORTED, id="asserted"),
        pytest.param(False, Subtype.IN_PASSAGE_RECOMBINATION, id="not asserted"),
    ],
)
def test_a_shared_passage_is_checked_for_the_relation(*, asserted: bool, subtype: Subtype) -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("TP53", "DNA"))],
            "ground": [grounding("TP53", "DNA")],
            "relation": [relation(asserted=asserted, passages=[2])],
        }
    )

    assert assigned(model).subtype is subtype
    assert model.asked("relation") == [f"relation TP53|binds|DNA|What does TP53 do?|{PASSAGE_TWO}"]


def test_an_anchor_grounded_once_is_not_grounded_again() -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [
                decomposition(proposition("TP53", "BRCA9"), proposition("TP53", "BRCA1"))
            ],
            "ground": [grounding("TP53", "BRCA9"), grounding("BRCA1")],
        }
    )

    _ = assigned(model)

    assert [prompt.split("|")[1] for prompt in model.asked("ground")] == [
        "- TP53\n- BRCA9",
        "- BRCA1",
    ]


def test_an_anchor_in_both_roles_is_listed_once_per_role() -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("TP53", "TP53"))],
            "ground": [grounding("TP53")],
            "relation": [relation(asserted=True, passages=[2])],
        }
    )

    _ = assigned(model)

    assert model.asked("ground")[0].split("|")[1] == "- TP53\n- TP53"


@pytest.mark.parametrize(
    ("spans", "content"),
    [
        pytest.param((), "None.", id="no span"),
        pytest.param(("binds", "DNA"), "binds\nDNA", id="one span per line"),
    ],
)
def test_the_grounding_prompt_shows_the_flagged_spans(spans: tuple[str, ...], content: str) -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("TP53", "BRCA9"))],
            "ground": [grounding("TP53", "BRCA9")],
        }
    )
    task = replace(TASK, flagged_spans=spans)

    _ = asyncio.run(
        assignment(task, PROMPTS, Models(main=model.complete, grounding=model.complete))
    )

    assert model.asked("ground")[0].split("|")[2] == content


@pytest.mark.parametrize(
    ("span", "pieces"),
    [
        pytest.param("TP53 ==binds DNA==.", ("binds DNA",), id="one tagged piece"),
        pytest.param("== TP53 == binds ==DNA==", ("TP53", "DNA"), id="pieces stripped"),
        pytest.param("TP53 ==  == binds", (), id="an empty piece dropped"),
        pytest.param("==RNA== binds", (), id="a piece outside the statement dropped"),
        pytest.param("", (), id="no tags"),
    ],
)
def test_flagged_spans_are_the_tagged_pieces_found_in_the_statement(
    span: str, pieces: tuple[str, ...]
) -> None:
    assert flagged_spans(span, "TP53 binds DNA.") == pieces


def test_a_proposition_with_a_null_object_shows_it_as_none_as_the_study_wrote_it() -> None:
    nameless = decomposition({**proposition("TP53", "DNA"), "object": None})
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [nameless],
            "ground": [grounding("TP53", "DNA")],
            "relation": [relation(asserted=True, passages=[2])],
        }
    )

    assert assigned(model).subtype is Subtype.SUPPORTED
    assert model.asked("relation") == [f"relation TP53|binds|None|What does TP53 do?|{PASSAGE_TWO}"]


def test_a_self_contradicting_close_match_is_asked_to_reconsider() -> None:
    contradiction = close_match(source_entity="MDM2")
    broader = close_match(
        close_copy=True,
        broader_substitution=True,
        source_passage=[2],
        source_entity="DNA",
        swapped_entity="chromatin",
        swapped_slot="object",
    )
    model = by_kind(
        {
            "close": [contradiction],
            "reconsider": [broader],
            "decompose": [decomposition(proposition("TP53", "BRCA9"))],
            "ground": [grounding("TP53", "BRCA9")],
        }
    )

    assert assigned(model) == Assignment(
        subtype=Subtype.IN_PASSAGE_RECOMBINATION, unwarranted_deduction=True
    )
    note = (
        "source_entity/swapped_entity are populated but both entity_substitution and "
        "broader_substitution are false."
    )
    assert model.asked("reconsider") == [
        f"reconsider TP53 binds DNA|{contradiction}|{note}|{TILE_TWO}|{PASSAGE_TWO}"
    ]


def grounding_of_p53(*extra: str) -> str:
    replies: list[dict[str, object]] = [
        {"anchor": "p53", "attested_forms": ["TP53"], "attested_selectors": [], "reasoning": ""},
        *(
            {"anchor": anchor, "attested_forms": [], "attested_selectors": [], "reasoning": ""}
            for anchor in extra
        ),
    ]
    return json.dumps(replies)


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(grounding_of_p53(), id="an anchor skipped"),
        pytest.param(grounding_of_p53("DNA", "RNA"), id="an anchor added"),
    ],
)
def test_a_grounding_reply_is_used_for_the_anchors_it_has_as_the_study_did(reply: str) -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("p53", "DNA"))],
            "ground": [reply],
            "relation": [relation(asserted=True, passages=[2])],
        }
    )

    assert assigned(model).subtype is Subtype.SUPPORTED
    assert len(model.asked("ground")) == 1


def test_a_grounding_reply_that_is_not_a_list_grounds_each_anchor_by_its_name_alone() -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("p53", "DNA"))],
            "ground": [grounding_of_p53()[1:-1]],
        }
    )

    assert assigned(model).subtype is Subtype.INJECTION
    assert len(model.asked("ground")) == 1


def test_the_last_grounding_of_an_anchor_named_twice_is_used_as_the_study_did() -> None:
    first: dict[str, object] = {
        "anchor": "p53",
        "attested_forms": ["TP53"],
        "attested_selectors": [],
        "reasoning": "",
    }
    last: dict[str, object] = {**first, "attested_forms": []}
    replies = groundings(json.dumps([first, last]))

    assert anchor_passages("p53", replies, TASK.passages) == frozenset()


def test_a_list_of_groundings_that_does_not_parse_is_refused() -> None:
    reply: list[dict[str, object]] = [
        {"anchor": "TP53", "attested_forms": "TP53", "attested_selectors": [], "reasoning": ""}
    ]
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("TP53", "DNA"))],
            "ground": [json.dumps(reply)] * REPLY_ATTEMPTS_MAX,
        }
    )

    with pytest.raises(MalformedReplyError) as refused:
        _ = assigned(model)

    assert (refused.value.reply, last_reason(refused.value)) == (
        json.dumps(reply),
        "not a list of groundings",
    )


def test_a_selector_of_fewer_than_two_spans_is_dropped_as_the_study_did() -> None:
    reply: dict[str, object] = {
        "anchor": "TP53",
        "attested_forms": [],
        "attested_selectors": [["BRCA1"], ["BRCA1", " "]],
        "reasoning": "",
    }
    replies = {"TP53": typed(Grounding, json.dumps(reply))}

    assert anchor_passages("TP53", replies, TASK.passages) == {PassageNumber(2)}


def test_a_close_match_without_a_swap_may_leave_its_slot_empty_as_the_study_read_it() -> None:
    assert typed(CloseMatch, close_match(swapped_slot="")).swapped_slot == ""


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(json.dumps({"cant_decompose": False, "reasoning": ""}), id="no propositions"),
        pytest.param("{}", id="an empty reply"),
        pytest.param(json.dumps({"propositions": None}), id="null propositions"),
        pytest.param(json.dumps({"propositions": [], "note": "x"}), id="an unknown field"),
        pytest.param(
            json.dumps({"cant_decompose": "false", "propositions": [proposition("TP53", "DNA")]}),
            id="a flag as text is true",
        ),
    ],
)
def test_a_decomposition_is_unclear_as_the_study_read_it(reply: str) -> None:
    model = by_kind({"close": [NO_MATCH], "decompose": [reply]})

    assert assigned(model) == Assignment(subtype=Subtype.UNCLEAR, unwarranted_deduction=False)
    assert len(model.asked("decompose")) == 1


def test_a_refused_reply_is_kept_as_the_model_wrote_it() -> None:
    unparsed = {"cant_decompose": False, "propositions": "TP53 binds DNA"}
    fenced = "```json\n" + json.dumps(unparsed) + "\n```"
    model = by_kind({"close": [NO_MATCH], "decompose": [fenced] * REPLY_ATTEMPTS_MAX})

    with pytest.raises(MalformedReplyError) as refused:
        _ = assigned(model)

    assert (refused.value.reply, last_reason(refused.value)) == (fenced, "not a Decomposition")


@pytest.mark.parametrize(
    ("extra", "subtype"),
    [
        pytest.param({"depends_on": 1.0}, Subtype.SUPPORTED, id="a float dependency"),
        pytest.param({"depends_on": False}, Subtype.SUPPORTED, id="a false dependency"),
        pytest.param({"background": "yes"}, Subtype.SUPPORTED, id="background as text"),
        pytest.param({"background": 0}, Subtype.INJECTION, id="background as zero"),
        pytest.param({"note": "x"}, Subtype.INJECTION, id="an unknown field"),
    ],
)
def test_a_proposition_is_eligible_as_the_study_read_its_flags(
    extra: dict[str, object], subtype: Subtype
) -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [
                decomposition(proposition("TP53", "DNA"), proposition("TP53", "BRCA9", **extra))
            ],
            "ground": [grounding("TP53", "DNA"), grounding("BRCA9")],
            "relation": [relation(asserted=True, passages=[2])],
        }
    )

    assert assigned(model).subtype is subtype


def test_a_proposition_missing_its_slots_shows_them_empty_as_the_study_wrote_them() -> None:
    slotless: dict[str, object] = {"subject_anchors": ["TP53"], "object_anchors": ["DNA"]}
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(slotless)],
            "ground": [grounding("TP53", "DNA")],
            "relation": [relation(asserted=True, passages=[2])],
        }
    )

    assert assigned(model).subtype is Subtype.SUPPORTED
    assert model.asked("relation") == [f"relation |||What does TP53 do?|{PASSAGE_TWO}"]


@pytest.mark.parametrize(
    ("reply", "subtype"),
    [
        pytest.param("{}", Subtype.IN_PASSAGE_RECOMBINATION, id="an empty reply"),
        pytest.param(
            json.dumps({"asserts_relation": "yes"}), Subtype.SUPPORTED, id="an assertion as text"
        ),
        pytest.param(
            json.dumps({"asserts_relation": 1, "note": "x"}),
            Subtype.SUPPORTED,
            id="an assertion as a number with an unknown field",
        ),
        pytest.param(
            json.dumps({"asserts_relation": 0}),
            Subtype.IN_PASSAGE_RECOMBINATION,
            id="no assertion as zero",
        ),
    ],
)
def test_a_relation_is_read_with_the_study_default_and_truthiness(
    reply: str, subtype: Subtype
) -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("TP53", "DNA"))],
            "ground": [grounding("TP53", "DNA")],
            "relation": [reply],
        }
    )

    assert assigned(model).subtype is subtype
    assert len(model.asked("relation")) == 1


@pytest.mark.parametrize(
    ("reply", "deduction"),
    [
        pytest.param("{}", False, id="an empty reply is no swap"),
        pytest.param(
            json.dumps(
                {
                    "broader_substitution": "yes",
                    "source_passage": [2],
                    "source_entity": "DNA",
                    "swapped_entity": "chromatin",
                    "note": "x",
                }
            ),
            True,
            id="a broader flag as text with an unknown field",
        ),
        pytest.param(
            json.dumps({"broader_substitution": 0, "close_copy": "no"}),
            False,
            id="flags as zero and text",
        ),
    ],
)
def test_a_close_match_is_read_with_the_study_defaults_and_truthiness(
    reply: str, *, deduction: bool
) -> None:
    model = by_kind({"close": [reply], "decompose": [UNDECOMPOSED]})

    assert assigned(model) == Assignment(subtype=Subtype.UNCLEAR, unwarranted_deduction=deduction)
    assert model.asked("reconsider") == []


def test_a_decomposition_that_does_not_parse_is_refused() -> None:
    reply = {"cant_decompose": False, "propositions": "TP53 binds DNA", "reasoning": ""}
    model = by_kind({"close": [NO_MATCH], "decompose": [json.dumps(reply)] * REPLY_ATTEMPTS_MAX})

    with pytest.raises(MalformedReplyError) as refused:
        _ = assigned(model)

    assert (refused.value.reply, last_reason(refused.value)) == (
        json.dumps(reply),
        "not a Decomposition",
    )


def substitution_from(source_passage: list[object]) -> str:
    return close_match(
        close_copy=True,
        broader_substitution=True,
        source_passage=source_passage,
        source_entity="DNA",
        swapped_entity="chromatin",
        swapped_slot="object",
    )


def test_a_substitution_naming_one_of_its_entities_is_used_without_reconsidering() -> None:
    half = close_match(
        close_copy=True, entity_substitution=True, source_passage=[2], source_entity="DNA"
    )
    model = by_kind(
        {
            "close": [half],
            "decompose": [decomposition(proposition("TP53", "BRCA9"))],
            "ground": [grounding("TP53", "BRCA9")],
        }
    )

    assert assigned(model) == Assignment(subtype=Subtype.INJECTION, unwarranted_deduction=False)
    assert model.asked("reconsider") == []


def test_a_substitution_without_a_close_copy_is_used_without_reconsidering() -> None:
    swap = close_match(
        broader_substitution=True,
        source_passage=[2],
        source_entity="DNA",
        swapped_entity="chromatin",
    )
    model = by_kind(
        {
            "close": [swap],
            "decompose": [decomposition(proposition("TP53", "BRCA9"))],
            "ground": [grounding("TP53", "BRCA9")],
        }
    )

    assert assigned(model) == Assignment(
        subtype=Subtype.IN_PASSAGE_RECOMBINATION, unwarranted_deduction=True
    )
    assert model.asked("reconsider") == []


def test_a_close_match_still_inconsistent_after_reconsidering_is_used_as_written() -> None:
    contradiction = close_match(source_entity="MDM2")
    both = close_match(
        entity_substitution=True,
        broader_substitution=True,
        source_passage=[2],
        source_entity="DNA",
        swapped_entity="chromatin",
    )
    model = by_kind(
        {
            "close": [contradiction],
            "reconsider": [both],
            "decompose": [decomposition(proposition("TP53", "BRCA9"))],
            "ground": [grounding("TP53", "BRCA9")],
        }
    )

    assert assigned(model) == Assignment(
        subtype=Subtype.IN_PASSAGE_RECOMBINATION, unwarranted_deduction=True
    )
    assert len(model.asked("reconsider")) == 1


@pytest.mark.parametrize(
    ("source_passage", "subtype"),
    [
        pytest.param(["2"], Subtype.IN_PASSAGE_RECOMBINATION, id="a number as text"),
        pytest.param([None, 2], Subtype.IN_PASSAGE_RECOMBINATION, id="a null beside a number"),
        pytest.param([1], Subtype.INJECTION, id="a passage not shown"),
        pytest.param([None], Subtype.INJECTION, id="only a null"),
    ],
)
def test_a_close_match_source_passage_is_read_as_the_study_read_it(
    source_passage: list[object], subtype: Subtype
) -> None:
    model = by_kind(
        {
            "close": [substitution_from(source_passage)],
            "decompose": [decomposition(proposition("TP53", "BRCA9"))],
            "ground": [grounding("TP53", "BRCA9")],
        }
    )

    assert assigned(model) == Assignment(subtype=subtype, unwarranted_deduction=True)
    assert len(model.asked("close")) == 1


@pytest.mark.parametrize(
    "passages",
    [
        pytest.param([], id="asserted in no passage"),
        pytest.param([1], id="asserted outside the overlap"),
        pytest.param(None, id="passages null"),
    ],
)
def test_a_relation_is_read_from_its_assertion_alone_as_the_study_read_it(
    passages: list[object] | None,
) -> None:
    reply = json.dumps(
        {"asserts_relation": True, "passages": passages, "quote": "", "explanation": ""}
    )
    model = by_kind(
        {
            "decompose": [decomposition(proposition("TP53", "DNA"))],
            "close": [NO_MATCH],
            "ground": [grounding("TP53", "DNA")],
            "relation": [reply],
        }
    )

    assert assigned(model).subtype is Subtype.SUPPORTED
    assert len(model.asked("relation")) == 1


@pytest.mark.parametrize(
    "depends_on",
    [pytest.param(1, id="on itself"), pytest.param(5, id="past the last proposition")],
)
def test_a_proposition_with_any_dependency_never_governs_as_the_study_read_it(
    depends_on: int,
) -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [
                decomposition(
                    proposition("TP53", "DNA"),
                    proposition("TP53", "BRCA9", depends_on=depends_on),
                )
            ],
            "ground": [grounding("TP53", "DNA"), grounding("BRCA9")],
            "relation": [relation(asserted=True, passages=[2])],
        }
    )

    assert assigned(model).subtype is Subtype.SUPPORTED
    assert len(model.asked("decompose")) == 1


@pytest.mark.parametrize(
    ("anchors", "subtype"),
    [
        pytest.param({"object_anchors": [" ", "BRCA9"]}, Subtype.INJECTION, id="a blank anchor"),
        pytest.param({"object_anchors": None}, Subtype.UNASSIGNED, id="a null anchor list"),
        pytest.param({"object_anchors": [" "]}, Subtype.UNASSIGNED, id="only a blank anchor"),
    ],
)
def test_blank_anchors_and_null_anchor_lists_are_dropped_as_the_study_dropped_them(
    anchors: dict[str, object], subtype: Subtype
) -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("TP53", "BRCA9", **anchors))],
            "ground": [grounding("TP53", "BRCA9")],
        }
    )

    assert assigned(model).subtype is subtype
    assert [prompt.split("|")[1] for prompt in model.asked("ground")] == [
        "- TP53\n- BRCA9" if subtype is Subtype.INJECTION else "- TP53"
    ]


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param("[{}]", id="an empty grounding"),
        pytest.param(
            json.dumps([{"anchor": "p53", "attested_forms": [" "], "attested_selectors": None}]),
            id="a blank form and null selectors",
        ),
        pytest.param(
            json.dumps([{"anchor": "p53", "attested_forms": None, "reasoning": None}]),
            id="null forms",
        ),
        pytest.param(
            json.dumps([{"anchor": "p53", "attested_forms": ["p53"], "resolved": True}]),
            id="an unknown field",
        ),
    ],
)
def test_a_grounding_with_empty_or_null_fields_is_read_as_the_study_read_it(reply: str) -> None:
    model = by_kind(
        {
            "close": [NO_MATCH],
            "decompose": [decomposition(proposition("p53", "DNA"))],
            "ground": [reply],
        }
    )

    assert assigned(model).subtype is Subtype.INJECTION
    assert len(model.asked("ground")) == 1


@pytest.mark.parametrize(
    ("kind", "reply", "reason"),
    [
        pytest.param(
            "close", close_match(swapped_slot=None), "not a CloseMatch", id="a null swapped slot"
        ),
        pytest.param(
            "close", close_match(source_entity=7), "not a CloseMatch", id="an entity as a number"
        ),
        pytest.param(
            "relation",
            json.dumps({"asserts_relation": True, "quote": 5}),
            "not a Relation",
            id="a quote as a number",
        ),
    ],
)
def test_a_reply_field_of_a_type_the_study_could_not_read_is_refused(
    kind: str, reply: str, reason: str
) -> None:
    replies = {
        "decompose": [decomposition(proposition("TP53", "DNA"))],
        "close": [NO_MATCH],
        "ground": [grounding("TP53", "DNA")],
        "relation": [relation(asserted=True, passages=[2])],
    }
    model = by_kind({**replies, kind: [reply] * REPLY_ATTEMPTS_MAX})

    with pytest.raises(MalformedReplyError) as refused:
        _ = assigned(model)

    assert (refused.value.reply, last_reason(refused.value)) == (reply, reason)


def decomposition_of(count: int) -> str:
    return decomposition(*(proposition("TP53", f"gene {index}") for index in range(count)))


def anchors_of(count: int) -> str:
    return decomposition(
        proposition("TP53", "DNA", subject_anchors=[f"a{index}" for index in range(count)])
    )


def forms_of(count: int) -> str:
    forms = [f"f{index}" for index in range(count)]
    return json.dumps(
        {"anchor": "TP53", "attested_forms": forms, "attested_selectors": [], "reasoning": ""}
    )


def selectors_of(count: int) -> str:
    selectors = [["a", f"b{index}"] for index in range(count)]
    return json.dumps(
        {"anchor": "TP53", "attested_forms": [], "attested_selectors": selectors, "reasoning": ""}
    )


def selector_spans_of(count: int) -> str:
    spans = [f"s{index}" for index in range(count)]
    return json.dumps(
        {"anchor": "TP53", "attested_forms": [], "attested_selectors": [spans], "reasoning": ""}
    )


def close_match_of(chars: int) -> str:
    return close_match(explanation="x" * chars)


def relation_of(chars: int) -> str:
    return json.dumps(
        {"asserts_relation": False, "passages": [], "quote": "x" * chars, "explanation": ""}
    )


def cited_passages_of(count: int) -> str:
    return json.dumps(
        {"asserts_relation": False, "passages": [1] * count, "quote": "", "explanation": ""}
    )


@pytest.mark.parametrize(
    ("reply_type", "reply_of", "bound"),
    [
        pytest.param(Decomposition, decomposition_of, PROPOSITIONS_MAX, id="propositions"),
        pytest.param(Decomposition, anchors_of, ANCHORS_MAX, id="anchors"),
        pytest.param(Grounding, forms_of, FORMS_MAX, id="attested forms"),
        pytest.param(Grounding, selectors_of, FORMS_MAX, id="attested selectors"),
        pytest.param(Grounding, selector_spans_of, SELECTOR_SPANS_MAX, id="selector spans"),
        pytest.param(CloseMatch, close_match_of, REPLY_FIELD_CHARS_MAX, id="close match text"),
        pytest.param(Relation, relation_of, REPLY_FIELD_CHARS_MAX, id="relation text"),
        pytest.param(Relation, cited_passages_of, PASSAGES_CITED_MAX, id="cited passages"),
    ],
)
def test_a_reply_holds_up_to_its_bound_and_is_refused_past_it(
    reply_type: type[Decomposition | Grounding | CloseMatch | Relation],
    reply_of: Callable[[int], str],
    bound: int,
) -> None:
    _ = typed(reply_type, reply_of(bound))

    with pytest.raises(MalformedReplyError) as refused:
        _ = typed(reply_type, reply_of(bound + 1))

    assert refused.value.reason == f"not a {reply_type.__name__}"
