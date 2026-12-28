import asyncio
import json
import logging
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from confabulation.dataset import (
    MalformedJsonFileError,
    Subtype,
    SubtypeReference,
    TaskId,
    read_json_lines,
    sha256_hex,
)
from confabulation.journal import SPEC_SUFFIX, SpecMismatchError, StageSpec, SynthesizeSettings
from confabulation.main import execute, parsed_command
from confabulation.synthetic_cases import (
    PASSAGE_COUNTS,
    PER_SUBTYPE,
    REFERENCE_FILE,
    SYNTHETIC_CASES_MAX,
    Curated,
    CuratedCrossPassage,
    CuratedSubstitution,
    Engine,
    GoldAnnotation,
    GoldResponse,
    GoldTask,
    MissingPassageTextError,
    PlantedCase,
    PlantedCloseMatch,
    PlantedCondition,
    Roles,
    ScarceSubtypeError,
    ShortDistractorPoolError,
    Skip,
    SyntheticCase,
    TermRelation,
    Triple,
    UnknownTaskError,
    anchors,
    cross_passage,
    distractor_pool,
    gold_annotations,
    replacement,
    substitution,
    synthetic_cases,
    text_outside_angle_brackets,
)
from confabulation.typology import PassageNumber, Role, Slot, Status

FILLERS = [
    *(
        f"Filler passage number {index} describes unrelated tissue biology at length."
        for index in range(4)
    ),
    "Photosynthesis captures light energy in plant chloroplasts during the day.",
]
TASK: dict[str, object] = {
    "task_id": "gold-1",
    "query": "What does TP53 do?",
    "statement": "TP53 binds MDM2.",
    "flagged_spans": ["MDM2"],
    "rag_response": "TP53 binds MDM2.",
    "context_chunks": [
        {"chunk_id": 1, "text": "TP53 <i>binds</i> DNA in nuclei of dividing cells."},
        {"chunk_id": 2, "text": "MDM2 degrades proteins through ubiquitination."},
        *({"chunk_id": 3 + index, "text": text} for index, text in enumerate(FILLERS)),
    ],
}
TASKS = [GoldTask.model_validate(TASK)]
TASK_FILE: dict[str, object] = {
    "study_id": "a-study",
    "package_type": "subtype_review",
    "reviewer_id": "annotator",
    "assignment_sha256": "0" * 64,
    "instructions": {"task_origin": "a claim from an answer"},
}
RESPONSE_FILE: dict[str, object] = {
    "study_id": "a-study",
    "reviewer_id": "annotator",
    "package_type": "subtype_review",
    "assignment_sha256": "0" * 64,
    "exported_at_utc": "2026-01-02T00:00:00Z",
    "interface": {"name": "review-form", "version": "1.0"},
    "drafts": [],
}
COMPONENTS: dict[str, dict[str, object]] = {
    "subject": {"status": "present", "passages": [1]},
    "predicate": {"status": "any", "passages": []},
    "object": {"status": "present", "passages": [2]},
}
RESPONSE: dict[str, object] = {
    "task_id": "gold-1",
    "cant_decompose": False,
    "faithfulness": "unfaithful",
    "relevant": None,
    "faithful_evidence_scope": None,
    "faithful_passages": [],
    "proposition": {"subject": "TP53", "predicate": "binds", "object": "MDM2"},
    "components": COMPONENTS,
    "subtype": "cross_passage_assembly",
    "manuscript_type": "MR",
    "mr_locus": "cross_passage",
    "reviewer_disagrees": False,
    "rebuttal": "",
    "confidence": "high",
    "rationale": "MDM2 is in another passage.",
    "reviewer_time_seconds": 5,
    "completed_at_utc": "2026-01-01T00:00:00Z",
    "close_match": None,
}
RESPONSES = [GoldResponse.model_validate(RESPONSE)]
SUBSTITUTION = CuratedSubstitution(
    query="What does BRCA2 do?",
    swapped_term="BRCA2",
    source_term="BRCA1",
    object="homologous recombination",
    predicate="drives",
    slot=Slot.SUBJECT,
    relation=TermRelation.SIBLING_PARALOG,
    context="BRCA1 drives homologous recombination in breast tissue.",
    potentially_unwarranted_deduction=False,
    provenance="a judge reason",
)
CROSS_PASSAGE = CuratedCrossPassage(
    query="What does AKT1 do?",
    swapped_term="AKT1",
    source_term="AKT2",
    object="glucose uptake",
    predicate="drives",
    slot=Slot.SUBJECT,
    relation=TermRelation.SIBLING_PARALOG,
    subject_context="AKT1 is a serine kinase studied widely.",
    object_context="Insulin signalling raises glucose uptake in muscle.",
    potentially_unwarranted_deduction=False,
    provenance="a judge reason",
)
CURATED_JSON: dict[str, object] = {
    "_doc": {"purpose": "a test"},
    "substitutions": [SUBSTITUTION.model_dump(mode="json")],
    "injection_relations": [
        {
            "query": "What does KRAS do?",
            "subject": "KRAS",
            "predicate": "causes",
            "introduced_object": "photosynthesis",
            "note": "an organelle process",
            "provenance": "a judge reason",
        }
    ],
    "in_passage_relations": [
        {
            "query": "What does EGFR do?",
            "swapped_term": "EGFR",
            "source_term": "ERBB2",
            "object": "proliferation",
            "predicate": "drives",
            "slot": "subject",
            "relation": "sibling_paralog",
            "context": "ERBB2 and EGFR both appear near proliferation markers.",
            "potentially_unwarranted_deduction": False,
            "provenance": "a judge reason",
        }
    ],
    "cross_passage_relations": [],
}
CURATED = Curated.model_validate(CURATED_JSON)
POOL = distractor_pool(TASKS)
(ANNOTATION,) = gold_annotations(TASKS, RESPONSES)


def test_markup_is_stripped_keeping_its_text_and_whitespace_collapsed() -> None:
    text = "TP53 <i>binds</i>\n DNA <sup>2</sup>"

    assert text_outside_angle_brackets(text) == "TP53 binds DNA 2"


def test_text_after_an_unclosed_angle_bracket_is_dropped() -> None:
    assert text_outside_angle_brackets("K < 5 and more") == "K"


def test_anchors_are_long_words_and_gene_like_symbols() -> None:
    assert anchors("TP53 binds the cellular apoptosis (BCL2)") == {"tp53", "apoptosis", "bcl2"}


def test_the_same_seed_gives_the_same_cases() -> None:
    first = synthetic_cases(TASKS, RESPONSES, CURATED, rng=random.Random(7), per_subtype=4)

    assert synthetic_cases(TASKS, RESPONSES, CURATED, rng=random.Random(7), per_subtype=4) == first


def test_cases_are_numbered_in_their_final_order() -> None:
    cases = synthetic_cases(TASKS, RESPONSES, CURATED, rng=random.Random(7), per_subtype=4)

    assert [case.task_id for case in cases] == [f"{n:04d}" for n in range(1, len(cases) + 1)]


def test_each_focus_subtype_gets_the_cases_asked_for() -> None:
    cases = synthetic_cases(TASKS, RESPONSES, CURATED, rng=random.Random(7), per_subtype=4)

    assert Counter(case.planted.subtype for case in cases) == {
        Subtype.INJECTION: 4,
        Subtype.IN_PASSAGE_RECOMBINATION: 4,
        Subtype.CROSS_PASSAGE_RECOMBINATION: 4,
    }


def test_a_focus_subtype_with_fewer_cases_than_asked_for_is_refused() -> None:
    with pytest.raises(ScarceSubtypeError) as refused:
        _ = synthetic_cases(TASKS, RESPONSES, CURATED, rng=random.Random(7), per_subtype=5)

    assert (refused.value.needed, refused.value.available) == (5, 4)


def test_an_injected_object_is_absent_from_every_passage() -> None:
    cases = synthetic_cases(TASKS, RESPONSES, CURATED, rng=random.Random(7), per_subtype=4)

    injected = [
        case.planted
        for case in cases
        if case.planted.origin.condition is PlantedCondition.INTRODUCED_OBJECT
    ]
    assert 0 < len(injected)
    for case in injected:
        assert case.roles.object.status is Status.ABSENT
        assert all("photosynthesis" not in passage.lower() for passage in case.layout.passages)


def test_seed_seven_lays_out_these_engines_and_passage_counts() -> None:
    cases = synthetic_cases(TASKS, RESPONSES, CURATED, rng=random.Random(7), per_subtype=4)

    assert [(case.planted.origin.engine, len(case.planted.layout.passages)) for case in cases] == [
        (Engine.IN_PASSAGE, 10),
        (Engine.INJECTION, 5),
        (Engine.IN_PASSAGE, 5),
        (Engine.IN_PASSAGE, 40),
        (Engine.INJECTION, 10),
        (Engine.SUBSTITUTION_CROSS, 40),
        (Engine.SUBSTITUTION_CROSS, 10),
        (Engine.SUBSTITUTION_CROSS, 5),
        (Engine.IN_PASSAGE, 20),
        (Engine.INJECTION, 20),
        (Engine.INJECTION, 40),
        (Engine.REPLACEMENT, 20),
    ]


def test_a_cross_passage_relation_puts_subject_and_object_in_two_drawn_passages() -> None:
    subject_number, object_number = random.Random(3).sample(range(1, 6), 2)

    case = cross_passage(CROSS_PASSAGE, 5, random.Random(3), POOL)

    assert isinstance(case, PlantedCase)
    assert case.roles == Roles(
        subject=Role(status=Status.PRESENT, passages=(PassageNumber(subject_number),)),
        predicate=Role(status=Status.PRESENT, passages=(PassageNumber(subject_number),)),
        object=Role(status=Status.PRESENT, passages=(PassageNumber(object_number),)),
    )
    assert (
        case.layout.passages[subject_number - 1],
        case.layout.passages[object_number - 1],
    ) == (CROSS_PASSAGE.subject_context, CROSS_PASSAGE.object_context)


def test_a_cross_passage_relation_plants_its_source_term_at_the_object_passage() -> None:
    _, object_number = random.Random(3).sample(range(1, 6), 2)

    case = cross_passage(CROSS_PASSAGE, 5, random.Random(3), POOL)

    assert isinstance(case, PlantedCase)
    assert case.layout.close_match == PlantedCloseMatch(
        source_term="AKT2",
        swapped_term="AKT1",
        slot=Slot.SUBJECT,
        unwarranted_deduction=False,
        passages=(object_number,),
    )


def test_a_cross_passage_relation_without_a_source_term_plants_no_close_match() -> None:
    sourceless = CROSS_PASSAGE.model_copy(update={"source_term": None})

    case = cross_passage(sourceless, 5, random.Random(3), POOL)

    assert isinstance(case, PlantedCase)
    assert case.layout.close_match is None


@pytest.mark.parametrize(
    ("relation", "count", "reason"),
    [
        pytest.param(CROSS_PASSAGE, 1, Skip.TOO_FEW_PASSAGES, id="one passage"),
        pytest.param(
            CROSS_PASSAGE.model_copy(update={"swapped_term": "AKT3"}),
            5,
            Skip.SWAPPED_NOT_IN_SUBJECT_CONTEXT,
            id="swapped term not in the subject context",
        ),
        pytest.param(
            CROSS_PASSAGE.model_copy(update={"object": "muscle growth"}),
            5,
            Skip.OBJECT_NOT_IN_OBJECT_CONTEXT,
            id="object not in the object context",
        ),
        pytest.param(
            CROSS_PASSAGE.model_copy(
                update={"object": "studied", "object_context": "Glucose uptake is studied."}
            ),
            5,
            Skip.OBJECT_IN_SUBJECT_CONTEXT,
            id="object in the subject context",
        ),
        pytest.param(
            CROSS_PASSAGE.model_copy(update={"object_context": "AKT1 raises glucose uptake."}),
            5,
            Skip.SWAPPED_IN_OBJECT_CONTEXT,
            id="swapped term in the object context",
        ),
    ],
)
def test_a_cross_passage_relation_that_cannot_be_laid_out_is_skipped_with_its_reason(
    relation: CuratedCrossPassage, count: int, reason: Skip
) -> None:
    assert cross_passage(relation, count, random.Random(3), POOL) is reason


@pytest.mark.parametrize(
    ("relation", "count", "reason"),
    [
        pytest.param(SUBSTITUTION, 1, Skip.TOO_FEW_PASSAGES, id="one passage"),
        pytest.param(
            SUBSTITUTION.model_copy(update={"potentially_unwarranted_deduction": True}),
            5,
            Skip.UNWARRANTED_DEDUCTION,
            id="an unwarranted deduction",
        ),
        pytest.param(
            SUBSTITUTION.model_copy(update={"source_term": "BRCA3 (a paralog)"}),
            5,
            Skip.SOURCE_NOT_IN_CONTEXT,
            id="source term not in the context",
        ),
        pytest.param(
            SUBSTITUTION.model_copy(update={"object": "mismatch repair"}),
            5,
            Skip.OBJECT_NOT_IN_CONTEXT,
            id="object not in the context",
        ),
        pytest.param(
            SUBSTITUTION.model_copy(update={"swapped_term": "breast"}),
            5,
            Skip.SWAPPED_IN_CONTEXT,
            id="swapped term already in the context",
        ),
    ],
)
def test_a_substitution_that_cannot_be_laid_out_is_skipped_with_its_reason(
    relation: CuratedSubstitution, count: int, reason: Skip
) -> None:
    assert substitution(relation, count, random.Random(3), POOL) is reason


def test_a_source_term_is_matched_without_its_parenthesized_gloss() -> None:
    glossed = SUBSTITUTION.model_copy(update={"source_term": "BRCA1 (breast cancer 1)"})

    assert isinstance(substitution(glossed, 5, random.Random(3), POOL), PlantedCase)


@pytest.mark.parametrize(
    ("annotation", "count", "reason"),
    [
        pytest.param(
            replace(ANNOTATION, triple=Triple(subject="53", predicate="binds", object="MDM2")),
            5,
            Skip.MALFORMED_TRIPLE,
            id="a part without a letter",
        ),
        pytest.param(ANNOTATION, 1, Skip.TOO_FEW_PASSAGES, id="more cited passages than passages"),
        pytest.param(
            replace(ANNOTATION, subtype=Subtype.INJECTION),
            5,
            Skip.SUBTYPE_CHANGED,
            id="a gold subtype the layout breaks",
        ),
    ],
)
def test_a_gold_annotation_that_cannot_be_replaced_is_skipped_with_its_reason(
    annotation: GoldAnnotation, count: int, reason: Skip
) -> None:
    assert replacement(annotation, count, random.Random(3), POOL) is reason


def test_every_skipped_layout_is_counted_and_logged_by_its_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unplaceable = (
        CROSS_PASSAGE.model_copy(update={"swapped_term": "AKT3"}),
        CROSS_PASSAGE.model_copy(update={"object": "muscle growth"}),
    )
    curated = CURATED.model_copy(update={"cross_passage_relations": unplaceable})

    with caplog.at_level(logging.INFO, logger="confabulation.synthetic_cases"):
        _ = synthetic_cases(TASKS, RESPONSES, curated, rng=random.Random(7), per_subtype=4)

    assert caplog.messages == [
        "skipped 4 layouts: the swapped term is not in the subject context",
        "skipped 4 layouts: the object is not in the object context",
    ]


def test_only_the_first_response_for_a_task_is_kept_and_the_repeats_are_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    later = GoldResponse.model_validate({**RESPONSE, "subtype": "injection"})

    (annotation,) = gold_annotations(TASKS, [*RESPONSES, later, later])

    assert annotation.subtype is Subtype.CROSS_PASSAGE_RECOMBINATION
    assert caplog.messages == ["kept the first gold response per task and dropped 2 repeats"]


@pytest.mark.parametrize(
    ("response", "locations"),
    [
        pytest.param(
            {**RESPONSE, "components": {"subject": COMPONENTS["subject"]}},
            [("components", "predicate"), ("components", "object")],
            id="missing components",
        ),
        pytest.param(
            {**RESPONSE, "proposition": {"subject": "TP53", "predicate": "binds"}},
            [("proposition", "object")],
            id="a missing proposition part",
        ),
        pytest.param({**RESPONSE, "notes": "x"}, [("notes",)], id="an unknown field"),
        pytest.param(
            {key: value for key, value in RESPONSE.items() if key != "close_match"},
            [("close_match",)],
            id="no close match field",
        ),
    ],
)
def test_a_gold_response_not_in_the_gold_format_is_refused(
    response: dict[str, object], locations: list[tuple[str, ...]]
) -> None:
    with pytest.raises(ValidationError) as refused:
        _ = GoldResponse.model_validate(response)

    assert [error["loc"] for error in refused.value.errors()] == locations


def test_a_gold_chunk_without_text_is_refused() -> None:
    chunkless = {**TASK, "context_chunks": [{"chunk_id": 1}]}

    with pytest.raises(ValidationError) as refused:
        _ = GoldTask.model_validate(chunkless)

    assert [error["loc"] for error in refused.value.errors()] == [("context_chunks", 0, "text")]


def test_a_gold_response_citing_a_passage_with_no_text_is_refused() -> None:
    components = {**COMPONENTS, "object": {"status": "present", "passages": [2, 99]}}
    citing = GoldResponse.model_validate({**RESPONSE, "components": components})

    with pytest.raises(MissingPassageTextError) as refused:
        _ = gold_annotations(TASKS, [citing])

    assert (refused.value.task_id, refused.value.passages) == ("gold-1", [99])


def test_a_case_reference_holds_its_id_subtype_and_planted_deduction() -> None:
    planted = substitution(
        SUBSTITUTION.model_copy(update={"source_term": "BRCA1"}), 5, random.Random(3), POOL
    )
    assert isinstance(planted, PlantedCase)
    assert planted.layout.close_match is not None
    deduced = replace(
        planted,
        layout=replace(
            planted.layout,
            close_match=replace(planted.layout.close_match, unwarranted_deduction=True),
        ),
    )

    reference = SyntheticCase(task_id=TaskId("0007"), planted=deduced).reference()

    assert reference == SubtypeReference(
        task=TaskId("0007"),
        subtype=Subtype.CROSS_PASSAGE_RECOMBINATION,
        unwarranted_deduction=True,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("subtype", "cross_passage_recombination", id="a subtype by its study name"),
        pytest.param("subtype", 3, id="a subtype not text"),
        pytest.param("faithfulness", "partly faithful", id="an unknown faithfulness"),
    ],
)
def test_a_gold_response_with_an_unknown_label_is_refused(field: str, value: object) -> None:
    with pytest.raises(ValidationError) as refused:
        _ = GoldResponse.model_validate({**RESPONSE, field: value})

    assert [error["loc"] for error in refused.value.errors()] == [(field,)]


def test_a_layout_with_no_distractor_for_its_free_slots_is_refused() -> None:
    with pytest.raises(ShortDistractorPoolError) as refused:
        _ = substitution(SUBSTITUTION, 5, random.Random(3), [])

    assert (refused.value.needed, refused.value.available) == (3, 0)


def test_a_gold_response_for_an_unknown_task_is_refused() -> None:
    stray = GoldResponse.model_validate({**RESPONSE, "task_id": "gold-9"})

    with pytest.raises(UnknownTaskError) as refused:
        _ = gold_annotations(TASKS, [stray])

    assert refused.value.task_id == "gold-9"


def study_sized_curated() -> dict[str, object]:
    relations = range(PER_SUBTYPE // len(PASSAGE_COUNTS))
    return {
        **CURATED_JSON,
        "substitutions": [
            {
                **SUBSTITUTION.model_dump(mode="json"),
                "swapped_term": f"SWAP{index}X",
                "source_term": f"SOURCE{index}Y",
                "object": f"objectword{index}",
                "context": f"SOURCE{index}Y drives objectword{index} in tissue.",
            }
            for index in relations
        ],
        "injection_relations": [
            {
                "query": f"What does INJECT{index}Z do?",
                "subject": f"INJECT{index}Z",
                "predicate": "causes",
                "introduced_object": f"introduced{index}",
                "note": "a note",
                "provenance": "a judge reason",
            }
            for index in relations
        ],
        "in_passage_relations": [
            {
                **SUBSTITUTION.model_dump(mode="json"),
                "swapped_term": f"INSIDE{index}A",
                "source_term": f"BESIDE{index}B",
                "object": f"objectpart{index}",
                "context": f"BESIDE{index}B and INSIDE{index}A both act on objectpart{index}.",
            }
            for index in relations
        ],
    }


def synthesis_arguments(tmp_path: Path, *, seed: int) -> list[str]:
    gold_tasks, gold_responses, curated = (
        tmp_path / "tasks.json",
        tmp_path / "responses.json",
        tmp_path / "curated.json",
    )
    _ = gold_tasks.write_text(json.dumps({**TASK_FILE, "tasks": [TASK]}), encoding="utf-8")
    _ = gold_responses.write_text(
        json.dumps({**RESPONSE_FILE, "responses": [RESPONSE]}), encoding="utf-8"
    )
    _ = curated.write_text(json.dumps(study_sized_curated()), encoding="utf-8")
    return [
        "synthesize",
        str(tmp_path),
        *("--gold-tasks", str(gold_tasks), "--gold-responses", str(gold_responses)),
        *("--curated", str(curated), "--seed", str(seed)),
    ]


def synthesize(arguments: list[str]) -> None:
    asyncio.run(execute(parsed_command(arguments)))


def test_the_synthesize_stage_writes_the_references_of_the_seeded_cases(tmp_path: Path) -> None:
    synthesize(synthesis_arguments(tmp_path, seed=7))

    cases = synthetic_cases(
        TASKS,
        RESPONSES,
        Curated.model_validate(study_sized_curated()),
        rng=random.Random(7),
        per_subtype=PER_SUBTYPE,
    )
    written = read_json_lines(
        tmp_path / REFERENCE_FILE, SubtypeReference, lines_max=SYNTHETIC_CASES_MAX
    )
    assert written == tuple(case.reference() for case in cases)
    assert [reference.task for reference in written][:2] == ["0001", "0002"]


def test_a_malformed_synthesis_input_is_refused_with_its_path(tmp_path: Path) -> None:
    arguments = synthesis_arguments(tmp_path, seed=7)
    _ = (tmp_path / "curated.json").write_text("{}", encoding="utf-8")

    with pytest.raises(MalformedJsonFileError) as refusal:
        synthesize(arguments)

    assert refusal.value.path == tmp_path / "curated.json"


def test_the_synthesize_stage_records_its_seed_and_input_hashes(tmp_path: Path) -> None:
    synthesize(synthesis_arguments(tmp_path, seed=7))

    spec = StageSpec.model_validate_json((tmp_path / f"synthesize{SPEC_SUFFIX}").read_bytes())
    assert (spec.settings, spec.inputs) == (
        SynthesizeSettings(seed=7),
        {
            name: sha256_hex((tmp_path / f"{file}.json").read_bytes())
            for name, file in (
                ("gold_tasks", "tasks"),
                ("gold_responses", "responses"),
                ("curated", "curated"),
            )
        },
    )


def test_a_synthesis_rerun_with_another_curated_file_is_refused(tmp_path: Path) -> None:
    arguments = synthesis_arguments(tmp_path, seed=7)
    synthesize(arguments)
    _ = (tmp_path / "curated.json").write_text(
        json.dumps({**study_sized_curated(), "substitutions": []}), encoding="utf-8"
    )

    with pytest.raises(SpecMismatchError) as refusal:
        synthesize(arguments)

    assert refusal.value.path == tmp_path / f"synthesize{SPEC_SUFFIX}"


def test_a_synthesis_rerun_with_another_seed_is_refused(tmp_path: Path) -> None:
    synthesize(synthesis_arguments(tmp_path, seed=7))

    with pytest.raises(SpecMismatchError) as refusal:
        synthesize(synthesis_arguments(tmp_path, seed=8))

    assert refusal.value.path == tmp_path / f"synthesize{SPEC_SUFFIX}"
