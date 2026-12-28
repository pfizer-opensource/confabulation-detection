import logging

import pytest

from confabulation.dataset import Subtype
from confabulation.typology import (
    ANY_PREDICATE,
    TILES_MAX,
    EntitySubstitution,
    PassageNumber,
    Passages,
    PropositionOutcome,
    Role,
    Status,
    SubstitutionKind,
    governing,
    located,
    reconciled,
    rendered_tiles,
    role,
    sentences,
    tiles,
    unfaithful_subtype,
)

PASSAGES = Passages(
    texts=(
        "CHD1L is amplified in liver cancer.",
        "TP53 binds DNA and MDM2 degrades TP53 in tumour cells.",
        "Apoptosis follows   TP53 activation.",
    )
)


def number(value: int) -> PassageNumber:
    return PassageNumber(value)


def present(*numbers: int) -> Role:
    return Role(status=Status.PRESENT, passages=tuple(number(value) for value in numbers))


BACKGROUND = PropositionOutcome(subtype=Subtype.INJECTION, eligible=False)
CROSS = PropositionOutcome(subtype=Subtype.CROSS_PASSAGE_RECOMBINATION, eligible=True)
SUPPORTED = PropositionOutcome(subtype=Subtype.SUPPORTED, eligible=True)
FOUND = {"TP53": frozenset({number(2), number(3)}), "MDM2": frozenset({number(2)})}


@pytest.mark.parametrize(
    ("statement", "parts"),
    [
        pytest.param(
            "TP53 binds the genome. It is a factor.",
            ["TP53 binds the genome", "It is a factor."],
            id="split",
        ),
        pytest.param(
            "TP53 binds DNA. It is a factor.",
            ["TP53 binds DNA. It is a factor."],
            id="capital before",
        ),
        pytest.param("It binds p53. MDM2 acts.", ["It binds p53. MDM2 acts."], id="digit before"),
        pytest.param("  ", [""], id="blank"),
    ],
)
def test_sentences_split_only_after_a_lowercase_letter(statement: str, parts: list[str]) -> None:
    assert sentences(statement) == parts


def test_tiles_keep_the_five_longest_shared_runs_of_eight_characters_or_more() -> None:
    found = tiles("MDM2 degrades TP53 in tumour cells", PASSAGES)

    assert [tile.passage for tile in found] == [number(2)]
    assert found[0].claim_span == "MDM2 degrades TP53 in tumour cells"


def test_a_shared_run_of_seven_characters_is_not_a_tile() -> None:
    passages = Passages(texts=("xx abcdefg yy", "xx abcdefgh yy"))

    assert [tile.passage for tile in tiles("abcdefgh", passages)] == [number(2)]


def test_equal_tiles_keep_the_highest_passage_numbers_up_to_the_limit() -> None:
    passages = Passages(texts=tuple(f"{index} MDM2 degrades TP53" for index in range(6)))

    found = tiles("MDM2 degrades TP53", passages)

    assert [tile.passage for tile in found] == [number(6 - index) for index in range(TILES_MAX)]


def test_no_tiles_render_as_a_sentence_naming_the_minimum_length() -> None:
    assert rendered_tiles([]) == "No character-level tiles of at least 8 characters were found."


@pytest.mark.parametrize(
    ("form", "numbers"),
    [
        pytest.param("CHD1", frozenset[PassageNumber](), id="not inside a longer symbol"),
        pytest.param("HD1L", frozenset[PassageNumber](), id="not the end of a longer symbol"),
        pytest.param("chd1l", frozenset({number(1)}), id="any case"),
        pytest.param("follows TP53", frozenset({number(3)}), id="any whitespace"),
        pytest.param("   ", frozenset[PassageNumber](), id="blank"),
    ],
)
def test_a_form_is_found_only_as_a_whole_span(form: str, numbers: frozenset[PassageNumber]) -> None:
    assert located(PASSAGES, [form], []) == numbers


@pytest.mark.parametrize(
    ("selector", "numbers"),
    [
        pytest.param(["TP53", "DNA"], frozenset({number(2)}), id="in order"),
        pytest.param(["DNA", "TP53"], frozenset({number(2)}), id="first span before the second"),
        pytest.param(["TP53", "tumour"], frozenset[PassageNumber](), id="more than four words"),
        pytest.param(["MDM2", "degrades"], frozenset({number(2)}), id="four words from start"),
        pytest.param(["degrades", "TP53"], frozenset[PassageNumber](), id="far from start"),
    ],
)
def test_a_selector_needs_its_spans_in_order_within_four_words(
    selector: list[str], numbers: frozenset[PassageNumber]
) -> None:
    assert located(PASSAGES, [], [selector]) == numbers


@pytest.mark.parametrize(
    ("anchors", "found", "expected"),
    [
        pytest.param([], FOUND, Role(status=Status.NOT_ANNOTATED, passages=()), id="no anchors"),
        pytest.param(["TP53", "MDM2"], FOUND, present(2), id="shared passage"),
        pytest.param(
            ["TP53", "BRCA1"],
            {**FOUND, "BRCA1": frozenset[PassageNumber]()},
            Role(status=Status.ABSENT, passages=()),
            id="one entity nowhere",
        ),
    ],
)
def test_a_role_is_present_only_where_every_entity_is(
    anchors: list[str], found: dict[str, frozenset[PassageNumber]], expected: Role
) -> None:
    assert role(anchors, found) == expected


@pytest.mark.parametrize(
    ("subject", "predicate", "object_", "subtype"),
    [
        pytest.param(
            present(1),
            ANY_PREDICATE,
            Role(status=Status.ABSENT, passages=()),
            Subtype.INJECTION,
            id="absent",
        ),
        pytest.param(
            Role(status=Status.NOT_ANNOTATED, passages=()),
            ANY_PREDICATE,
            present(1),
            Subtype.UNASSIGNED,
            id="no anchors",
        ),
        pytest.param(
            present(1, 2), ANY_PREDICATE, present(2), Subtype.IN_PASSAGE_RECOMBINATION, id="shared"
        ),
        pytest.param(
            present(1), ANY_PREDICATE, present(2), Subtype.CROSS_PASSAGE_RECOMBINATION, id="apart"
        ),
        pytest.param(
            present(2),
            present(3),
            present(2),
            Subtype.CROSS_PASSAGE_RECOMBINATION,
            id="predicate apart",
        ),
        pytest.param(
            present(2),
            present(2),
            Role(status=Status.BROADER, passages=(number(2),)),
            Subtype.IN_PASSAGE_RECOMBINATION,
            id="broader object shares the passage",
        ),
    ],
)
def test_an_unfaithful_proposition_is_typed_by_where_its_roles_occur(
    subject: Role, predicate: Role, object_: Role, subtype: Subtype
) -> None:
    assert unfaithful_subtype(subject, predicate, object_) is subtype


@pytest.mark.parametrize(
    ("outcomes", "governs"),
    [
        pytest.param([BACKGROUND, SUPPORTED, CROSS], CROSS, id="most severe eligible"),
        pytest.param([BACKGROUND], BACKGROUND, id="none eligible"),
    ],
)
def test_the_most_severe_eligible_proposition_governs(
    outcomes: list[PropositionOutcome], governs: PropositionOutcome
) -> None:
    assert governing(outcomes) == governs


def test_the_first_of_equally_severe_propositions_governs_as_the_study_chose_it() -> None:
    unassigned = PropositionOutcome(subtype=Subtype.UNASSIGNED, eligible=True)

    assert governing([unassigned, SUPPORTED]) == unassigned
    assert governing([SUPPORTED, unassigned]) == SUPPORTED


def test_a_single_source_passage_with_the_swapped_entity_makes_it_in_passage() -> None:
    swap = EntitySubstitution(
        source_passages=(number(2),),
        source_entity="TP53",
        swapped_entity="MDM2 (a ligase)",
        kind=SubstitutionKind.ENTITY,
    )

    assert reconciled(CROSS, [swap], PASSAGES) is Subtype.IN_PASSAGE_RECOMBINATION


@pytest.mark.parametrize(
    "substitution",
    [
        pytest.param(
            EntitySubstitution(
                source_passages=(number(1), number(2)),
                source_entity="",
                swapped_entity="MDM2",
                kind=SubstitutionKind.ENTITY,
            ),
            id="two source passages",
        ),
        pytest.param(
            EntitySubstitution(
                source_passages=(number(1),),
                source_entity="",
                swapped_entity="MDM2",
                kind=SubstitutionKind.ENTITY,
            ),
            id="swapped entity elsewhere",
        ),
        pytest.param(
            EntitySubstitution(
                source_passages=(number(2),),
                source_entity="BRCA1",
                swapped_entity="MDM2",
                kind=SubstitutionKind.BROADER,
            ),
            id="broader source term missing",
        ),
    ],
)
def test_a_substitution_that_does_not_fit_changes_nothing(
    substitution: EntitySubstitution,
) -> None:
    assert reconciled(CROSS, [substitution], PASSAGES) is Subtype.CROSS_PASSAGE_RECOMBINATION


def test_a_supported_verdict_is_never_reconciled() -> None:
    swap = EntitySubstitution(
        source_passages=(number(2),),
        source_entity="",
        swapped_entity="MDM2",
        kind=SubstitutionKind.ENTITY,
    )

    assert reconciled(SUPPORTED, [swap], PASSAGES) is Subtype.SUPPORTED


def test_a_substitution_without_exactly_one_source_passage_is_skipped_by_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    swap = EntitySubstitution(
        source_passages=(number(1), number(2)),
        source_entity="",
        swapped_entity="MDM2",
        kind=SubstitutionKind.ENTITY,
    )

    with caplog.at_level(logging.INFO, logger="confabulation.typology"):
        _ = reconciled(CROSS, [swap], PASSAGES)

    assert caplog.messages == ["substitution 'MDM2' names 2 source passages, not 1: not reconciled"]
