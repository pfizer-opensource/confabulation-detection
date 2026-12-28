import asyncio
import json

import pytest

from confabulation.dataset import Grade, GradedStatement, StatementIndex
from confabulation.evaluability import (
    BATCH_CALLS_MAX,
    BATCH_STATEMENTS_MAX,
    CORRECTIVE_ATTEMPTS_MAX,
    VERDICTS,
    EvaluabilityPrompts,
    ListedNumber,
    ListedStatement,
    MisalignedReplyError,
    UnalignedStatementError,
    aligned_verdicts,
    batch_verdicts,
    batches,
    evaluability_verdicts,
    folded,
    read_evaluability_prompts,
    sent_text,
)
from confabulation.replies import REPLY_ATTEMPTS_MAX, REPLY_FIELD_CHARS_MAX, MalformedReplyError
from tests.fakes import Model, scripted

UNSUPPORTED = (Grade.MODERATE, Grade.WEAK, Grade.NONE, Grade.NONE, Grade.NONE)
SUPPORTED = (Grade.STRONG, Grade.NONE, Grade.NONE, Grade.NONE, Grade.NONE)
PROMPTS = EvaluabilityPrompts(
    listing="evaluate {query} {response}\n{statements}",
    corrective=read_evaluability_prompts().corrective,
)
TP63_ECHO_REJECTED = (
    "echoed statement at index 1 does not match the input: "
    "expected 'TP53 binds DNA.', received 'TP63 binds DNA.'"
)
TP53_UNECHOED = (
    "echoed statement at index 1 does not match the input: expected 'TP53 binds DNA.', received ''"
)


def flagged(text: str) -> GradedStatement:
    return GradedStatement(text=text, grades=UNSUPPORTED)


def listed(number: int, statement: str) -> ListedStatement:
    return ListedStatement(
        number=ListedNumber(number), statement=statement, position=StatementIndex(number - 1)
    )


def listed_at(number: int, statement: str, position: int) -> ListedStatement:
    return ListedStatement(
        number=ListedNumber(number), statement=statement, position=StatementIndex(position)
    )


def reply(*entries: tuple[int, str, int]) -> str:
    return json.dumps(
        [
            {"index": index, "statement": statement, "reason": "r", "judgeable": judgeable}
            for index, statement, judgeable in entries
        ]
    )


def test_flagged_statements_are_numbered_once_and_sent_ten_at_a_time() -> None:
    statements = [flagged(f"Gene {number} binds DNA.") for number in range(23)]
    statements.insert(5, GradedStatement(text="TP53 is strong.", grades=SUPPORTED))
    statements.append(flagged("Gene 4 binds  DNA."))

    sent = batches(statements)

    gene_positions = [*range(5), *range(6, 24)]
    genes = [
        listed_at(number, f"Gene {gene} binds DNA.", position)
        for number, (gene, position) in enumerate(
            zip(range(23), gene_positions, strict=True), start=1
        )
    ]
    assert sent == [
        tuple(genes[:BATCH_STATEMENTS_MAX]),
        tuple(genes[BATCH_STATEMENTS_MAX : 2 * BATCH_STATEMENTS_MAX]),
        tuple(genes[2 * BATCH_STATEMENTS_MAX :]),
        (listed_at(1, "TP53 is strong.", 5),),
    ]


def test_every_other_non_empty_statement_is_judged_in_a_second_pass_numbered_from_one() -> None:
    statements = [
        flagged("Gene 1 binds DNA."),
        GradedStatement(text="TP53 is strong.", grades=SUPPORTED),
        GradedStatement(text="", grades=SUPPORTED),
        GradedStatement(text="7.", grades=SUPPORTED),
        GradedStatement(text="tp53 is  strong.", grades=SUPPORTED),
        GradedStatement(text="gene 1 binds dna.", grades=SUPPORTED),
    ]

    first, second = batches(statements)

    assert [(entry.number, entry.statement) for entry in first] == [(1, "Gene 1 binds DNA.")]
    assert [(entry.number, entry.statement) for entry in second] == [
        (1, "TP53 is strong."),
        (2, "7."),
    ]


@pytest.mark.parametrize(
    ("statement", "sent"),
    [
        pytest.param("CO<sub>2</sub> &amp;amp; H<sup>+</sup>", "CO_(2) & H^(+)", id="markup"),
        pytest.param("x\u00b2 and y\u2083", "x^(2) and y_(3)", id="script digits"),
        pytest.param("TNF-\\u03b1 \\in cells", "TNF-\u03b1 in cells", id="escapes"),
        pytest.param("  TP53\n\n binds\tDNA ", "TP53 binds DNA", id="whitespace"),
    ],
)
def test_a_statement_is_sent_as_one_line_of_plain_text(statement: str, sent: str) -> None:
    assert sent_text(statement) == sent


def test_an_echo_differing_only_in_marker_quotes_and_case_matches() -> None:
    assert folded("3. \u201cTP53\u201d binds DNA\u2026") == folded('"tp53" binds DNA...')


def test_an_echo_that_changes_a_word_does_not_match() -> None:
    assert folded("TP53 binds DNA") != folded("TP63 binds DNA")


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        pytest.param(
            reply((1, "TP53 binds DNA.", 1)), "expected 2 entries, got 1", id="one entry for two"
        ),
        pytest.param(
            reply((1, "TP53 binds DNA.", 1), (1, "MYC is oncogenic.", 0)),
            "duplicate index 1",
            id="a repeat",
        ),
        pytest.param(
            reply((1, "TP53 binds DNA.", 1), (3, "MYC is oncogenic.", 0)),
            "missing index 2",
            id="a number not listed",
        ),
        pytest.param(
            reply((1, "TP53 binds DNA.", 1), (2, "MYC is a gene.", 0)),
            (
                "echoed statement at index 2 does not match the input: "
                "expected 'MYC is oncogenic.', received 'MYC is a gene.'"
            ),
            id="a new echo",
        ),
    ],
)
def test_a_misaligned_reply_is_refused(answer: str, reason: str) -> None:
    batch = (listed(1, "TP53 binds DNA."), listed(2, "MYC is oncogenic."))

    with pytest.raises(MisalignedReplyError) as refusal:
        _ = aligned_verdicts(batch, answer)

    assert (refusal.value.reply, refusal.value.reason) == (answer, reason)


def test_a_reply_that_is_not_a_list_of_verdicts_is_malformed() -> None:
    with pytest.raises(MalformedReplyError) as refusal:
        _ = aligned_verdicts((listed(1, "TP53 binds DNA."),), "not json")

    assert (refusal.value.reply, refusal.value.reason) == (
        "not json",
        "not a JSON list of verdicts",
    )


@pytest.mark.parametrize("field", ["statement", "reason"])
def test_a_verdict_text_holds_up_to_its_bound_and_is_refused_past_it(field: str) -> None:
    def reply_of(chars: int) -> str:
        verdict = {"index": 1, "statement": "TP53 binds DNA.", "reason": "r", "judgeable": 1}
        return json.dumps([{**verdict, field: "x" * chars}])

    _ = VERDICTS.validate_json(reply_of(REPLY_FIELD_CHARS_MAX))

    with pytest.raises(MalformedReplyError) as refusal:
        _ = aligned_verdicts((listed(1, "TP53 binds DNA."),), reply_of(REPLY_FIELD_CHARS_MAX + 1))

    assert refusal.value.reason == "not a JSON list of verdicts"


@pytest.mark.parametrize(
    ("field", "value", "judgeable"),
    [
        pytest.param("judgeable", True, True, id="judgeable as a boolean"),
        pytest.param("judgeable", 1.0, True, id="judgeable as a float"),
        pytest.param("judgeable", False, False, id="not judgeable as a boolean"),
        pytest.param("note", "x", True, id="an unknown field"),
    ],
)
def test_a_verdict_is_read_with_the_study_comparison(
    field: str, value: object, *, judgeable: bool
) -> None:
    verdict = {"index": 1, "statement": "TP53 binds DNA.", "reason": "r", "judgeable": 1}
    answer = json.dumps([{**verdict, field: value}])

    assert aligned_verdicts((listed(1, "TP53 binds DNA."),), answer) == (judgeable,)


def test_a_verdict_without_a_reason_is_read_as_the_study_read_it() -> None:
    answer = json.dumps([{"index": 1, "statement": "TP53 binds DNA.", "judgeable": 0}])

    assert aligned_verdicts((listed(1, "TP53 binds DNA."),), answer) == (False,)


@pytest.mark.parametrize(
    ("verdict", "reason"),
    [
        pytest.param(
            {"index": "1", "statement": "TP53 binds DNA.", "judgeable": 1},
            "entry has non-integer index: '1'",
            id="an index as text",
        ),
        pytest.param(
            {"statement": "TP53 binds DNA.", "judgeable": 1},
            "entry has non-integer index: None",
            id="no index",
        ),
        pytest.param(
            {"index": 1, "judgeable": 1},
            TP53_UNECHOED,
            id="no statement",
        ),
        pytest.param(
            {"index": 1, "statement": "TP53 binds DNA.", "judgeable": "1"},
            "index 1 has invalid judgeable='1'",
            id="judgeable as text",
        ),
        pytest.param(
            {"index": 1, "statement": "TP53 binds DNA."},
            "index 1 has invalid judgeable=None",
            id="no judgeable",
        ),
    ],
)
def test_a_verdict_the_study_could_not_align_is_misaligned(
    verdict: dict[str, object], reason: str
) -> None:
    answer = json.dumps([verdict])

    with pytest.raises(MisalignedReplyError) as misaligned:
        _ = aligned_verdicts((listed(1, "TP53 binds DNA."),), answer)

    assert (misaligned.value.reply, misaligned.value.reason) == (answer, reason)


def test_an_aligned_reply_gives_one_verdict_per_statement_in_order() -> None:
    batch = (listed(1, "TP53 binds DNA."), listed(2, "MYC is oncogenic."))

    verdicts = aligned_verdicts(
        batch, reply((2, "MYC is oncogenic.", 0), (1, "TP53 binds DNA.", 1))
    )

    assert verdicts == (True, False)


def test_a_misaligned_batch_is_asked_again_one_statement_at_a_time() -> None:
    batch = (listed(1, "TP53 binds DNA."), listed(2, "MYC is oncogenic."))
    replies = iter(
        [
            reply((1, "TP53 binds DNA.", 1)),
            reply((1, "TP53 binds DNA.", 1)),
            reply((2, "MYC is oncogenic.", 0)),
        ]
    )
    judge = Model(lambda _: next(replies))

    verdicts = asyncio.run(batch_verdicts(batch, "q", "a", PROMPTS, judge.complete))

    assert verdicts == (True, False)
    assert len(judge.prompts) == 3


def test_a_batch_judged_one_by_one_logs_the_misalignment_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    batch = (listed(1, "TP53 binds DNA."), listed(2, "MYC is oncogenic."))
    judge = scripted(
        [
            reply((1, "TP53 binds DNA.", 1)),
            reply((1, "TP53 binds DNA.", 1)),
            reply((2, "MYC is oncogenic.", 0)),
        ]
    )

    _ = asyncio.run(batch_verdicts(batch, "q", "a", PROMPTS, judge.complete))

    assert [record.getMessage() for record in caplog.records] == [
        "judging 2 statements one by one after a misaligned batch reply: expected 2 entries, got 1"
    ]


def test_a_full_batch_misaligned_at_every_turn_makes_the_bounded_number_of_calls() -> None:
    batch = tuple(
        listed(number, f"Gene {number} binds DNA.") for number in range(1, BATCH_STATEMENTS_MAX + 1)
    )
    unusable = ["not json"] * (REPLY_ATTEMPTS_MAX - 1)
    misaligned = [*unusable, reply((1, "Gene 1 binds DNA.", 1))]
    statement_turns = [
        [*unusable, reply((statement.number, "TP63 binds DNA.", 1))] * CORRECTIVE_ATTEMPTS_MAX
        + [*unusable, reply((statement.number, statement.statement, 1))]
        for statement in batch
    ]
    judge = scripted([*misaligned, *(turn for turns in statement_turns for turn in turns)])

    verdicts = asyncio.run(batch_verdicts(batch, "q", "a", PROMPTS, judge.complete))

    assert verdicts == (True,) * BATCH_STATEMENTS_MAX
    assert len(judge.prompts) == BATCH_CALLS_MAX


def test_a_misaligned_single_statement_takes_the_verdict_of_the_corrective_reply() -> None:
    replies = iter([reply((1, "TP63 binds DNA.", 1)), reply((1, "TP53 binds DNA.", 0))])
    judge = Model(lambda _: next(replies))

    verdicts = asyncio.run(
        batch_verdicts((listed(1, "TP53 binds DNA."),), "q", "a", PROMPTS, judge.complete)
    )

    assert verdicts == (False,)


def test_a_corrective_request_from_its_prompt_file_sends_the_bytes_it_always_sent() -> None:
    replies = iter([reply((1, "TP63 binds DNA.", 1)), reply((1, "TP53 binds DNA.", 0))])
    judge = Model(lambda _: next(replies))

    _ = asyncio.run(
        batch_verdicts((listed(1, "TP53 binds DNA."),), "q", "a", PROMPTS, judge.complete)
    )

    assert judge.prompts == [
        "evaluate q a\n[1] TP53 binds DNA.",
        (
            "evaluate q a\n[1] TP53 binds DNA.\n\n"
            "Corrective alignment attempt 1. The previous response was rejected: "
            f"{TP63_ECHO_REJECTED}\n"
            "Evaluate the original statement, not a paraphrase. Return a JSON array containing "
            "exactly one verdict with index, statement, judgeable, and reason. Copy the required "
            "statement string exactly, including repeated entity names. Do not substitute "
            "pronouns or synonyms, omit words, or rewrite the claim. Explain the evaluability "
            "decision only in reason.\n"
            "Required index: 1\n"
            'Required statement string: "TP53 binds DNA."'
        ),
    ]


def test_a_statement_never_echoed_stops_after_two_corrective_requests() -> None:
    judge = Model(lambda _: reply((1, "TP63 binds DNA.", 1)))

    with pytest.raises(UnalignedStatementError) as refusal:
        _ = asyncio.run(
            batch_verdicts((listed(1, "TP53 binds DNA."),), "q", "a", PROMPTS, judge.complete)
        )

    assert (refusal.value.statement, refusal.value.reason) == (
        "TP53 binds DNA.",
        TP63_ECHO_REJECTED,
    )
    assert len(judge.prompts) == 3


def test_a_repeated_statement_shares_the_verdict_of_its_first_appearance() -> None:
    statements = [
        flagged("TP53 binds DNA."),
        flagged("MYC is oncogenic."),
        flagged("TP53  binds DNA."),
    ]
    judge = Model(lambda _: reply((1, "TP53 binds DNA.", 1), (2, "MYC is oncogenic.", 0)))

    verdicts = asyncio.run(
        evaluability_verdicts("q", "a", statements, prompts=PROMPTS, complete=judge.complete)
    )

    assert verdicts == (True, False, True)
    assert len(judge.prompts) == 1
