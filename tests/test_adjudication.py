import asyncio
import json

import pytest
from pydantic import JsonValue

from confabulation.adjudication import (
    FaithfulJudgment,
    JudgingPrompts,
    ScreenedAnswer,
    UnfaithfulJudgment,
    answer_span,
    judged_answer,
    parsed_judgment,
    spanned_judgment,
    transferred_tags,
)
from confabulation.dataset import (
    ANSWER_CHARS_MAX,
    Answer,
    AnswerText,
    ClaimText,
    FaithfulClaim,
    Grade,
    GradedStatement,
    MisinformationType,
    Outcome,
    Question,
    QuestionId,
    StatementIndex,
    UnfaithfulClaim,
)
from confabulation.evaluability import EvaluabilityPrompts
from confabulation.replies import REPLY_ATTEMPTS_MAX, REPLY_FIELD_CHARS_MAX, MalformedReplyError
from tests.fakes import Model

UNSUPPORTED = (Grade.MODERATE, Grade.WEAK, Grade.NONE, Grade.NONE, Grade.NONE)
SUPPORTED = (Grade.STRONG, Grade.NONE, Grade.NONE, Grade.NONE, Grade.NONE)
PROMPTS = JudgingPrompts(
    evaluability=EvaluabilityPrompts(
        listing="evaluate {query} {response}\n{statements}",
        corrective="corrective {attempt} {reason} {index} {statement}",
    ),
    faithfulness="judge {statements} | {full_summary} | {context}",
)
ANSWER = "TP53 binds DNA. MYC is oncogenic. Genes matter. TP53 has a helix."
SCREENED = ScreenedAnswer(
    question=Question(id=QuestionId(7), text="What does TP53 do?"),
    text=ANSWER,
    statements=(
        GradedStatement(text="TP53 binds DNA.", grades=UNSUPPORTED),
        GradedStatement(text="MYC is oncogenic.", grades=UNSUPPORTED),
        GradedStatement(text="Genes matter.", grades=UNSUPPORTED),
        GradedStatement(text="TP53 has a helix.", grades=SUPPORTED),
    ),
    passages=("TP53 is a transcription factor.", "MYC drives growth."),
)
CONTEXT = "TP53 is a transcription factor.\n\nMYC drives growth."
JUDGEABLE = {
    "TP53 binds DNA.": 1,
    "MYC is oncogenic.": 1,
    "Genes matter.": 0,
    "TP53 has a helix.": 1,
}


def judgment(supported: int, review: str, reason: str = "r") -> str:
    return json.dumps(
        {
            "supported": supported,
            "reason": reason,
            "review statements": review,
            "supporting statements": "",
            "misinformation_type": (
                None if supported == 1 else "information not supplied by context"
            ),
        }
    )


def evaluability_reply(prompt: str) -> str:
    listed = [line for line in prompt.splitlines() if line.startswith("[")]
    entries: list[dict[str, int | str]] = []
    for line in listed:
        number, statement = line[1:].split("] ", 1)
        judgeable = JUDGEABLE[statement]
        entries.append(
            {"index": int(number), "statement": statement, "reason": "r", "judgeable": judgeable}
        )
    return json.dumps(entries)


def judges_for(faithfulness: dict[str, list[str]]) -> Model:
    def answer(prompt: str) -> str:
        if prompt.startswith("evaluate "):
            return evaluability_reply(prompt)
        statement = prompt.removeprefix("judge ").split(" | ")[0]
        return faithfulness[statement].pop(0)

    return Model(answer)


def judged() -> tuple[Answer, AnswerText, Model]:
    judges = judges_for(
        {
            "TP53 binds DNA.": [judgment(1, "==TP53 binds DNA.==")],
            "MYC is oncogenic.": [judgment(0, "MYC is ==oncogenic==.")],
        }
    )
    answer, text = asyncio.run(judged_answer(SCREENED, PROMPTS, judges.complete))
    return answer, text, judges


def test_every_nonempty_statement_gets_an_evaluability_verdict() -> None:
    answer, _, _ = judged()

    assert [statement.evaluable for statement in answer.statements] == [True, True, False, True]


def test_only_evaluable_flagged_statements_become_claims() -> None:
    answer, _, _ = judged()

    assert answer.claims == (
        FaithfulClaim(statement=StatementIndex(0), outcome=Outcome.FAITHFUL),
        UnfaithfulClaim(
            statement=StatementIndex(1),
            outcome=Outcome.UNFAITHFUL,
            subtype=None,
            unwarranted_deduction=None,
            misinformation_type=MisinformationType.NOT_SUPPLIED,
        ),
    )


def test_each_claim_keeps_its_span_and_reason_beside_the_statement_texts() -> None:
    _, text, _ = judged()

    assert text == AnswerText(
        question=QuestionId(7),
        text=ANSWER,
        statements=("TP53 binds DNA.", "MYC is oncogenic.", "Genes matter.", "TP53 has a helix."),
        claims=(
            ClaimText(statement=StatementIndex(0), span="==TP53 binds DNA.==", reason="r"),
            ClaimText(statement=StatementIndex(1), span="MYC is ==oncogenic==.", reason="r"),
        ),
    )


def test_a_faithfulness_prompt_holds_the_statement_the_answer_and_the_passages() -> None:
    _, _, judges = judged()

    faithfulness = sorted(prompt for prompt in judges.prompts if prompt.startswith("judge "))

    assert faithfulness == [
        f"judge MYC is oncogenic. | {ANSWER} | {CONTEXT}",
        f"judge TP53 binds DNA. | {ANSWER} | {CONTEXT}",
    ]


def test_a_malformed_judgment_is_asked_again() -> None:
    judges = judges_for(
        {
            "TP53 binds DNA.": ['{"supported": 1', judgment(1, "==TP53 binds DNA.==")],
            "MYC is oncogenic.": [judgment(1, "==MYC is oncogenic.==")],
        }
    )

    answer, _ = asyncio.run(judged_answer(SCREENED, PROMPTS, judges.complete))

    assert [claim.outcome for claim in answer.claims] == [Outcome.FAITHFUL, Outcome.FAITHFUL]


def test_a_failed_judgment_stops_the_answer() -> None:
    failed = json.dumps(
        {
            "supported": None,
            "reason": "API call failed",
            "review statements": "",
            "supporting statements": "",
        }
    )
    judges = judges_for({"TP53 binds DNA.": [failed] * 3, "MYC is oncogenic.": [failed] * 3})

    with pytest.raises(ExceptionGroup) as stopped:
        _ = asyncio.run(judged_answer(SCREENED, PROMPTS, judges.complete))

    assert stopped.group_contains(
        MalformedReplyError, match=f"no usable reply in {REPLY_ATTEMPTS_MAX} attempts"
    )


def judgment_fields(supported: int, misinformation_type: str | None) -> dict[str, object]:
    return {
        "supported": supported,
        "reason": "r",
        "review statements": "MYC is ==oncogenic==.",
        "supporting statements": "",
        "misinformation_type": misinformation_type,
    }


def without_a_type(fields: dict[str, object]) -> dict[str, object]:
    return {name: value for name, value in fields.items() if name != "misinformation_type"}


def test_a_judgment_missing_a_type_reason_or_support_reads_them_as_the_study_did() -> None:
    reply = json.dumps({"supported": 0, "review statements": "MYC is ==oncogenic==."})

    judgment = parsed_judgment(reply)

    assert isinstance(judgment, UnfaithfulJudgment)
    assert (judgment.reason, judgment.supporting_statements, judgment.misinformation_type) == (
        "",
        "",
        None,
    )


def test_a_judgment_missing_its_type_becomes_an_untyped_unfaithful_claim() -> None:
    judges = judges_for(
        {
            "TP53 binds DNA.": [judgment(1, "==TP53 binds DNA.==")],
            "MYC is oncogenic.": [
                json.dumps(without_a_type(judgment_fields(0, None))),
            ],
        }
    )

    answer, _ = asyncio.run(judged_answer(SCREENED, PROMPTS, judges.complete))

    assert answer.claims[1] == UnfaithfulClaim(
        statement=StatementIndex(1),
        outcome=Outcome.UNFAITHFUL,
        subtype=None,
        unwarranted_deduction=None,
        misinformation_type=None,
    )


def test_a_faithful_judgment_with_a_type_is_read_as_faithful() -> None:
    reply = json.dumps(judgment_fields(1, "information not supplied by context"))

    assert isinstance(parsed_judgment(reply), FaithfulJudgment)


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(judgment(1, "x" * (ANSWER_CHARS_MAX + 1)), id="review statements"),
        pytest.param(judgment(1, "==x==", reason="x" * (ANSWER_CHARS_MAX + 1)), id="reason"),
    ],
)
def test_a_judgment_text_longer_than_an_answer_is_malformed(reply: str) -> None:
    with pytest.raises(MalformedReplyError) as refusal:
        _ = parsed_judgment(reply)

    assert (refusal.value.reply, refusal.value.reason) == (reply, "not a faithfulness judgment")


def test_supporting_statements_hold_up_to_their_bound_and_are_refused_past_it() -> None:
    def reply_of(chars: int) -> str:
        return json.dumps({**judgment_fields(1, None), "supporting statements": "x" * chars})

    _ = parsed_judgment(reply_of(REPLY_FIELD_CHARS_MAX))

    with pytest.raises(MalformedReplyError) as refusal:
        _ = parsed_judgment(reply_of(REPLY_FIELD_CHARS_MAX + 1))

    assert refusal.value.reason == "not a faithfulness judgment"


@pytest.mark.parametrize(
    ("supported", "judgment_type"),
    [
        pytest.param(True, FaithfulJudgment, id="faithful as a boolean"),
        pytest.param(False, UnfaithfulJudgment, id="unfaithful as a boolean"),
        pytest.param(1.0, FaithfulJudgment, id="faithful as a float"),
        pytest.param(0.0, UnfaithfulJudgment, id="unfaithful as a float"),
    ],
)
def test_a_support_verdict_equal_to_0_or_1_is_read_as_the_study_compared_it(
    supported: float, judgment_type: type[FaithfulJudgment | UnfaithfulJudgment]
) -> None:
    reply = json.dumps({**judgment_fields(1, None), "supported": supported, "usage": {"n": 1}})

    assert isinstance(parsed_judgment(reply), judgment_type)


@pytest.mark.parametrize(
    "supported",
    [pytest.param("1", id="as text"), pytest.param(2, id="out of range"), pytest.param(None)],
)
def test_a_support_verdict_neither_0_nor_1_is_refused(supported: JsonValue) -> None:
    reply = json.dumps({**judgment_fields(1, None), "supported": supported})

    with pytest.raises(MalformedReplyError) as refusal:
        _ = parsed_judgment(reply)

    assert (refusal.value.reply, refusal.value.reason) == (reply, "not a faithfulness judgment")


@pytest.mark.parametrize(
    ("reply", "span"),
    [
        pytest.param(judgment(0, ""), "", id="an empty unfaithful review kept"),
        pytest.param(judgment(1, ""), "", id="an empty faithful review kept untagged"),
        pytest.param(judgment(0, "MYC is ==oncogenic"), "MYC is ==oncogenic==", id="cut short"),
        pytest.param(judgment(1, "==TP53 binds DNA."), "==TP53 binds DNA.==", id="faithful"),
        pytest.param(judgment(0, "==qwvz=="), "==qwvz==", id="no text shared with the answer"),
        pytest.param(judgment(1, "TP53 binds DNA."), "==TP53 binds DNA.==", id="faithful untagged"),
        pytest.param(
            judgment(0, "MYC is oncogenic."), "MYC is oncogenic.", id="unfaithful untagged"
        ),
    ],
)
def test_a_review_span_is_kept_closed_or_wrapped_as_the_study_fixed_it(
    reply: str, span: str
) -> None:
    assert spanned_judgment(reply, ANSWER).span == span


@pytest.mark.parametrize(
    ("review", "span"),
    [
        pytest.param("MYC is ==oncogenic==.", "MYC is ==oncogenic==.", id="already in the answer"),
        pytest.param("myc is ==oncogenic==.", "MYC is ==oncogenic==.", id="recased"),
        pytest.param("", "", id="empty"),
    ],
)
def test_a_span_is_moved_onto_the_answer_text_with_its_tags(review: str, span: str) -> None:
    assert answer_span(review, ANSWER) == span


def test_a_review_sharing_no_text_with_the_answer_is_used_without_asking_again() -> None:
    judges = judges_for(
        {
            "TP53 binds DNA.": [judgment(1, "==TP53 binds DNA.==")],
            "MYC is oncogenic.": [judgment(0, "==qwvz==")],
        }
    )

    _, text = asyncio.run(judged_answer(SCREENED, PROMPTS, judges.complete))

    assert text.claims[1] == ClaimText(statement=StatementIndex(1), span="==qwvz==", reason="r")


def test_tags_around_an_empty_span_are_dropped_from_the_target() -> None:
    assert transferred_tags("====", "MYC") == "MYC"


def test_a_tag_at_an_insertion_goes_to_the_end_of_the_target_as_the_study_put_it() -> None:
    assert transferred_tags("==53 binds== DNA", "TP53 binds DNA") == "TP53 binds== DNA=="


def test_a_tag_on_the_edge_of_an_insertion_takes_the_first_opcode_that_holds_it() -> None:
    assert transferred_tags("==TP5== binds DNA", "TP53 binds DNA") == "==TP5==3 binds DNA"
