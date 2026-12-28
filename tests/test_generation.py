import hashlib
from typing import Final

import pytest

from confabulation.generation import Condition, generation_prompt, read_generation_prompt

PROMPT_SHA256: Final = {
    Condition.BASELINE: "2a1c3325a865a3e507bd83375c1cf01ac6b43b54a1ed530438ddd4480626aad8",
    Condition.GENERIC: "55c6dd4e2e6914efc788ad3367aedea33b8da2f3ea78026299d72dbdcb178962",
    Condition.TAXONOMY_ALIGNED: "8692b2e2c872368f90fe4c747b9de3bd810554cf2333423759c3d4d0b253185d",
    Condition.VERBOSE_TAXONOMY_ALIGNED: (
        "b9d3ce2ba951676ee402e2d9435df0e5a898019d6f5dd96447c7f104ceed213c"
    ),
    Condition.GENERIC_RECOMBINATION: (
        "953b83c44bb03962510f16e4ab49c28e993832de6322b99fedcca309e9414157"
    ),
    Condition.GENERIC_INJECTION: (
        "e94c81e2a1390576d2f355ea1556b5e3bfcfbac1a34a5ea1265875cc6aa176ef"
    ),
    Condition.GENERIC_UNWARRANTED_DEDUCTION: (
        "cf7c69de40b95a73733e74b43cd302d4c46b411bfde324c285180f3409cd33b9"
    ),
}


def appended(condition: Condition) -> str:
    return read_generation_prompt(condition).removeprefix(
        read_generation_prompt(Condition.BASELINE)
    )


def stored_text(condition: Condition) -> str:
    if condition is Condition.BASELINE:
        return read_generation_prompt(condition)
    return appended(condition)


@pytest.mark.parametrize(
    "condition", [pytest.param(condition, id=condition.value) for condition in Condition]
)
def test_every_prompt_keeps_the_study_text_byte_for_byte(condition: Condition) -> None:
    digest = hashlib.sha256(stored_text(condition).encode()).hexdigest()

    assert digest == PROMPT_SHA256[condition]


def test_the_passages_are_sent_as_a_python_list() -> None:
    prompt = generation_prompt("{context} | {query}", "q", ["it's", 'say "x"'])

    assert prompt == """["it's", 'say "x"'] | q"""
