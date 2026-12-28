from collections.abc import Callable, Mapping, Sequence

from confabulation.replies import MalformedReplyError


class Model:
    def __init__(self, answer: Callable[[str], str]) -> None:
        self.answer: Callable[[str], str] = answer
        self.prompts: list[str] = []

    async def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer(prompt)

    def asked(self, kind: str) -> list[str]:
        return [prompt for prompt in self.prompts if prompt.startswith(f"{kind} ")]


def scripted(replies: Sequence[str]) -> Model:
    pending = list(replies)
    return Model(lambda _prompt: pending.pop(0))


def by_kind(replies: Mapping[str, Sequence[str]]) -> Model:
    pending = {kind: list(kind_replies) for kind, kind_replies in replies.items()}
    return Model(lambda prompt: pending[prompt.split(" ", 1)[0]].pop(0))


def last_reason(refusal: MalformedReplyError) -> str:
    cause = refusal.__cause__
    assert isinstance(cause, MalformedReplyError), cause
    return cause.reason
