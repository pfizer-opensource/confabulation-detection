import argparse
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Final, get_args

from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo

STAGE_FIELD: Final = "stage"
POSITIONAL_FIELD: Final = "directory"
GROUP_SEPARATOR: Final = "."


def parsed_arguments[Command: BaseModel](
    prog: str,
    commands: Sequence[type[Command]],
    arguments: Sequence[str],
    *,
    defaults: Mapping[str, str],
    descriptions: Mapping[str, str],
) -> Command:
    parser = argparse.ArgumentParser(prog=prog)
    subcommands = parser.add_subparsers(dest=STAGE_FIELD, required=True)
    by_name = {subcommand_name(command): command for command in commands}
    assert len(by_name) == len(commands), f"{prog}: two commands share a stage"
    for name, command in by_name.items():
        add_flags(subcommands.add_parser(name), command, defaults, descriptions)
    namespace: dict[str, object] = vars(parser.parse_args(arguments))
    stage = namespace[STAGE_FIELD]
    assert isinstance(stage, str), f"argparse gave the stage {stage!r}"
    try:
        return by_name[stage].model_validate(grouped(namespace))
    except ValidationError as error:
        parser.error(str(error))


def subcommand_name(command: type[BaseModel]) -> str:
    stages: tuple[object, ...] = get_args(command.model_fields[STAGE_FIELD].annotation)
    match stages:
        case (str() as stage,):
            return stage
        case _:
            raise AssertionError(f"{command.__name__}.{STAGE_FIELD} is not one literal: {stages}")


def add_flags(
    parser: argparse.ArgumentParser,
    command: type[BaseModel],
    defaults: Mapping[str, str],
    descriptions: Mapping[str, str],
) -> None:
    for name, field in command.model_fields.items():
        if name == STAGE_FIELD:
            continue
        if name == POSITIONAL_FIELD:
            _ = parser.add_argument(name, help=description(descriptions, name))
            continue
        group = field.annotation
        if isinstance(group, type) and issubclass(group, BaseModel):
            for inner, inner_field in group.model_fields.items():
                names = (inner, f"{name}{GROUP_SEPARATOR}{inner}")
                add_flag(parser, names, inner_field, defaults, descriptions)
            continue
        add_flag(parser, (name, name), field, defaults, descriptions)


def description(descriptions: Mapping[str, str], name: str) -> str:
    found = descriptions.get(name)
    assert found is not None, f"the flag {name} has no help text"
    return found


def add_flag(
    parser: argparse.ArgumentParser,
    names: tuple[str, str],
    field: FieldInfo,
    defaults: Mapping[str, str],
    descriptions: Mapping[str, str],
) -> None:
    name, destination = names
    default = defaults.get(name)
    annotation = field.annotation
    choices = (
        [member.value for member in annotation]
        if isinstance(annotation, type) and issubclass(annotation, StrEnum)
        else None
    )
    _ = parser.add_argument(
        f"--{name.replace('_', '-')}",
        dest=destination,
        metavar=name.upper(),
        required=field.is_required() and default is None,
        default=default,
        choices=choices,
        help=description(descriptions, name),
    )


def grouped(namespace: Mapping[str, object]) -> dict[str, object]:
    fields: dict[str, object] = {}
    groups: dict[str, dict[str, object]] = {}
    for destination, value in namespace.items():
        group, separator, name = destination.partition(GROUP_SEPARATOR)
        if separator == "":
            fields[destination] = value
        else:
            groups.setdefault(group, {})[name] = value
    return {**fields, **groups}
