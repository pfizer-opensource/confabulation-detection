from typing import Final

import pytest
from pydantic import JsonValue, TypeAdapter

from reproduce.croissant import CROISSANT_FILE, croissant
from reproduce.figures import DRAWINGS, rendered
from reproduce.sections import built_tables
from reproduce.study import EXPECTED, ROOT, Table, read_study

JSON: Final = TypeAdapter[JsonValue](JsonValue)
SAVED_RELATIVE_TOLERANCE: Final = 1e-12


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "expected_file" in metafunc.fixturenames:
        metafunc.parametrize("expected_file", expected_files())


def expected_files() -> list[str]:
    return sorted(path.relative_to(EXPECTED).as_posix() for path in EXPECTED.glob("*/*.json"))


@pytest.fixture(scope="session")
def built() -> dict[str, Table]:
    return built_tables(read_study())


def test_every_expected_table_is_built(built: dict[str, Table]) -> None:
    assert sorted(f"{name}.json" for name in built) == expected_files()


def test_a_built_table_equals_its_saved_results(
    built: dict[str, Table], expected_file: str
) -> None:
    expected = Table.model_validate_json((EXPECTED / expected_file).read_bytes()).by_key()
    table = built[expected_file.removesuffix(".json")].by_key()

    assert {key: (row.key, row.printed) for key, row in table.items()} == {
        key: (row.key, row.printed) for key, row in expected.items()
    }
    for key, row in table.items():
        assert row.saved == pytest.approx(expected[key].saved, rel=SAVED_RELATIVE_TOLERANCE, abs=0)


@pytest.mark.parametrize("figure", DRAWINGS)
def test_a_figure_renders_to_the_same_bytes_twice(built: dict[str, Table], figure: str) -> None:
    draw = DRAWINGS[figure]

    assert rendered(draw(built)) == rendered(draw(built))


def test_the_croissant_file_describes_the_data_as_it_is() -> None:
    written = JSON.validate_json((ROOT / CROISSANT_FILE).read_bytes())

    assert written == croissant(), "data changed: run `mise run croissant`"
