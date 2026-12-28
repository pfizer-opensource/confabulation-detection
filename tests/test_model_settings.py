import pytest
from pydantic import ValidationError

from confabulation.model_settings import TEMPERATURE_MAX, ModelSettings


@pytest.mark.parametrize(
    ("model", "temperature", "field"),
    [
        pytest.param("", 0.0, "model", id="no model name"),
        pytest.param("openai/m", -0.1, "temperature", id="a negative temperature"),
        pytest.param(
            "openai/m", TEMPERATURE_MAX + 0.1, "temperature", id="a temperature past the bound"
        ),
    ],
)
def test_settings_outside_their_bounds_are_refused(
    model: str, temperature: float, field: str
) -> None:
    with pytest.raises(ValidationError) as refusal:
        _ = ModelSettings(model=model, temperature=temperature, api_base=None, max_tokens=None)

    assert [error["loc"] for error in refusal.value.errors()] == [(field,)]
