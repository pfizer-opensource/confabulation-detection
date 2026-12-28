from collections.abc import Callable
from typing import Final

from reproduce import ablation, detection, mitigation, subtyping, validation
from reproduce.study import Study, Table

SECTIONS: Final[dict[str, Callable[[Study], list[Table]]]] = {
    "detection": detection.tables,
    "subtyping": subtyping.tables,
    "mitigation": mitigation.tables,
    "validation": validation.tables,
    "ablation": ablation.tables,
}
OVERALL_MITIGATION_FIGURE: Final = f"mitigation/{mitigation.OVERALL_FIGURE}"
PER_TYPE_FIGURE: Final = f"mitigation/{mitigation.PER_TYPE_FIGURE}"
SINGLE_RULE_FIGURE: Final = f"mitigation/{mitigation.SINGLE_RULE_FIGURE}"
HEAD_ABLATION_FIGURE: Final = f"ablation/{ablation.HEAD_ABLATION_FIGURE}"
SUBTYPE_RANK_FIGURE: Final = f"ablation/{ablation.SUBTYPE_RANK_FIGURE}"


def built_tables(study: Study) -> dict[str, Table]:
    return {
        f"{section}/{table.name}": table
        for section, tables in SECTIONS.items()
        for table in tables(study)
    }
