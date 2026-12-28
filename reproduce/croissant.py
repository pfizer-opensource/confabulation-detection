import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, assert_never

from pydantic import JsonValue

from confabulation.dataset import (
    GRADES_PER_STATEMENT,
    REVIEWS_MAX,
    Review,
    read_json_lines,
    read_questions,
)
from confabulation.files import write_atomically
from reproduce.study import DATA, QUESTIONS_FILE, REVIEWS_FILE, ROOT

CROISSANT_FILE: Final = Path("croissant.json")
DATA_DIRECTORY: Final = DATA.relative_to(ROOT)
RUNS_PATTERN: Final = "answers/*/*.jsonl"
VERSION: Final = "1.0.0"
FORMATS: Final = {".jsonl": "application/jsonlines", ".json": "application/json"}
CONTEXT: Final[dict[str, JsonValue]] = {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "citeAs": "cr:citeAs",
    "column": "cr:column",
    "conformsTo": "dct:conformsTo",
    "cr": "http://mlcommons.org/croissant/",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/",
    "equivalentProperty": "cr:equivalentProperty",
    "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract",
    "field": "cr:field",
    "fileObject": "cr:fileObject",
    "fileProperty": "cr:fileProperty",
    "fileSet": "cr:fileSet",
    "format": "cr:format",
    "includes": "cr:includes",
    "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath",
    "key": "cr:key",
    "md5": "cr:md5",
    "parentField": "cr:parentField",
    "path": "cr:path",
    "recordSet": "cr:recordSet",
    "references": "cr:references",
    "regex": "cr:regex",
    "repeated": "cr:repeated",
    "replace": "cr:replace",
    "samplingRate": "cr:samplingRate",
    "sc": "https://schema.org/",
    "separator": "cr:separator",
    "source": "cr:source",
    "subField": "cr:subField",
    "transform": "cr:transform",
    "prov": "http://www.w3.org/ns/prov#",
}
CITATION: Final = (
    "@article{simhi2026confabulation, title={Detecting and Mitigating Confabulation in Long-Form "
    "Biomedical Summaries}, author={Simhi, Adi and Haklay, Tal and Verma, Vineet and Robarts, "
    "Dakota and Noy, Karin and Khanna, Mayur and Hsueh, Pei-Yun Sabrina and Belinkov, Yonatan "
    "and Luuk, Hendrik}, year={2026}}"
)
REPOSITORY: Final = "https://github.com/pfizer-opensource/confabulation-detection"
AUTHORS: Final = (
    "Adi Simhi",
    "Tal Haklay",
    "Vineet Verma",
    "Dakota Robarts",
    "Karin Noy",
    "Mayur Khanna",
    "Pei-Yun Sabrina Hsueh",
    "Yonatan Belinkov",
    "Hendrik Luuk",
)
CANDIDATE_GENE_SYMBOLS: Final = 1_008


class DataType(StrEnum):
    TEXT = "sc:Text"
    INTEGER = "sc:Integer"
    FLOAT = "sc:Float"
    BOOLEAN = "sc:Boolean"


@dataclass(frozen=True, slots=True, kw_only=True)
class Leaf:
    name: str
    description: str
    data_type: DataType
    repeated: bool = False
    json_path: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Group:
    name: str
    description: str
    parts: tuple[Field, ...]


type Field = Leaf | Group


@dataclass(frozen=True, slots=True, kw_only=True)
class RecordTable:
    description: str
    pattern: str
    fields: tuple[Field, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class DatasetCounts:
    questions: int
    reviews: int
    runs: int


def heads(name: str, description: str) -> Group:
    return Group(
        name=name,
        description=description,
        parts=(
            Leaf(name="layer", description="Layer.", data_type=DataType.INTEGER, json_path="$[0]"),
            Leaf(
                name="head",
                description="Head in its layer.",
                data_type=DataType.INTEGER,
                json_path="$[1]",
            ),
        ),
    )


STATEMENT_PARTS: Final = (
    Leaf(
        name="chars",
        description="Length of the stripped statement text.",
        data_type=DataType.INTEGER,
    ),
    Leaf(
        name="extracted_chars",
        description="Length of the statement text as extracted, whitespace included.",
        data_type=DataType.INTEGER,
    ),
    Leaf(
        name="repeat_of",
        description="Index of the first statement with the same normalized text, if any.",
        data_type=DataType.INTEGER,
    ),
    Leaf(
        name="grades",
        description=(
            f"Support grade from each of the {GRADES_PER_STATEMENT} best-matching passages."
        ),
        data_type=DataType.TEXT,
        repeated=True,
    ),
    Leaf(
        name="evaluable",
        description="Evaluability verdict; null when not judged.",
        data_type=DataType.BOOLEAN,
    ),
)
CLAIM_PARTS: Final = (
    Leaf(
        name="statement", description="Index of the judged statement.", data_type=DataType.INTEGER
    ),
    Leaf(name="outcome", description="faithful or unfaithful.", data_type=DataType.TEXT),
    Leaf(
        name="subtype",
        description="Confabulation subtype of an unfaithful claim.",
        data_type=DataType.TEXT,
    ),
    Leaf(
        name="unwarranted_deduction",
        description="Potentially-unwarranted-deduction flag of an unfaithful claim.",
        data_type=DataType.BOOLEAN,
    ),
    Leaf(
        name="misinformation_type",
        description="The faithfulness judge's misinformation type.",
        data_type=DataType.TEXT,
    ),
)
SUBTYPE: Final = Leaf(name="subtype", description="Confabulation subtype.", data_type=DataType.TEXT)
DEDUCTION: Final = Leaf(
    name="unwarranted_deduction",
    description="Potentially-unwarranted-deduction flag.",
    data_type=DataType.BOOLEAN,
)
TASK: Final = Leaf(name="task", description="Subtyping case id.", data_type=DataType.TEXT)
QUESTION: Final = Leaf(name="question", description="Question id.", data_type=DataType.INTEGER)
RUNS: Final = RecordTable(
    description="Labels of one run's answers: one model, one prompt condition.",
    pattern=RUNS_PATTERN,
    fields=(
        QUESTION,
        Leaf(
            name="chars",
            description="Length of the answer text in characters, whitespace included.",
            data_type=DataType.INTEGER,
        ),
        Group(
            name="statements",
            description="The answer's statements, in order.",
            parts=STATEMENT_PARTS,
        ),
        Group(
            name="claims",
            description="Faithfulness claims on the evaluable flagged statements.",
            parts=CLAIM_PARTS,
        ),
    ),
)
REVIEW_FIELDS: Final = (
    Leaf(name="task", description="Review task id.", data_type=DataType.TEXT),
    Leaf(name="sample", description="five_passage or forty_passage.", data_type=DataType.TEXT),
    Leaf(name="model", description="Model that wrote the answer.", data_type=DataType.TEXT),
    QUESTION,
    Leaf(name="judge", description="The faithfulness judge's outcome.", data_type=DataType.TEXT),
    Leaf(name="evaluable", description="Evaluability verdict.", data_type=DataType.BOOLEAN),
    Leaf(
        name="ratings",
        description="The two reviewers' labels.",
        data_type=DataType.TEXT,
        repeated=True,
    ),
    Leaf(name="design_cell", description="Sampling stratum.", data_type=DataType.TEXT),
    Leaf(
        name="inclusion_probability",
        description="Probability that the statement was sampled.",
        data_type=DataType.FLOAT,
    ),
)
SUBTYPING_TABLES: Final = (
    RecordTable(
        description="Reference subtype of each case.",
        pattern="subtyping/*/reference.jsonl",
        fields=(TASK, SUBTYPE, DEDUCTION),
    ),
    RecordTable(
        description="The subtyper's assignment for each case, per repeat.",
        pattern="subtyping/*/assignments.jsonl",
        fields=(
            TASK,
            Leaf(name="repeat", description="Repeat number.", data_type=DataType.INTEGER),
            SUBTYPE,
            DEDUCTION,
        ),
    ),
)
ABLATION_TABLES: Final = (
    RecordTable(
        description="Outcome of ablating each attention head, per statement.",
        pattern="ablation/*/statements.jsonl",
        fields=(
            QUESTION,
            Leaf(name="verdict", description="faithful or unfaithful.", data_type=DataType.TEXT),
            Leaf(
                name="subtype", description="Subtype of an unfaithful one.", data_type=DataType.TEXT
            ),
            heads("missing", "Heads with no continuation."),
            heads("changed", "Heads whose ablation changed the text."),
            heads("flipped", "Heads whose ablation flipped the verdict; null when not judged."),
        ),
    ),
    RecordTable(
        description="Attention-pattern hit rates of the tested heads, copied from the paper.",
        pattern="ablation/*/attention-patterns.jsonl",
        fields=(
            Leaf(
                name="head",
                description="The tested head as [layer, head in its layer].",
                data_type=DataType.INTEGER,
                repeated=True,
            ),
            Leaf(name="induction", description="Induction hit rate, %.", data_type=DataType.FLOAT),
            Leaf(
                name="duplicate_token",
                description="Duplicate-token hit rate, %.",
                data_type=DataType.FLOAT,
            ),
            Leaf(
                name="previous_token",
                description="Previous-token hit rate, %.",
                data_type=DataType.FLOAT,
            ),
        ),
    ),
)


def main() -> None:
    document = croissant()
    serialized = json.dumps(document, indent=2)
    write_atomically(ROOT / CROISSANT_FILE, f"{serialized}\n".encode())


def croissant() -> dict[str, JsonValue]:
    files = sorted(path.relative_to(ROOT) for path in DATA.rglob("*") if path.suffix in FORMATS)
    counts = DatasetCounts(
        questions=len(read_questions(DATA / QUESTIONS_FILE).value),
        reviews=len(read_json_lines(DATA / REVIEWS_FILE, Review, lines_max=REVIEWS_MAX)),
        runs=sum(path.relative_to(DATA_DIRECTORY).full_match(RUNS_PATTERN) for path in files),
    )
    tables = record_tables(counts)
    return {
        "@context": CONTEXT,
        "@type": "sc:Dataset",
        "name": "confabulation-detection",
        "description": (
            "Labels behind 'Detecting and Mitigating Confabulation in Long-Form Biomedical "
            "Summaries': statement screening, evaluability and faithfulness verdicts, "
            "confabulation subtypes, human reviews and attention-head ablation outcomes for "
            f"{counts.runs} runs of Llama 3.1 8B, Qwen3 8B and Gemini 3.5 Flash answering gene "
            "questions."
        ),
        "conformsTo": "http://mlcommons.org/croissant/1.1",
        "url": REPOSITORY,
        "creator": [{"@type": "sc:Person", "name": author} for author in AUTHORS],
        "citeAs": CITATION,
        "license": "https://www.apache.org/licenses/LICENSE-2.0",
        "version": VERSION,
        **responsible_ai(counts),
        "distribution": [file_object(path) for path in files],
        "recordSet": [
            record_set(table, path)
            for path in files
            for table in tables
            if path.relative_to(DATA_DIRECTORY).full_match(table.pattern)
        ],
    }


def record_tables(counts: DatasetCounts) -> tuple[RecordTable, ...]:
    return (
        RecordTable(
            description=f"The {counts.questions:,} gene questions.",
            pattern=QUESTIONS_FILE,
            fields=(
                Leaf(name="id", description="Question id.", data_type=DataType.INTEGER),
                Leaf(name="text", description="The question as asked.", data_type=DataType.TEXT),
            ),
        ),
        RUNS,
        RecordTable(
            description=(
                f"Two human reviewers' labels on {counts.reviews} statements, with sampling "
                "weights."
            ),
            pattern=REVIEWS_FILE,
            fields=REVIEW_FIELDS,
        ),
        *SUBTYPING_TABLES,
        *ABLATION_TABLES,
    )


def responsible_ai(counts: DatasetCounts) -> dict[str, JsonValue]:
    return {
        "rai:dataUseCases": (
            "Reproducing the paper's tables and figures; benchmarking confabulation detectors and "
            "mitigation prompts on biomedical retrieval-augmented answers."
        ),
        "rai:dataLimitations": (
            "Labels only. The answers, statements, judge rationales and retrieved passages are "
            "not included, because the passages come from a licensed literature corpus and model "
            "text can copy them. Statements are described by length, repeat and grades. All "
            "questions concern human gene targets; the labels come from automated judges, "
            f"checked on {counts.reviews} statements by human reviewers."
        ),
        "rai:dataBiases": (
            f"Questions are drawn from {CANDIDATE_GENE_SYMBOLS:,} gene symbols chosen for "
            "literature coverage, so well-studied genes dominate. Evaluability and faithfulness "
            "labels come from a single judge model."
        ),
        "rai:dataSocialImpact": (
            "The labels describe how answers about biomedical literature fail. They are not "
            "medical advice."
        ),
        "rai:personalSensitiveInformation": (
            "None. Reviewer labels carry no reviewer identity, rationale or timing."
        ),
        "rai:hasSyntheticData": True,
    }


def file_object(path: Path) -> JsonValue:
    return {
        "@type": "cr:FileObject",
        "@id": path.as_posix(),
        "name": path.as_posix(),
        "contentUrl": path.as_posix(),
        "encodingFormat": FORMATS[path.suffix],
        "sha256": hashlib.sha256((ROOT / path).read_bytes()).hexdigest(),
    }


def record_set(table: RecordTable, path: Path) -> JsonValue:
    name = path.relative_to(DATA_DIRECTORY).with_suffix("").as_posix()
    return {
        "@type": "cr:RecordSet",
        "@id": name,
        "name": name,
        "description": table.description,
        "field": [described(name, path, field, None) for field in table.fields],
    }


def described(prefix: str, path: Path, field: Field, parent: Group | None) -> JsonValue:
    identifier = f"{prefix}/{field.name}"
    column = field.name if parent is None else parent.name
    extract: dict[str, JsonValue] = {"column": column}
    source: dict[str, JsonValue] = {"fileObject": {"@id": path.as_posix()}, "extract": extract}
    if parent is not None:
        source["transform"] = {"jsonPath": json_path(field)}
    description: dict[str, JsonValue] = {
        "@type": "cr:Field",
        "@id": identifier,
        "name": field.name,
        "description": field.description,
        "source": source,
    }
    match field:
        case Leaf():
            description["dataType"] = str(field.data_type)
            if field.repeated:
                description["repeated"] = True
        case Group():
            description["repeated"] = True
            description["subField"] = [
                described(identifier, path, part, field) for part in field.parts
            ]
        case _:
            assert_never(field)
    return description


def json_path(part: Field) -> str:
    match part:
        case Leaf(json_path=str() as path):
            return path
        case Leaf() | Group():
            return part.name


if __name__ == "__main__":
    main()
