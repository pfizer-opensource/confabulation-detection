import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Final

DOCUMENTS_MIN: Final = 25
CLUSTER_GENES_MIN: Final = 2
HEADER_PREFIX: Final = "#"
FIELD_SEPARATOR: Final = "\t"
SYMBOL_COLUMN: Final = "Symbol"
DESCRIPTION_COLUMN: Final = "description"
KIND_COLUMN: Final = "type_of_gene"
PROTEIN_CODING: Final = "protein-coding"
SYMBOL_PREFIX: Final = re.compile(r"^.*\(")
ALSO_KNOWN_AS: Final = " aka "


@dataclass(frozen=True, slots=True, kw_only=True)
class Gene:
    description: str
    symbol: str


def name_clusters(genes: Sequence[Gene]) -> list[list[Gene]]:
    digitless = [_without_digits(gene.description) for gene in genes]
    counts = Counter(digitless)
    shared = sorted(
        ((name, gene) for name, gene in zip(digitless, genes, strict=True) if 1 < counts[name]),
        key=lambda pair: pair[0],
    )
    return [
        [gene for _, gene in members] for _, members in groupby(shared, key=lambda pair: pair[0])
    ]


def _without_digits(name: str) -> str:
    return "".join(char for char in name if not char.isdigit())


def represented(
    clusters: Sequence[Sequence[Gene]], documents: Callable[[str], int]
) -> list[list[str]]:
    kept: list[list[str]] = []
    for cluster in clusters:
        symbols = [gene.symbol for gene in cluster if DOCUMENTS_MIN <= documents(gene.symbol)]
        if CLUSTER_GENES_MIN <= len(symbols):
            kept.append(symbols)
    return kept


def gene_info_genes(path: Path, lines: Sequence[str]) -> list[Gene]:
    if len(lines) == 0:
        raise GeneInfoError(path, 1, "no header line")
    header, *rows = lines
    columns = header.lstrip(HEADER_PREFIX).rstrip("\n").split(FIELD_SEPARATOR)
    needed = (SYMBOL_COLUMN, DESCRIPTION_COLUMN, KIND_COLUMN)
    absent = [column for column in needed if column not in columns]
    if 0 < len(absent):
        raise GeneInfoError(path, 1, f"the header has no column {', '.join(absent)}")
    symbol, description, kind = (columns.index(column) for column in needed)
    width = max(symbol, description, kind) + 1
    genes: list[Gene] = []
    for line_number, row in enumerate(rows, start=2):
        fields = row.rstrip("\n").split(FIELD_SEPARATOR)
        if len(fields) < width:
            raise GeneInfoError(path, line_number, f"{len(fields)} fields, {width} needed")
        if fields[kind] != PROTEIN_CODING:
            continue
        genes.append(Gene(description=fields[description], symbol=_bare_symbol(fields[symbol])))
    return genes


def _bare_symbol(listed: str) -> str:
    return SYMBOL_PREFIX.sub("", listed.split(ALSO_KNOWN_AS, maxsplit=1)[0])


class GeneInfoError(Exception):
    def __init__(self, path: Path, line: int, reason: str) -> None:
        super().__init__(f"{path}:{line}: {reason}")
        self.path: Path = path
        self.line: int = line
        self.reason: str = reason
