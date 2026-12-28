from pathlib import Path

import pytest

from confabulation.genes import (
    Gene,
    GeneInfoError,
    gene_info_genes,
    name_clusters,
    represented,
)

GENES = (
    Gene(description="AKT serine/threonine kinase 1", symbol="AKT1"),
    Gene(description="ADAM metallopeptidase domain 17", symbol="ADAM17"),
    Gene(description="tumor protein p53", symbol="TP53"),
    Gene(description="ADAM metallopeptidase domain 10", symbol="ADAM10"),
    Gene(description="AKT serine/threonine kinase 2", symbol="AKT2"),
)
GENE_INFO = Path("gene_info")
HEADER = "#tax_id\tGeneID\tSymbol\tSynonyms\tdescription\ttype_of_gene\n"


def test_genes_whose_names_differ_only_in_digits_cluster_in_name_order() -> None:
    clusters = name_clusters(GENES)

    assert [[gene.symbol for gene in cluster] for cluster in clusters] == [
        ["ADAM17", "ADAM10"],
        ["AKT1", "AKT2"],
    ]


def test_a_cluster_keeps_only_genes_with_25_documents_and_needs_two() -> None:
    documents = {"ADAM17": 25, "ADAM10": 24, "AKT1": 100, "AKT2": 30}

    kept = represented(name_clusters(GENES), documents.__getitem__)

    assert kept == [["AKT1", "AKT2"]]


def test_gene_info_keeps_protein_coding_rows_as_genes() -> None:
    lines = [
        HEADER,
        "9606\t7157\tTP53\tBCC7|P53\ttumor protein p53\tprotein-coding\n",
        "9606\t10\tAKT1\t-\tAKT serine/threonine kinase 1\tprotein-coding\n",
        "9606\t11\tMIR21\t-\tmicroRNA 21\tncRNA\n",
    ]

    assert gene_info_genes(GENE_INFO, lines) == [
        Gene(description="tumor protein p53", symbol="TP53"),
        Gene(description="AKT serine/threonine kinase 1", symbol="AKT1"),
    ]


def test_a_symbol_is_the_text_before_aka_after_the_last_parenthesis() -> None:
    lines = [
        HEADER,
        "9606\t960\tIN blood group) (CD44 aka CDW44\t-\tCD44 molecule\tprotein-coding\n",
    ]

    assert gene_info_genes(GENE_INFO, lines) == [Gene(description="CD44 molecule", symbol="CD44")]


@pytest.mark.parametrize(
    ("lines", "line", "reason"),
    [
        pytest.param([], 1, "no header line", id="no header"),
        pytest.param(
            ["#tax_id\tSymbol\tdescription\n"],
            1,
            "the header has no column type_of_gene",
            id="a header without the gene type",
        ),
        pytest.param([HEADER, "9606\t7157\tTP53\n"], 2, "3 fields, 6 needed", id="a row cut short"),
    ],
)
def test_malformed_gene_info_is_refused_with_its_line(
    lines: list[str], line: int, reason: str
) -> None:
    with pytest.raises(GeneInfoError) as refusal:
        _ = gene_info_genes(GENE_INFO, lines)

    assert (refusal.value.path, refusal.value.line, refusal.value.reason) == (
        GENE_INFO,
        line,
        reason,
    )
