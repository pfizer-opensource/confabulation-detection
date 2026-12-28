import math

from confabulation.matching import (
    MATCHES_PER_STATEMENT,
    PassagePosition,
    matched_passages,
    tiled_passages,
)

PASSAGES = (
    "TP53 binds DNA at response elements and activates transcription of CDKN1A.",
    "BRCA1 repairs double-strand breaks through homologous recombination.",
    "EGFR signalling drives proliferation in epithelial tumours.",
    "MYC amplification is common in Burkitt lymphoma.",
    "KRAS mutations activate the MAPK pathway.",
    "PTEN loss raises PI3K pathway activity.",
)


def test_a_statement_copied_from_a_passage_ranks_that_passage_first() -> None:
    matches = matched_passages("BRCA1 repairs double-strand breaks", tiled_passages(PASSAGES))

    assert matches[0].passage == PassagePosition(1)


def test_a_statement_matches_at_most_five_passages() -> None:
    matches = matched_passages("BRCA1 repairs double-strand breaks", tiled_passages(PASSAGES))

    assert len(matches) == MATCHES_PER_STATEMENT


def test_matches_come_back_by_falling_score() -> None:
    matches = matched_passages("BRCA1 repairs double-strand breaks", tiled_passages(PASSAGES))

    assert [match.score for match in matches] == sorted(
        (match.score for match in matches), reverse=True
    )


def test_a_statement_shorter_than_a_tile_keeps_the_retrieval_order() -> None:
    matches = matched_passages("TP53", tiled_passages(PASSAGES))

    assert [match.passage for match in matches] == [PassagePosition(i) for i in range(5)]
    assert [match.score for match in matches] == [0.0] * 5


def test_fewer_passages_than_matches_returns_every_passage() -> None:
    matches = matched_passages("KRAS mutations", tiled_passages(PASSAGES[:2]))

    assert sorted(match.passage for match in matches) == [PassagePosition(0), PassagePosition(1)]


def test_a_repeated_tile_counts_at_most_three_times() -> None:
    passages = tiled_passages(["a" * 12 + "b", "bbbbbbb"])

    idf = math.log(3 / 2) / math.log(10)
    assert passages.weights[0] == {"aaaaaa": 3 / 4 * idf, "aaaaab": 1 / 4 * idf}


def test_surrounding_whitespace_does_not_change_a_passage() -> None:
    padded = tiled_passages([f"\n  {passage} \t" for passage in PASSAGES])

    assert padded == tiled_passages(PASSAGES)


def test_a_short_gap_between_matches_keeps_part_of_the_gain() -> None:
    passages = tiled_passages(
        [
            "ABCDEFG" + "ab" + "HIJKLMN" + "cdefghijklmn",
            "ABCDEFG" + "abcdefghijklmn" + "HIJKLMN",
            "z",
        ]
    )

    short_gap, long_gap, _ = matched_passages("ABCDEFG HIJKLMN", passages)

    assert short_gap.passage == PassagePosition(0)
    assert long_gap.score < short_gap.score


def test_a_passage_holding_the_statement_whole_outscores_one_holding_its_words_apart() -> None:
    passages = tiled_passages(["xxxx homologous recombination xxxx", "homologous qq recombination"])

    (first, second) = matched_passages("homologous recombination", passages)

    assert first.passage == PassagePosition(0)
    assert second.score < first.score
