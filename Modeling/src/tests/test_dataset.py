from pathlib import Path

import pandas as pd

from arxiv_matcher.cleaning import build_clean_dataset
from arxiv_matcher.dataset import build_training_table

FIXTURES = Path(__file__).parent / "fixtures"


def test_build_training_table_uses_manual_positives_and_hard_negatives(tmp_path):
    cleaned_dir = tmp_path / "cleaned"
    build_clean_dataset(FIXTURES / "papers", FIXTURES / "papers", cleaned_dir)

    first_csv = tmp_path / "first.csv"
    second_csv = tmp_path / "second.csv"
    summary = build_training_table(
        cleaned_dir, FIXTURES / "labels.json", first_csv, seed=7
    )
    build_training_table(cleaned_dir, FIXTURES / "labels.json", second_csv, seed=7)

    rows = pd.read_csv(first_csv)
    assert summary["positives"] == 2
    assert summary["negatives"] == 2
    assert summary["papers_covered"] == 1
    assert len(summary["unresolved"]) == 3
    assert list(rows.columns) == ["paper_id", "bibtex_key", "arxiv_id", "label"]
    assert sorted(rows["label"].tolist()) == [0, 0, 1, 1]
    assert first_csv.read_text(encoding="utf-8") == second_csv.read_text(encoding="utf-8")
    positives = set(
        zip(
            rows.loc[rows["label"] == 1, "bibtex_key"],
            rows.loc[rows["label"] == 1, "arxiv_id"],
        )
    )
    negatives = set(
        zip(
            rows.loc[rows["label"] == 0, "bibtex_key"],
            rows.loc[rows["label"] == 0, "arxiv_id"],
        )
    )
    assert positives.isdisjoint(negatives)
    assert negatives == {
        ("smith2020demo", "2304-02051"),
        ("lee2021graph", "2304-02051"),
    }
