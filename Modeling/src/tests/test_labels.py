import json
from pathlib import Path

from arxiv_matcher.cleaning import build_clean_dataset
from arxiv_matcher.labels import load_manual_labels, resolve_labels

FIXTURES = Path(__file__).parent / "fixtures"


def test_resolve_labels_uses_only_manual_labels_and_normalizes_ids(tmp_path):
    cleaned_dir = tmp_path / "cleaned"
    build_clean_dataset(FIXTURES / "papers", FIXTURES / "papers", cleaned_dir)
    papers = {
        "demo-2312-99999": json.loads(
            (cleaned_dir / "demo-2312-99999" / "cleaned_data.json").read_text(
                encoding="utf-8"
            )
        )
    }

    labels = load_manual_labels(FIXTURES / "labels.json")
    resolved, unresolved = resolve_labels(labels, papers)

    assert len(labels) == 5
    assert {(row["bibtex_key"], row["arxiv_id"]) for row in resolved} == {
        ("smith2020demo", "1801-08186"),
        ("lee2021graph", "2103-00020"),
    }
    assert sorted(row["reason"] for row in unresolved) == [
        "missing_bibtex_key",
        "missing_paper",
        "missing_reference",
    ]
