import json
import shutil
from pathlib import Path

import pytest

import arxiv_matcher.cleaning as cleaning_module
from arxiv_matcher.cleaning import (
    DataValidationError,
    build_clean_dataset,
    load_references,
    normalize_arxiv_id,
    parse_bibtex_file,
)

FIXTURES = Path(__file__).parent / "fixtures" / "papers"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("arXiv:1801.08186v2", "180108186"),
        ("1801.08186", "180108186"),
        ("1801-08186", "180108186"),
    ],
)
def test_normalize_arxiv_id_matches_mixed_formats(value, expected):
    assert normalize_arxiv_id(value) == expected


def test_parse_bibtex_cleans_nested_brace_title():
    entries = parse_bibtex_file(FIXTURES / "demo-2312-99999" / "refs.bib")

    assert [entry["original_key"] for entry in entries] == [
        "smith2020demo",
        "lee2021graph",
    ]
    assert "Nested" in entries[0]["title_original"]
    assert entries[0]["title_cleaned"] == "a nested title about retrieval"
    assert entries[0]["year"] == 2020


def test_parse_bibtex_rejects_too_many_entries(tmp_path):
    path = tmp_path / "large.bib"
    entries = "\n".join(
        f"@article{{k{i}, title = {{Title {i}}}, year = {{2020}}}}" for i in range(3)
    )
    path.write_text(entries, encoding="utf-8")

    with pytest.raises(DataValidationError, match="exceeds"):
        parse_bibtex_file(path, max_entries=2)


def test_parse_bibtex_tolerates_undefined_string_macro(tmp_path):
    path = tmp_path / "macros.bib"
    path.write_text(
        "@inproceedings{icml2020, title = {A Paper About Macros}, booktitle = icml, year = {2020}}",
        encoding="utf-8",
    )

    entries = parse_bibtex_file(path)

    assert len(entries) == 1
    assert entries[0]["original_key"] == "icml2020"
    assert entries[0]["title_original"] == "A Paper About Macros"


def test_parse_bibtex_rejects_oversized_file_before_parsing(tmp_path, monkeypatch):
    path = tmp_path / "huge.bib"
    path.write_text(
        "\n".join(f"@article{{k{i}, title = {{Title {i}}}}}" for i in range(3)),
        encoding="utf-8",
    )

    def fail_parser(_):
        raise AssertionError("bibtexparser should not run for oversized files")

    monkeypatch.setattr(cleaning_module, "_load_bibtex_entries", fail_parser)

    with pytest.raises(DataValidationError, match="exceeds"):
        parse_bibtex_file(path, max_entries=2)


def test_parse_bibtex_rejects_missing_title(tmp_path):
    path = tmp_path / "bad.bib"
    path.write_text("@article{nokey, author = {Nobody}, year = {2020}}", encoding="utf-8")

    with pytest.raises(DataValidationError, match="title"):
        parse_bibtex_file(path)


def test_load_references_rejects_empty_file(tmp_path):
    path = tmp_path / "references.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(DataValidationError, match="empty"):
        load_references(path)


def test_build_clean_dataset_reports_invalid_paper(tmp_path):
    papers_dir = tmp_path / "papers"
    shutil.copytree(FIXTURES / "demo-2312-99999", papers_dir / "demo-2312-99999")
    bad_dir = papers_dir / "bad-paper"
    bad_dir.mkdir(parents=True)
    (bad_dir / "references.json").write_text(
        json.dumps(
            {
                "1801-08186": {
                    "paper_title": "A Valid Reference",
                    "authors": ["Alice Smith"],
                    "submission_date": "2020-01-01",
                }
            }
        ),
        encoding="utf-8",
    )
    (bad_dir / "refs.bib").write_text(
        "@article{bad, author = {No Title}, year = {2020}}", encoding="utf-8"
    )

    output_dir = tmp_path / "cleaned"
    report = build_clean_dataset(papers_dir, papers_dir, output_dir)

    assert report["papers_seen"] == 2
    assert report["papers_accepted"] == 1
    assert report["papers_rejected"] == 1
    assert report["issues"][0]["paper_id"] == "bad-paper"
    assert report["issues"][0]["reason"] == "invalid_bibtex"
    assert (output_dir / "dataset_report.json").exists()
    assert (output_dir / "demo-2312-99999" / "cleaned_data.json").exists()
    assert not (output_dir / "bad-paper" / "cleaned_data.json").exists()
