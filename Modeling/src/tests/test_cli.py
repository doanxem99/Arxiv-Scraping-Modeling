import json
from pathlib import Path

from arxiv_matcher.cli import main
from helpers import make_training_fixture

FIXTURES = Path(__file__).parent / "fixtures"


def _json_output(capsys):
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_dataset_command_creates_report_csv_and_prints_summary(tmp_path, capsys):
    output_dir = tmp_path / "dataset"
    code = main(
        [
            "dataset",
            "--papers-dir", str(FIXTURES / "papers"),
            "--bibtex-dir", str(FIXTURES / "papers"),
            "--labels", str(FIXTURES / "labels.json"),
            "--output-dir", str(output_dir),
        ]
    )

    assert code == 0
    summary = _json_output(capsys)
    assert summary["papers_seen"] == 1
    assert summary["papers_accepted"] == 1
    assert summary["training"]["positives"] == 2
    assert (output_dir / "dataset_report.json").is_file()
    assert (output_dir / "training_pairs.csv").is_file()


def test_evaluate_then_predict_emits_all_bibtex_keys(tmp_path, capsys):
    papers_dir, labels_path = make_training_fixture(tmp_path / "data", paper_count=8)
    output_dir = tmp_path / "output"

    code = main(
        [
            "evaluate",
            "--papers-dir", str(papers_dir),
            "--bibtex-dir", str(papers_dir),
            "--labels", str(labels_path),
            "--output-dir", str(output_dir),
        ]
    )
    assert code == 0
    eval_summary = _json_output(capsys)
    assert Path(eval_summary["metrics"]).is_file()
    artifact = Path(eval_summary["artifact"])
    assert artifact.is_file()

    bib_path = tmp_path / "predict.bib"
    fixture_bib = (FIXTURES / "papers" / "demo-2312-99999" / "refs.bib").read_text(
        encoding="utf-8"
    )
    bib_path.write_text(
        fixture_bib
        + "\n@article{unlabeled2022, title = {An Unlabeled Query About Retrieval}, year = {2022}}\n",
        encoding="utf-8",
    )

    code = main(
        [
            "predict",
            "--artifact", str(artifact),
            "--bib", str(bib_path),
            "--references", str(FIXTURES / "papers" / "demo-2312-99999" / "references.json"),
            "--top-k", "2",
        ]
    )

    assert code == 0
    predictions = _json_output(capsys)["predictions"]
    assert set(predictions) == {"smith2020demo", "lee2021graph", "unlabeled2022"}
    assert all(1 <= len(candidates) <= 2 for candidates in predictions.values())
    assert all(
        set(candidate) == {"arxiv_id", "score"}
        for candidates in predictions.values()
        for candidate in candidates
    )


def test_cli_reports_errors_with_nonzero_exit_code(tmp_path, capsys):
    code = main(
        [
            "predict",
            "--artifact", str(tmp_path / "missing.joblib"),
            "--bib", str(tmp_path / "missing.bib"),
            "--references", str(tmp_path / "missing.json"),
        ]
    )

    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err
    assert captured.out == ""


def test_predict_rejects_nonpositive_top_k(tmp_path, capsys):
    papers_dir, labels_path = make_training_fixture(tmp_path / "data", paper_count=8)
    output_dir = tmp_path / "output"
    assert main(
        [
            "evaluate",
            "--papers-dir", str(papers_dir),
            "--bibtex-dir", str(papers_dir),
            "--labels", str(labels_path),
            "--output-dir", str(output_dir),
        ]
    ) == 0
    capsys.readouterr()

    code = main(
        [
            "predict",
            "--artifact", str(output_dir / "model.joblib"),
            "--bib", str(FIXTURES / "papers" / "demo-2312-99999" / "refs.bib"),
            "--references", str(FIXTURES / "papers" / "demo-2312-99999" / "references.json"),
            "--top-k", "0",
        ]
    )

    captured = capsys.readouterr()
    assert code == 2
    assert "top_k" in captured.err
