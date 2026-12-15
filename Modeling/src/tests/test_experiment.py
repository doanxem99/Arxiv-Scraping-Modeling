import json

import joblib
import pytest

from arxiv_matcher.cleaning import build_clean_dataset
from arxiv_matcher.experiment import train_and_evaluate
from helpers import make_training_fixture, unique_token


def _prepare(tmp_path, paper_count=8, include_unmatched=True):
    papers_dir, labels_path = make_training_fixture(
        tmp_path, paper_count=paper_count, include_unmatched=include_unmatched
    )
    cleaned_dir = tmp_path / "cleaned"
    build_clean_dataset(papers_dir, papers_dir, cleaned_dir)
    return cleaned_dir, labels_path


def test_train_and_evaluate_reports_baseline_and_reranker_without_leakage(tmp_path):
    cleaned_dir, labels_path = _prepare(tmp_path)
    output_dir = tmp_path / "output"

    metrics = train_and_evaluate(cleaned_dir, labels_path, output_dir, seed=42)

    assert (output_dir / "metrics.json").is_file()
    assert (output_dir / "model.joblib").is_file()
    for split in ("valid", "test"):
        assert metrics["metrics"][split]["baseline"]["n_queries"] == 2
        assert metrics["metrics"][split]["reranker"]["n_queries"] == 2
        for method in ("baseline", "reranker"):
            result = metrics["metrics"][split][method]
            assert 0.0 <= result["mrr_at_k"] <= 1.0
            assert len(result["mrr_at_k_ci"]) == 2
    assert json.loads((output_dir / "metrics.json").read_text(encoding="utf-8")) == metrics

    artifact = joblib.load(output_dir / "model.joblib")
    vocabulary = artifact["feature_extractor"].vectorizer.vocabulary_
    for paper_id in metrics["splits"]["test"]["papers"]:
        assert unique_token(paper_id) not in vocabulary


def test_train_and_evaluate_ignores_automatic_labels(tmp_path):
    cleaned_dir, labels_path = _prepare(tmp_path)
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    assert len(data["automatic_labels"]) == 8

    metrics = train_and_evaluate(cleaned_dir, labels_path, tmp_path / "output", seed=42)

    assert metrics["splits"]["test"]["n_queries"] == 2
    assert metrics["metrics"]["test"]["reranker"]["n_queries"] == 2


def test_train_and_evaluate_raises_when_training_has_no_negatives(tmp_path):
    cleaned_dir, labels_path = _prepare(tmp_path, paper_count=5, include_unmatched=False)

    with pytest.raises(ValueError, match="negative"):
        train_and_evaluate(cleaned_dir, labels_path, tmp_path / "output", seed=42)
