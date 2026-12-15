import pytest

from arxiv_matcher.evaluation import (
    bootstrap_ci,
    evaluate_rankings,
    split_paper_ids,
)


def test_split_paper_ids_has_no_overlap():
    paper_ids = [f"paper-{index}" for index in range(8)]

    split = split_paper_ids(paper_ids, seed=42)

    groups = [set(split[name]) for name in ("train", "valid", "test")]
    assert all(groups)
    assert not (groups[0] & groups[1])
    assert not (groups[0] & groups[2])
    assert not (groups[1] & groups[2])
    assert set().union(*groups) == set(paper_ids)


def test_split_paper_ids_raises_for_fewer_than_five_papers():
    with pytest.raises(ValueError, match="at least 5"):
        split_paper_ids(["a", "b", "c", "d"])


def test_evaluate_rankings_computes_mrr_at_k_and_missing_zero():
    rankings = {
        "p1": {
            "q1": ["a1", "a2"],
            "q2": ["a3", "a2", "a1"],
            "q3": ["a1", "a2", "a3", "a4", "a5", "a6"],
        }
    }
    ground_truth = {"p1": {"q1": "a1", "q2": "a2", "q3": "a6"}}

    result = evaluate_rankings(rankings, ground_truth, k=5)

    assert result["n_queries"] == 3
    assert result["mrr_at_k"] == pytest.approx(0.5)
    assert result["recall_at_1"] == pytest.approx(1 / 3)
    assert result["recall_at_k"] == pytest.approx(2 / 3)
    assert len(result["mrr_at_k_ci"]) == 2


def test_evaluate_rankings_scores_missing_prediction_as_zero():
    result = evaluate_rankings({}, {"p1": {"q1": "a1"}}, k=5)

    assert result["mrr_at_k"] == 0.0
    assert result["n_queries"] == 1


def test_bootstrap_ci_is_deterministic_and_bounded():
    values = [1.0, 0.5, 0.0, 1.0, 0.25]
    first = bootstrap_ci(values, n_resamples=100, seed=42)
    second = bootstrap_ci(values, n_resamples=100, seed=42)

    assert first == second
    assert 0.0 <= first[0] <= first[1] <= 1.0
