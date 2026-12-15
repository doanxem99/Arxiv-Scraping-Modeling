import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from arxiv_matcher.cleaning import normalize_arxiv_id
from arxiv_matcher.dataset import load_cleaned_papers
from arxiv_matcher.evaluation import evaluate_rankings, split_paper_ids
from arxiv_matcher.features import (
    FEATURE_NAMES,
    extract_pair_features,
    fit_feature_extractor,
)
from arxiv_matcher.labels import load_manual_labels, resolve_labels
from arxiv_matcher.ranking import rank_paper

TFIDF_FEATURE_INDEX = FEATURE_NAMES.index("tfidf_title_cosine")


def _ground_truth(
    paper_ids: list[str], resolved: list[dict[str, Any]]
) -> dict[str, dict[str, str]]:
    query_map: dict[str, dict[str, str]] = defaultdict(dict)
    for row in resolved:
        if row["paper_id"] in paper_ids:
            query_map[row["paper_id"]][row["bibtex_key"]] = row["arxiv_id"]
    return dict(query_map)


def _baseline_rankings(
    papers: dict[str, dict[str, Any]],
    paper_ids: list[str],
    extractor,
) -> dict[str, dict[str, list[str]]]:
    rankings: dict[str, dict[str, list[str]]] = {}
    for paper_id in paper_ids:
        paper = papers[paper_id]
        references = paper.get("references_cleaned", [])
        predictions: dict[str, list[str]] = {}
        for bib in paper.get("bibtex_cleaned", []):
            scored = [
                (
                    ref["arxiv_id"],
                    extract_pair_features(bib, ref, extractor)[TFIDF_FEATURE_INDEX],
                )
                for ref in references
            ]
            scored.sort(key=lambda item: (-item[1], item[0]))
            predictions[bib["original_key"]] = [arxiv_id for arxiv_id, _ in scored]
        rankings[paper_id] = predictions
    return rankings


def _model_rankings(
    papers: dict[str, dict[str, Any]],
    paper_ids: list[str],
    model,
    extractor,
) -> dict[str, dict[str, list[str]]]:
    rankings: dict[str, dict[str, list[str]]] = {}
    for paper_id in paper_ids:
        ranked = rank_paper(papers[paper_id], model, extractor)
        rankings[paper_id] = {
            key: [candidate["arxiv_id"] for candidate in candidates]
            for key, candidates in ranked.items()
        }
    return rankings


def train_and_evaluate(
    cleaned_dir: Path,
    labels_path: Path,
    output_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    papers = load_cleaned_papers(cleaned_dir)
    labels = load_manual_labels(labels_path)
    resolved, _ = resolve_labels(labels, papers)
    if not resolved:
        raise ValueError("No resolved manual labels are available for evaluation")

    labeled_paper_ids = sorted({row["paper_id"] for row in resolved})
    split = split_paper_ids(labeled_paper_ids, seed=seed)
    ground_truth = {
        name: _ground_truth(split[name], resolved)
        for name in ("train", "valid", "test")
    }
    for split_name in ("valid", "test"):
        if not any(ground_truth[split_name].values()):
            raise ValueError(f"{split_name} split has no resolved manual-label queries")

    train_ids = set(split["train"])
    train_rows = [row for row in resolved if row["paper_id"] in train_ids]
    positives: list[tuple[dict[str, Any], dict[str, Any]]] = []
    matched_refs: dict[str, set[str]] = defaultdict(set)
    for row in train_rows:
        paper = papers[row["paper_id"]]
        bib = next(
            (entry for entry in paper["bibtex_cleaned"] if entry["original_key"] == row["bibtex_key"]),
            None,
        )
        ref = next(
            (item for item in paper["references_cleaned"] if item["arxiv_id"] == row["arxiv_id"]),
            None,
        )
        if bib is None or ref is None:
            continue
        positives.append((bib, ref))
        matched_refs[row["paper_id"]].add(normalize_arxiv_id(row["arxiv_id"]))

    candidate_negatives: dict[tuple[str, str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for row in sorted(train_rows, key=lambda item: (item["paper_id"], item["bibtex_key"])):
        paper = papers[row["paper_id"]]
        bib = next(
            (entry for entry in paper["bibtex_cleaned"] if entry["original_key"] == row["bibtex_key"]),
            None,
        )
        if bib is None:
            continue
        for ref in paper["references_cleaned"]:
            if normalize_arxiv_id(ref["arxiv_id"]) in matched_refs[row["paper_id"]]:
                continue
            key = (row["paper_id"], row["bibtex_key"], ref["arxiv_id"])
            candidate_negatives[key] = (bib, ref)

    if not positives:
        raise ValueError("Training data requires positive pairs")
    if not candidate_negatives:
        raise ValueError("Training data requires both positive and negative pairs")

    rng = np.random.default_rng(seed)
    ordered_keys = sorted(candidate_negatives)
    negative_count = min(len(ordered_keys), int(len(positives) * 2.0))
    chosen = rng.permutation(len(ordered_keys))[:negative_count]
    negatives = [candidate_negatives[ordered_keys[index]] for index in chosen]

    training_papers = {paper_id: papers[paper_id] for paper_id in split["train"]}
    extractor = fit_feature_extractor(training_papers)
    training_pairs = positives + negatives
    features = [extract_pair_features(bib, ref, extractor) for bib, ref in training_pairs]
    target = [1] * len(positives) + [0] * len(negatives)
    model = GradientBoostingClassifier(
        n_estimators=100, max_depth=3, random_state=seed
    )
    model.fit(features, target)

    metrics_by_split: dict[str, dict[str, Any]] = {}
    for split_name in ("valid", "test"):
        paper_ids = split[split_name]
        baseline = _baseline_rankings(papers, paper_ids, extractor)
        reranked = _model_rankings(papers, paper_ids, model, extractor)
        metrics_by_split[split_name] = {
            "baseline": evaluate_rankings(baseline, ground_truth[split_name], k=5),
            "reranker": evaluate_rankings(reranked, ground_truth[split_name], k=5),
        }

    metrics = {
        "seed": seed,
        "feature_names": list(FEATURE_NAMES),
        "splits": {
            name: {
                "papers": split[name],
                "n_papers": len(split[name]),
                "n_queries": sum(len(queries) for queries in ground_truth[name].values()),
            }
            for name in ("train", "valid", "test")
        },
        "training": {
            "positives": len(positives),
            "negatives": len(negatives),
        },
        "metrics": metrics_by_split,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    joblib.dump({"model": model, "feature_extractor": extractor}, output_dir / "model.joblib")
    return metrics
