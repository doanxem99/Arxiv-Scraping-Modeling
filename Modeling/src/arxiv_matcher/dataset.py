import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from arxiv_matcher.cleaning import normalize_arxiv_id
from arxiv_matcher.labels import load_manual_labels, resolve_labels

COLUMNS = ["paper_id", "bibtex_key", "arxiv_id", "label"]


def load_cleaned_papers(cleaned_dir: Path) -> dict[str, dict[str, Any]]:
    papers: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(cleaned_dir).glob("*/cleaned_data.json")):
        paper = json.loads(path.read_text(encoding="utf-8"))
        papers[str(paper.get("paper_id", path.parent.name))] = paper
    return papers


def build_training_table(
    cleaned_dir: Path,
    labels_path: Path,
    output_csv: Path,
    negative_ratio: float = 2.0,
    seed: int = 42,
) -> dict[str, Any]:
    papers = load_cleaned_papers(cleaned_dir)
    labels = load_manual_labels(labels_path)
    resolved, unresolved = resolve_labels(labels, papers)
    positives = [
        {
            "paper_id": row["paper_id"],
            "bibtex_key": row["bibtex_key"],
            "arxiv_id": row["arxiv_id"],
            "label": 1,
        }
        for row in resolved
    ]

    matched_refs: dict[str, set[str]] = defaultdict(set)
    for row in positives:
        matched_refs[row["paper_id"]].add(normalize_arxiv_id(row["arxiv_id"]))

    candidates: set[tuple[str, str, str]] = set()
    for row in positives:
        paper = papers[row["paper_id"]]
        for ref in paper.get("references_cleaned", []):
            if normalize_arxiv_id(ref["arxiv_id"]) in matched_refs[row["paper_id"]]:
                continue
            candidates.add((row["paper_id"], row["bibtex_key"], ref["arxiv_id"]))

    ordered_candidates = sorted(candidates)
    target = int(len(positives) * negative_ratio)
    rng = np.random.default_rng(seed)
    if ordered_candidates and target > 0:
        order = rng.permutation(len(ordered_candidates))[:target]
        negatives = [
            {
                "paper_id": ordered_candidates[index][0],
                "bibtex_key": ordered_candidates[index][1],
                "arxiv_id": ordered_candidates[index][2],
                "label": 0,
            }
            for index in order
        ]
    else:
        negatives = []

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = positives + negatives
    pd.DataFrame(rows, columns=COLUMNS).to_csv(output_csv, index=False)
    return {
        "positives": len(positives),
        "negatives": len(negatives),
        "unresolved": unresolved,
        "papers_covered": len({row["paper_id"] for row in positives}),
    }
