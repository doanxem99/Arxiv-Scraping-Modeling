import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from arxiv_matcher.cleaning import normalize_arxiv_id


@dataclass(frozen=True)
class Label:
    paper_id: str
    bibtex_key: str
    arxiv_id: str


def load_manual_labels(path: Path) -> list[Label]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = []
    for row in data.get("manual_labels", []):
        arxiv_id = row.get("arxiv_id")
        if not arxiv_id:
            continue
        labels.append(
            Label(
                paper_id=str(row.get("paper_id", "")),
                bibtex_key=str(row.get("bibtex_key", "")),
                arxiv_id=str(arxiv_id),
            )
        )
    return labels


def resolve_labels(
    labels: list[Label], cleaned_papers: Mapping[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bib_keys = {
        paper_id: {entry["original_key"] for entry in paper.get("bibtex_cleaned", [])}
        for paper_id, paper in cleaned_papers.items()
    }
    ref_ids = {
        paper_id: {
            normalize_arxiv_id(ref["arxiv_id"]): ref["arxiv_id"]
            for ref in paper.get("references_cleaned", [])
        }
        for paper_id, paper in cleaned_papers.items()
    }

    resolved: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for label in labels:
        reason = None
        raw_ref_id = None
        if label.paper_id not in cleaned_papers:
            reason = "missing_paper"
        elif label.bibtex_key not in bib_keys[label.paper_id]:
            reason = "missing_bibtex_key"
        else:
            raw_ref_id = ref_ids[label.paper_id].get(normalize_arxiv_id(label.arxiv_id))
            if raw_ref_id is None:
                reason = "missing_reference"

        if reason:
            unresolved.append(
                {
                    "paper_id": label.paper_id,
                    "bibtex_key": label.bibtex_key,
                    "arxiv_id": label.arxiv_id,
                    "reason": reason,
                }
            )
            continue

        key = (label.paper_id, label.bibtex_key, raw_ref_id)
        if key in seen:
            continue
        seen.add(key)
        resolved.append(
            {
                "paper_id": label.paper_id,
                "bibtex_key": label.bibtex_key,
                "arxiv_id": raw_ref_id,
                "label": 1,
            }
        )
    return resolved, unresolved
