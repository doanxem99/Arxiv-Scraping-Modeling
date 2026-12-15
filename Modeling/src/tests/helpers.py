import json
from pathlib import Path


def unique_token(paper_id: str) -> str:
    return "unique" + paper_id.replace("-", "").lower()


def make_training_fixture(
    root: Path, paper_count: int = 6, include_unmatched: bool = True
) -> tuple[Path, Path]:
    """Create deterministic synthetic papers with manual labels and hard negatives."""
    papers_dir = root / "papers"
    manual_labels = []
    automatic_labels = []
    for index in range(paper_count):
        paper_id = f"2312-{90000 + index}"
        paper_dir = papers_dir / paper_id
        paper_dir.mkdir(parents=True, exist_ok=True)
        token = unique_token(paper_id)
        year = 2020 + index
        first_ref = f"2001-{10000 + index}"
        second_ref = f"2002-{10000 + index}"
        unmatched_ref = f"2003-{10000 + index}"
        references = {
            first_ref: {
                "paper_title": f"Neural Retrieval Paper {index} {token} Alpha",
                "authors": [f"Alice Smith {index}"],
                "submission_date": f"{year}-01-01",
            },
            second_ref: {
                "paper_title": f"Graph Matching Study {index} Topic{index} Beta",
                "authors": [f"Bob Lee {index}"],
                "submission_date": f"{year}-01-01",
            },
        }
        if include_unmatched:
            references[unmatched_ref] = {
                "paper_title": f"Unrelated Background Work {index} Gamma Share",
                "authors": [f"Carol Brown {index}"],
                "submission_date": f"{year}-01-01",
            }
        (paper_dir / "references.json").write_text(
            json.dumps(references, indent=2), encoding="utf-8"
        )
        bibtex = f"""@article{{matchA{index},
  title = {{Neural Retrieval Paper {index} {token} Alpha}},
  author = {{Smith, Alice}},
  year = {{{year}}}
}}

@article{{matchB{index},
  title = {{Graph Matching Study {index} Topic{index} Beta}},
  author = {{Lee, Bob}},
  year = {{{year}}}
}}

@article{{unlabeled{index},
  title = {{Unlabeled Query Without Reference {index}}},
  author = {{Nobody, Nemo}},
  year = {{{year}}}
}}
"""
        (paper_dir / "refs.bib").write_text(bibtex, encoding="utf-8")
        manual_labels.append(
            {
                "paper_id": paper_id,
                "bibtex_key": f"matchA{index}",
                "arxiv_id": first_ref.replace("-", ".") if index % 2 == 0 else first_ref,
            }
        )
        manual_labels.append(
            {
                "paper_id": paper_id,
                "bibtex_key": f"matchB{index}",
                "arxiv_id": second_ref,
            }
        )
        if include_unmatched:
            automatic_labels.append(
                {
                    "paper_id": paper_id,
                    "bibtex_key": f"unlabeled{index}",
                    "arxiv_id": unmatched_ref,
                }
            )
    labels_path = root / "labels.json"
    labels_path.write_text(
        json.dumps(
            {"manual_labels": manual_labels, "automatic_labels": automatic_labels},
            indent=2,
        ),
        encoding="utf-8",
    )
    return papers_dir, labels_path
