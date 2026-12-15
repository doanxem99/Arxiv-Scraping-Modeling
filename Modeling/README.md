# ArXiv Reference Matching

`arxiv_matcher` matches BibTeX entries to arXiv references using validated parsing, pair features, and ranked retrieval.

## Layout

- `src/arxiv_matcher/`: supported Python package.
- `src/tests/`: unit, integration, fixture, and CLI tests.
- `src/*.ipynb`: historical course notebooks, not the supported runtime path.

## Setup and Test

Run from the repository root:

```bash
uv sync --extra dev
uv run pytest -q
uv run python -m arxiv_matcher --help
```

## Pipeline

1. `cleaning.py` parses BibTeX with `bibtexparser`, normalizes titles, authors, years, and arXiv IDs, and rejects invalid or oversized papers with a report.
2. `labels.py` loads manual labels only and reports unresolved labels with reasons.
3. `dataset.py` creates deterministic training pairs from manual positives and same-paper hard negatives.
4. `features.py` extracts seven pair features; TF-IDF is fit on training papers only.
5. `ranking.py` scores every BibTeX key against every reference.
6. `evaluation.py` splits by paper and computes MRR@5, Recall@1, Recall@5, and bootstrap confidence intervals.
7. `experiment.py` compares a TF-IDF cosine baseline against a Gradient Boosting reranker and saves `metrics.json` plus `model.joblib`.
8. `cli.py` exposes `dataset`, `evaluate`, and `predict` commands.

## CLI Commands

The 8-paper synthetic demo lives in `examples/demo/`. Run from the repository root:

```bash
uv run python -m arxiv_matcher dataset --papers-dir Modeling/examples/demo/papers --bibtex-dir Modeling/examples/demo/papers --labels Modeling/examples/demo/labels.json --output-dir Modeling/artifacts/demo-dataset
uv run python -m arxiv_matcher evaluate --papers-dir Modeling/examples/demo/papers --bibtex-dir Modeling/examples/demo/papers --labels Modeling/examples/demo/labels.json --output-dir Modeling/artifacts/demo-eval
uv run python -m arxiv_matcher predict --artifact Modeling/artifacts/demo-eval/model.joblib --bib Modeling/examples/demo/papers/2312-90000/refs.bib --references Modeling/examples/demo/papers/2312-90000/references.json --top-k 3
```

For real data, replace the demo paths with your dataset. The demo proves the workflow only; it is not a model-quality benchmark.

Input formats:

- `references.json`: object keyed by arXiv ID. Each value has `paper_title`, `authors`, and `submission_date`.
- `refs.bib`: BibTeX entries with non-empty keys and titles.
- Labels JSON: `manual_labels` list with `paper_id`, `bibtex_key`, and `arxiv_id`.

## Evaluation Rules

- Automatic labels are ignored.
- Papers are split into train/valid/test without overlap.
- At least 5 papers with resolved manual labels are required.
- Validation and test each need at least one resolved manual query.
- Missing or wrong-format labels are reported, not silently dropped.
- No model-quality metric is claimed here; run `evaluate` on clean scraped data for real numbers.

## Historical Notebooks

The Jupyter notebooks in `src/` document the original course exploration. They use old hardcoded paths, auto-generated labels, and invalid evaluation splits. Do not quote their metrics or use them as the runtime path.
