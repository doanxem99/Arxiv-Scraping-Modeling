# ArXiv Scraping and Citation Matching

Tools for collecting arXiv papers and matching BibTeX citations to arXiv references.

The repository has two runnable parts:

- `Scraping/`: harvests arXiv metadata, downloads LaTeX sources, and extracts references through Semantic Scholar.
- `Modeling/`: provides the `arxiv_matcher` Python package and CLI for validated parsing, leakage-free evaluation, and ranked citation prediction.

The original Jupyter notebooks remain in `Modeling/src/` as historical course analysis. The supported runtime path is the CLI and package.

## Quick Start

Prerequisites: Python 3.11 or newer and `uv`.

```bash
uv sync --extra dev
uv run pytest -q
uv run python -m arxiv_matcher --help
```

## Environment Variables

The scraper does not require an API key. `.env.example` lists the variables; it is not loaded automatically.

By default `REFERENCE_SOURCE=auto` uses OpenAlex when no Semantic Scholar key is set, and falls back from Semantic Scholar to OpenAlex when the key is rejected, rate-limited, or returns no references. Set `REFERENCE_SOURCE=openalex` to force no-key mode. Optionally set `OPENALEX_MAILTO` to your contact email for OpenAlex requests.

Bash or zsh:

```bash
export REFERENCE_SOURCE=openalex
export OPENALEX_MAILTO="you@example.com"
```

If you have a Semantic Scholar key, keep the default auto mode:

```bash
export SEMANTIC_SCHOLAR_API_KEY="your-key"
export REFERENCE_SOURCE=auto
```

Security note: an earlier commit contained a hardcoded API key. It was removed from the current tree and the notebooks that contained it were deleted. The old key must be revoked by the repository owner, and old git history still contains it.

## Citation Matcher CLI

The matcher expects this input layout per paper:

- `papers/<paper_id>/references.json`: mapping from arXiv ID to reference fields (`paper_title`, `authors`, `submission_date`).
- `bibtex/<paper_id>/refs.bib`: BibTeX entries for the citing paper. The demo keeps both files in the same folder, so `--papers-dir` and `--bibtex-dir` point to the same path.
- A labels file with a `manual_labels` list using `paper_id`, `bibtex_key`, and `arxiv_id`. `automatic_labels` are ignored.

### Build a Dataset

`Modeling/examples/demo/` contains a small synthetic 8-paper dataset for trying the full workflow. It proves the commands work; it is not a model-quality benchmark.

```bash
uv run python -m arxiv_matcher dataset --papers-dir Modeling/examples/demo/papers --bibtex-dir Modeling/examples/demo/papers --labels Modeling/examples/demo/labels.json --output-dir Modeling/artifacts/demo-dataset
```

Outputs under `--output-dir`:

- `<paper_id>/cleaned_data.json`: cleaned BibTeX entries and references for accepted papers.
- `dataset_report.json`: accepted and rejected paper counts with rejection reasons.
- `training_pairs.csv`: manual-label positives and deterministic same-paper negatives.

Invalid papers are rejected and reported. Papers above `--max-entries` (default `500`) are rejected instead of silently dominating the dataset.

### Evaluate

```bash
uv run python -m arxiv_matcher evaluate --papers-dir Modeling/examples/demo/papers --bibtex-dir Modeling/examples/demo/papers --labels Modeling/examples/demo/labels.json --output-dir Modeling/artifacts/demo-eval
```

For real data, replace the demo paths with your dataset. Evaluation requires at least 5 papers with resolved manual labels. It splits by paper, fits TF-IDF on training papers only, and writes `cleaned/`, `metrics.json`, and `model.joblib` under `--output-dir`.

`metrics.json` reports validation and test results for:

- `baseline`: candidate ranking by TF-IDF title cosine similarity.
- `reranker`: Gradient Boosting classifier using seven pair features.

Each result includes MRR@5, Recall@1, Recall@5, query count, and a bootstrap confidence interval for MRR@5. Automatic labels are never used for training, validation, or test queries.

### Predict

```bash
uv run python -m arxiv_matcher predict --artifact Modeling/artifacts/demo-eval/model.joblib --bib Modeling/examples/demo/papers/2312-90000/refs.bib --references Modeling/examples/demo/papers/2312-90000/references.json --top-k 3
```

The command prints JSON with ranked candidates for every BibTeX key in `--bib`, including keys that have no ground-truth label.

## Scraper

```bash
uv run python Scraping/src/main.py
```

Configuration lives in `Scraping/src/config.py` (arXiv ID ranges, API delays, batch sizes). The scraper modules are in `Scraping/src/lib/`. Scraped data, checkpoints, and logs are not committed.

Live scraping is not covered by automated tests because it depends on external APIs and network access.

## Tests

```bash
uv run pytest -q
```

CI runs the same command on every pull request. Tests use synthetic fixtures and never call arXiv or Semantic Scholar.

## Known Limitations

- No scraped corpus, trained model, or verified model-quality metric is committed. Previous README metrics came from an invalid evaluation and must not be reused.
- Notebooks under `Modeling/src/` are historical and contain old machine-specific paths and outputs.
- OpenAlex only keeps references with arXiv IDs, so coverage is smaller than Semantic Scholar for non-arXiv references.
- The scraper's live API behavior and download edge cases are not integration-tested.
- Default parsing cap is 500 BibTeX entries per paper; raise `--max-entries` only for trusted data.
- The old exposed API key still exists in git history and must be rotated.

## License

See `LICENSE`.
