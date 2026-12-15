# Repository Improvement Implementation Document

**Goal:** Make the arXiv scraping and citation-matching repository secure, runnable, honestly evaluated, and usable through a CLI.

**Plan:** `docs/superpowers/plans/2026-12-15-repo-improvement-roadmap.md`

## Files and Responsibilities

- Root config/CI: `pyproject.toml`, `uv.lock`, `.env.example`, `.github/workflows/ci.yml` own environment, dependencies, tests, and CI.
- Scraper baseline: `Scraping/src/config.py`, `Scraping/src/lib/*.py`, `Scraping/src/main.py` own scraping; `Scraping/src/tests/` owns import/secret tests.
- Matcher package: `Modeling/src/arxiv_matcher/{cleaning,labels,dataset,features,ranking,evaluation,experiment,cli,__main__}.py` owns parsing, datasets, features, evaluation, and CLI.
- Matcher tests/fixtures: `Modeling/src/tests/` owns unit and integration tests; committed fixtures are synthetic.
- Docs: root and subproject READMEs document verified commands and limitations.

## Interfaces

Interfaces follow `docs/superpowers/plans/2026-12-15-repo-improvement-roadmap.md` exactly for `config`, `cleaning`, `labels`, `dataset`, `features`, `ranking`, `evaluation`, `experiment`, and `cli`.

## Tasks

- PR 1: restore scraper modules and remove hardcoded secret; bootstrap test `test_scraper_bootstrap.py`; `uv run pytest Scraping/src/tests -q`.
- PR 2: validated cleaning, label resolution, training table; tests under `Modeling/src/tests`; `uv run pytest Modeling/src/tests -q`.
- PR 3: leakage-free features, ranking, evaluation, experiment; tests under `Modeling/src/tests`; `uv run pytest -q`.
- PR 4: CLI, docs rewrite, verification; `uv run python -m arxiv_matcher --help`; `uv run pytest -q`.

## Verification

- `uv sync --extra dev`
- `uv run pytest -q` passes.
- `uv run python -m arxiv_matcher --help` exits 0.
- Each PR branch pushed, PR opened with `gh`, CI green, squash-merged, branch deleted.

## Progress

- PR 1 merged: scraper modules restored from `main_500.ipynb`; key read from environment; notebooks removed; `uv` setup and CI added. Tests: 2 passed.
- PR 2 implemented: `cleaning.py` uses `bibtexparser` with 500-entry default cap and per-paper validation report; `labels.py` resolves manual labels across ID formats and reports missing keys/references; `dataset.py` writes deterministic manual-positive plus hard-negative tables. Tests: 10 passed.
- Review decisions: kept `title_original` brace-preserving while cleaned fields are normalized; rejected papers remove stale `cleaned_data.json` to avoid reuse.

## Accepted Risks / Shortcut Limits

- Git history still contains the exposed key; owner must revoke it. Removing it from the current tree does not invalidate the leaked credential.
- Committed fixtures are synthetic and small; they prove workflow correctness, not model quality. Real metrics require a clean rerun on scraped papers.
- The existing notebooks remain as historical analysis; the tested package plus CLI is the supported runtime path.
