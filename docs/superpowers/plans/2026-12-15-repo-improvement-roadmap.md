# Repository Improvement Roadmap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the course project into a secure, reproducible, honestly evaluated arXiv citation-matching tool through four independently mergeable pull requests.

**Architecture:** Restore the scraper from the generator notebooks into real Python modules, then add a small `arxiv_matcher` package under `Modeling/src` that owns parsing, dataset construction, feature extraction, ranking evaluation, and CLI output. Notebooks are not the runtime path. Tests use local fixtures and never touch the network.

**Tech Stack:** Python 3.11+, `uv`, `pytest`, `arxiv`, `requests`, `psutil`, `bibtexparser`, `numpy`, `pandas`, `scikit-learn`, `joblib`.

**Spec:** Repository review findings from 2026-12-15, summarized below.

## Problem Statement

- `Scraping/src/config.py` contains a public API key; the same key is embedded in three scraper notebooks.
- `.gitignore` ignores `lib/`, so `Scraping/src/lib/` is absent and `main.py` cannot import its modules. The sources exist in `Scraping/src/main_500.ipynb`.
- `Modeling/src/requirements.txt` contains local `file:///home/task...` paths, and `3_3_Construct_Submission_Folder.ipynb` hardcodes `/mnt/d/...`.
- `1_Hierarchical_Parsing-Standardization.ipynb` produces papers with 78,023 BibTeX entries, so parsing needs explicit validation.
- `2_2_Data_Labeling.ipynb` creates 7,451 automatic labels with the same title/author/year signals later used as model features, making evaluation circular.
- `2_3_Feature_Engineer.ipynb` trains only on 6 manually labeled papers, fits TF-IDF on all samples, and ignores automatic labels despite counting them.
- `2_4_Data_Modeling-Evaluation.ipynb` evaluates on 2 test papers, has a single-class validation set, and ranks only BibTeX keys already present in ground truth.
- README metrics (MRR@5 `0.8729`, rank-1 `80%`) do not match stored output (MRR@5 `0.7711`, rank-1 `64.6%`).

## Global Constraints

- Python `>=3.11`; manage environment with root `pyproject.toml` and `uv.lock`.
- Tests must not use the network; use `tmp_path` and committed small fixtures.
- No secret values in source, fixtures, tests, logs, or PR bodies.
- No automatic labels in validation or test data.
- Fit vectorizers and scalers on training papers only.
- Split data by `paper_id`; never split pairs from one paper across partitions.
- Use fixed `seed=42` for every random or split operation.
- All output paths come from CLI arguments or `Path(__file__)`; no machine-specific absolute paths.
- Each PR is one branch from `main`, one pull request, squash-merged into `main`, then deleted.
- Existing README claims are not quoted in new docs until reproduced by a committed run.

## Review Focus

- Malformed or oversized `.bib` files: a paper with more than `500` entries is rejected with a report row, not silently truncated or allowed to dominate the dataset.
- Mixed arXiv ID formats: `arXiv:1801.08186v2`, `1801.08186`, and `1801-08186` resolve to one candidate ID.
- Unlabeled BibTeX keys: prediction returns ranked candidates for every key in the input `.bib`, not only keys present in labels.
- Paper leakage: a paper ID appears in exactly one of train/valid/test, and validation/test titles never contribute to TF-IDF vocabulary.
- Missing or single-class evaluation data: commands fail with a clear `ValueError`/exit code instead of reporting misleading `0.0` or `NaN` metrics.

---

## PR 1: Secure and Runnable Baseline

**Branch:** `chore/secure-runnable-baseline`

**Files:**
- Modify: `.gitignore`
- Modify: `Scraping/src/config.py`
- Create: `Scraping/src/lib/__init__.py`
- Create: `Scraping/src/lib/statistics_tracker.py`
- Create: `Scraping/src/lib/paper_organizer.py`
- Create: `Scraping/src/lib/source_identifier.py`
- Create: `Scraping/src/lib/reference_extractor.py`
- Create: `Scraping/src/lib/source_downloader.py`
- Create: `Scraping/src/lib/metadata_updater.py`
- Delete: `Scraping/src/main.ipynb`, `Scraping/src/main_500.ipynb`, `Scraping/src/main_5000.ipynb`
- Create: `Scraping/src/tests/test_scraper_bootstrap.py`
- Create: `pyproject.toml`, `uv.lock`, `.env.example`, `.github/workflows/ci.yml`
- Create: `docs/superpowers/plans/2026-12-15-repo-improvement-roadmap.md` (this file)

**Interfaces:**
- `config.SEMANTIC_SCHOLAR_API_KEY: str` read with `os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")`.
- `reference_extractor.ReferenceExtractor` sends `x-api-key` only when the key is non-empty.
- `main.py` remains the scraper entry point and imports all six `lib` modules successfully.

### Task 1: Restore scraper modules and remove embedded secret

- [ ] **Step 1: Write the failing bootstrap test**

`Scraping/src/tests/test_scraper_bootstrap.py`:
```python
import importlib
import re
from pathlib import Path

def test_scraper_modules_import_and_config_reads_env(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-key")
    import config
    importlib.reload(config)
    assert config.SEMANTIC_SCHOLAR_API_KEY == "test-key"
    for name in [
        "lib.statistics_tracker", "lib.paper_organizer", "lib.source_identifier",
        "lib.reference_extractor", "lib.source_downloader", "lib.metadata_updater",
    ]:
        importlib.import_module(name)

def test_no_hardcoded_semantic_scholar_key():
    root = Path(__file__).resolve().parents[3]
    pattern = r'SEMANTIC_KEY_API\s*=\s*["\'][A-Za-z0-9]{20,}["\']'
    for path in root.rglob("*"):
        if path.is_file() and ".git" not in path.parts and path.suffix in {".py", ".ipynb", ".md", ".yaml"}:
            assert not re.search(pattern, path.read_text(encoding="utf-8", errors="ignore")), path
```

- [ ] **Step 2: Run test and verify failure**

Run: `uv run pytest Scraping/src/tests/test_scraper_bootstrap.py -q`
Expected: FAIL because `lib` modules and `config.SEMANTIC_SCHOLAR_API_KEY` are missing.

- [ ] **Step 3: Extract module sources from `main_500.ipynb`**

Copy each `%%writefile lib/<name>.py` cell body into `Scraping/src/lib/<name>.py`, omit the magic first line, add an empty `__init__.py`. Remove `lib/` and `lib64/` ignore patterns or negate `Scraping/src/lib/**` in `.gitignore`; also ignore `.venv/`, `.pytest_cache/`, `Scraping/src/data/papers/`, `Scraping/src/data/temp/`, and `Scraping/src/logs/`.

- [ ] **Step 4: Move key to environment**

In `Scraping/src/config.py`, replace the literal with `SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")`. In `reference_extractor.py`, keep the existing header structure and omit `x-api-key` when the value is empty. Add `.env.example` with `SEMANTIC_SCHOLAR_API_KEY=`. Delete the three scraper notebooks after extraction.

- [ ] **Step 5: Add project metadata and CI**

Create root `pyproject.toml` with dependencies `arxiv>=2.3.0`, `requests>=2.32.0`, `psutil>=7.0.0`, `bibtexparser>=1.4,<2`, `numpy>=2.0`, `pandas>=2.2`, `scikit-learn>=1.5`, `scipy>=1.13`, `joblib>=1.4`; optional extra `dev` includes `pytest>=8.0`. Set `[tool.pytest.ini_options] pythonpath = ["Scraping/src", "Modeling/src"]` and `testpaths = ["Scraping/src/tests", "Modeling/src/tests"]`. Generate `uv.lock`. Add GitHub Actions workflow running `uv sync --extra dev` and `uv run pytest -q`.

- [ ] **Step 6: Verify and commit**

Run: `uv sync --extra dev` then `uv run pytest Scraping/src/tests -q`
Expected: all tests pass; no network calls.
Commit: `chore: restore scraper modules and remove hardcoded secret`

### Task 2: Open and merge PR 1

- [ ] Run `git switch -c chore/secure-runnable-baseline`, commit, push, create PR titled `chore: restore runnable scraper and remove hardcoded secret`, wait for CI, then `gh pr merge --squash --delete-branch`. Switch back to `main` and pull before PR 2.
- [ ] PR body must state: the exposed key must be revoked by the repository owner even though it was removed from the current tree.

---

## PR 2: Validated Parsing and Dataset Building

**Branch:** `feat/validated-dataset`

**Files:**
- Create: `Modeling/src/arxiv_matcher/__init__.py`
- Create: `Modeling/src/arxiv_matcher/cleaning.py`
- Create: `Modeling/src/arxiv_matcher/labels.py`
- Create: `Modeling/src/arxiv_matcher/dataset.py`
- Create: `Modeling/src/tests/fixtures/papers/demo-2312-99999/refs.bib`
- Create: `Modeling/src/tests/fixtures/papers/demo-2312-99999/references.json`
- Create: `Modeling/src/tests/fixtures/labels.json`
- Create: `Modeling/src/tests/test_cleaning.py`, `test_labels.py`, `test_dataset.py`

**Interfaces:**
- `cleaning.normalize_arxiv_id(value: str) -> str` returns lowercase alphanumeric form with `arXiv:` prefix and version suffix removed.
- `cleaning.parse_bibtex_file(path: Path, max_entries: int = 500) -> list[dict]` returns cleaned BibTeX entries; raises `DataValidationError` when `max_entries` is exceeded, no entries exist, or any entry lacks a non-empty title.
- `cleaning.load_references(path: Path) -> list[dict]` returns cleaned references; raises `DataValidationError` when the file is missing or empty.
- `cleaning.build_clean_dataset(papers_dir: Path, bibtex_dir: Path, output_dir: Path, max_entries: int = 500) -> dict` writes `output_dir/<paper_id>/cleaned_data.json` for valid papers and `output_dir/dataset_report.json` with `papers_seen`, `papers_accepted`, `papers_rejected`, `issues`.
- `labels.load_manual_labels(path: Path) -> list[Label]` reads only `manual_labels` from the existing ground-truth JSON shape.
- `labels.resolve_labels(labels, cleaned_papers) -> tuple[list[dict], list[dict]]` returns matched label rows and unresolved rows with a reason (`missing_paper`, `missing_bibtex_key`, `missing_reference`).
- `dataset.build_training_table(cleaned_dir: Path, labels_path: Path, output_csv: Path, negative_ratio: float = 2.0, seed: int = 42) -> dict` writes `paper_id,bibtex_key,arxiv_id,label` rows using resolved manual positives and deterministic same-paper hard negatives; returns counts and unresolved reasons.

### Task 1: Cleaning and validation

- [ ] **Step 1: Write failing tests**

Cover: mixed ID normalization (`arXiv:1801.08186v2`, `1801.08186`, `1801-08186` -> `180108186`), nested-brace title parsing, rejection above `max_entries`, rejection on missing title, empty references rejection, and a report row containing paper ID and reason.
Fixture `refs.bib` has two valid entries with one nested-brace title; `references.json` has two references keyed by `1801.08186` and `2103.00020`.

- [ ] **Step 2: Implement `cleaning.py`**

Use `bibtexparser.loads` for parsing and validate before cleaning. Reuse existing stop-word and author-normalization behavior for the cleaned fields expected by later features: `original_key`, `title_original`, `title_cleaned`, `title_no_stopwords`, `author_normalized`, `author_last_names`, `year`, and for references `arxiv_id`, title fields, `author_normalized`, `author_last_names`, `year`.

`helpers.make_training_fixture(root: Path, paper_count: int = 6) -> tuple[Path, Path]` creates `root/papers/<paper_id>/{refs.bib,references.json}` and `root/labels.json` with deterministic synthetic entries. Every paper has at least one manual label, one BibTeX key without a label, and one reference that matches no label; titles share some tokens and differ across paper IDs. It returns `(papers_dir, labels_path)`; `bibtex_dir == papers_dir` is acceptable because each paper folder contains `refs.bib`.

- [ ] **Step 3: Verify**

Run: `uv run pytest Modeling/src/tests/test_cleaning.py -q`
Expected: PASS.

### Task 2: Labels and training table

- [ ] **Step 1: Write failing tests**

Cover: automatic labels are ignored; labels with compact ID `1801-08186` resolve to reference key `1801.08186`; missing keys and missing references appear in unresolved output; same paper is used for negatives; negatives never equal resolved positives; same seed gives identical CSV; positive count equals resolved positives.

- [ ] **Step 2: Implement `labels.py` and `dataset.py`**

`build_training_table` loads each valid `cleaned_data.json`, resolves manual labels, samples up to `int(negative_ratio * positive_count)` negatives from each paper's non-matched references, shuffles with `numpy.random.default_rng(seed)`, and writes sorted-by-input rows. Return `{"positives": int, "negatives": int, "unresolved": list[dict], "papers_covered": int}`.

- [ ] **Step 3: Verify and commit**

Run: `uv run pytest Modeling/src/tests -q`
Expected: PASS.
Commit: `feat: add validated parsing and manual-label dataset builder`

### Task 3: Open and merge PR 2

- [ ] Branch from updated `main`, push, open PR titled `feat: rebuild validated parsing and manual-label dataset builder`, wait for CI, squash-merge, delete branch, update `main`.

---

## PR 3: Leakage-Free Ranking Evaluation

**Branch:** `feat/honest-evaluation`

**Files:**
- Create: `Modeling/src/arxiv_matcher/features.py`
- Create: `Modeling/src/arxiv_matcher/ranking.py`
- Create: `Modeling/src/arxiv_matcher/evaluation.py`
- Create: `Modeling/src/arxiv_matcher/experiment.py`
- Create: `Modeling/src/tests/test_features.py`, `test_ranking.py`, `test_evaluation.py`, `test_experiment.py`
- Create: `Modeling/src/tests/helpers.py` for deterministic synthetic paper fixtures used by experiment and CLI tests

**Interfaces:**
- `features.FEATURE_NAMES: tuple[str, ...]` equals `("title_similarity_original", "title_similarity_cleaned", "title_similarity_nostopwords", "title_length_ratio", "author_similarity", "year_diff", "tfidf_title_cosine")`.
- `features.fit_feature_extractor(training_papers: Mapping[str, dict]) -> FittedFeatureExtractor` fits TF-IDF on training-paper BibTeX and reference titles only.
- `features.extract_pair_features(bib: dict, ref: dict, extractor: FittedFeatureExtractor) -> list[float]` returns values in `FEATURE_NAMES` order.
- `ranking.rank_paper(paper: dict, model, extractor: FittedFeatureExtractor, top_k: int | None = None) -> dict[str, list[dict]]` scores every BibTeX key against every reference; each item is `{"arxiv_id": str, "score": float}` sorted descending.
- `evaluation.split_paper_ids(paper_ids: Sequence[str], seed: int = 42, train_frac: float = 0.7, valid_frac: float = 0.15) -> dict[str, list[str]]` raises `ValueError` when fewer than 5 papers exist.
- `evaluation.evaluate_rankings(rankings, ground_truth, k: int = 5) -> dict` returns `mrr_at_k`, `recall_at_1`, `recall_at_k`, `n_queries`, `mrr_at_k_ci` using 1,000 deterministic bootstrap samples; missing keys or IDs score zero.
- `experiment.train_and_evaluate(cleaned_dir: Path, labels_path: Path, output_dir: Path, seed: int = 42) -> dict` writes `metrics.json` and `model.joblib`; artifact is `{"model": fitted_model, "feature_extractor": fitted_extractor}`.

### Task 1: Leakage-free features and full ranking

- [ ] **Step 1: Write failing tests**

Cover: feature order; a token present only in validation/test papers is absent from the fitted vocabulary; `rank_paper` returns every BibTeX key including one with no label; candidate order is descending by score; ties are deterministic by arXiv ID.

- [ ] **Step 2: Implement `features.py` and `ranking.py`**

Strings compared with `difflib.SequenceMatcher`; author similarity uses normalized author-string ratio; year difference uses `999` for missing years; TF-IDF uses `ngram_range=(1, 3)`, `min_df=2`, `max_df=0.7`, `max_features=5000`, `sublinear_tf=True`.

- [ ] **Step 3: Verify**

Run: `uv run pytest Modeling/src/tests/test_features.py Modeling/src/tests/test_ranking.py -q`
Expected: PASS.

### Task 2: Paper-level split, metrics, and baseline comparison

- [ ] **Step 1: Write failing tests**

Cover: no paper appears in two partitions; split fails on 4 papers; MRR@5 for ranks `[1, 2, 6]` is `0.5`; missing prediction scores zero; bootstrap CI is deterministic and within `[0, 1]`; experiment excludes automatic labels; test paper titles never enter vocabulary; metrics JSON contains baseline and reranker entries plus `n_queries > 0`; single-class training split raises `ValueError`.

- [ ] **Step 2: Implement `evaluation.py`**

Metric behavior: reciprocal rank `1/rank` when `rank <= k`, else `0`; `recall_at_1` is fraction at rank 1; CIs sample query reciprocal ranks with `numpy.random.default_rng(seed)`.

- [ ] **Step 3: Implement `experiment.py`**

Load cleaned papers and resolved manual labels, split paper IDs, build training pairs with resolved training positives and deterministic hard negatives, fit extractor on training papers only, train `GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=seed)`, evaluate:
- baseline: rank candidates by `tfidf_title_cosine` alone;
- reranker: rank candidates with classifier probabilities.

Evaluate both with the same manual-label queries on validation and test. Raise `ValueError` if training lacks either class, or if validation or test has zero resolved manual queries. Write deterministic `metrics.json` containing per-split baseline and reranker metrics, query counts, paper counts, and split IDs. Save model artifact with `joblib.dump`.

- [ ] **Step 4: Verify and commit**

Run: `uv run pytest Modeling/src/tests -q`
Expected: PASS.
Commit: `feat: add leakage-free ranking evaluation and baseline comparison`

### Task 3: Open and merge PR 3

- [ ] Branch from updated `main`, push, open PR titled `feat: add leakage-free ranking evaluation`, wait for CI, squash-merge, delete branch, update `main`.

---

## PR 4: CLI, Demo Path, and Accurate Documentation

**Branch:** `feat/cli-demo-docs`

**Files:**
- Create: `Modeling/src/arxiv_matcher/cli.py`
- Create: `Modeling/src/arxiv_matcher/__main__.py`
- Create: `Modeling/src/tests/test_cli.py`
- Modify: `README.md`, `Scraping/README.md`, `Modeling/README.md`
- Modify: `.github/workflows/ci.yml` only if CLI smoke needs an explicit step

**Interfaces:**
- `cli.main(argv: Sequence[str] | None = None) -> int` with subcommands:
  - `dataset --papers-dir PATH --bibtex-dir PATH --labels PATH --output-dir PATH [--max-entries 500]`
  - `evaluate --papers-dir PATH --bibtex-dir PATH --labels PATH --output-dir PATH [--max-entries 500]`
  - `predict --artifact PATH --bib PATH --references PATH [--top-k 5]`
- `dataset` writes cleaned papers, training CSV, and report under `--output-dir`, printing one JSON summary.
- `evaluate` runs cleaning then `train_and_evaluate`, printing metrics JSON path and writing artifact under `--output-dir`.
- `predict` prints JSON: `{"predictions": {"<bibtex_key>": [{"arxiv_id": "...", "score": 0.0}]}}` for every key in `--bib`.
- `python -m arxiv_matcher ...` dispatches to `cli.main`.

### Task 1: CLI implementation

- [ ] **Step 1: Write failing CLI tests**

Use `helpers.make_training_fixture(tmp_path, paper_count=8)` plus the committed single-paper fixture and `tmp_path`. Cover: `dataset` creates report and CSV; `evaluate` on the 8-paper fixture creates `metrics.json` and `model.joblib`; `predict` on the committed fixture emits every BibTeX key including unlabeled ones and at most `top_k` candidates; missing paths and invalid inputs return non-zero exit code with a plain error message on stderr. For 8 papers, `split_paper_ids` must yield at least 1 paper in each of train/valid/test.

- [ ] **Step 2: Implement `cli.py` and `__main__.py`**

Use `argparse`. Catch `DataValidationError`, `ValueError`, and `FileNotFoundError` in `main`, print `error: <message>` to stderr, return `2`. Keep imports lazy where they pull in pandas/scikit-learn so `--help` stays fast.

- [ ] **Step 3: Verify**

Run: `uv run python -m arxiv_matcher --help`
Expected: exit code 0 and three subcommands listed.
Run: `uv run pytest Modeling/src/tests/test_cli.py -q`
Expected: PASS.

### Task 2: Documentation rewrite

- [ ] **Step 1: Replace aspirational docs**

Rewrite root, scraping, and modeling READMEs to list only commands that work in this repo: `uv sync --extra dev`, `uv run pytest -q`, the three CLI commands, environment variables from `.env.example`, and a limitations section. Remove links to deleted reports, old student-ID output paths, hardcoded Linux paths, and unverified metrics. State that parsing/evaluation numbers must come from the committed fixture or a fresh run. Document that the exposed API key was removed from the tree and must be rotated by the owner.

- [ ] **Step 2: Verify documented commands**

Run each README command except live scraping. Run `uv run pytest -q`.
Expected: all tests pass and CLI smoke succeeds.

- [ ] **Step 3: Commit**

Commit: `docs: document runnable CLI and verified workflow`

### Task 3: Open and merge PR 4

- [ ] Branch from updated `main`, push, open PR titled `feat: add citation matcher CLI and accurate documentation`, wait for CI, squash-merge, delete branch, update `main`.

---

## Final Verification

- [ ] `git status --short --branch` is clean on `main` and matches `origin/main`.
- [ ] `uv run pytest -q` passes from a clean checkout.
- [ ] `uv run python -m arxiv_matcher --help` exits `0`.
- [ ] `git grep -n "SEMANTIC_KEY_API"` finds no current-tree occurrences and `git grep -n "FkKy"` returns no matches.
- [ ] README contains no unverified metric and no reference to missing files.
- [ ] Report to the user: merge commits for all PRs, verified test count, CLI commands, and the one remaining manual action (revoke old API key and purge git history if the repo stays public).
