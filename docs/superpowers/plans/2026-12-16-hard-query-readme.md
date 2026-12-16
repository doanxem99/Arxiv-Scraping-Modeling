# Hard-Query Evaluation and Honest README Implementation Plan

**Goal:** Add a harder stress test to the Kaggle run and document the real 100-paper results without presenting exact-title scores as generalization.

**Architecture:** Extend the Kaggle collection driver to evaluate the trained model and TF-IDF baseline on two deterministic title perturbations: truncate to 60% of tokens and drop every 4th token. Keep labels, candidates, and split IDs unchanged. Then add a Results section to `README.md` with coverage, exact-title caveat, and hard-query numbers.

**Spec:** User request 2026-12-16 after first Kaggle run; user approved harder test evaluation plus honest README results.

## Global Constraints

- No repo code changes unless the Kaggle stress test exposes a bug.
- Report exact-title results and hard-query results separately.
- Never claim exact-title `1.0` as generalization or CV-ready evidence.
- One docs branch, pre-PR cross-model review, one PR, squash-merge.

## Review Focus

- Hard-query perturbation must not change labels or candidates.
- Titles with four or fewer tokens stay unchanged; remaining queries are still evaluated against original labels.
- README must state label construction method and rejection counts.
- No new metric is quoted without matching Kaggle run version 4 output.

### Task 1: Kaggle hard-query run

- [ ] Extend the Kaggle driver (done in temporary kernel script) with `truncate_60` and `drop_every_4th` query-only perturbations.
- [ ] Push kernel version 4, wait for completion, download `metrics.json`, `hard_metrics.json`, `run_summary.json`, and logs.
- [ ] Verify hard metrics have the same query counts as the original splits.

### Task 2: README results and PR

- [ ] Add a concise `Results` section to root `README.md` with:
  - Kaggle notebook link.
  - Dataset coverage: downloaded, references, usable `.bib`, accepted/rejected, labels, split counts.
  - Exact-title results table with caveat.
  - Hard-query results table for both perturbations.
  - Clear statement that numbers are stress tests, not human-verified gold labels.
- [ ] Run `uv run pytest -q`; expected: `35 passed`.
- [ ] Pre-PR cross-model review before `gh pr create`; fix P0/P1, report P2/P3 in chat.
- [ ] Open PR, wait for CI, squash-merge, return to clean `main`.

## Verification

- Hard-query output exists and query counts match original splits.
- README values byte-for-byte match run v4 JSON.
- `uv run pytest -q` passes.
- PR merged, `main` clean.
