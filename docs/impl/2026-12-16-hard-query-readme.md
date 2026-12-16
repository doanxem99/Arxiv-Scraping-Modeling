# Hard-Query Evaluation and Honest README Implementation Document

**Goal:** Produce and document harder-query stress-test metrics from the 100-paper Kaggle run.

**Plan:** `docs/superpowers/plans/2026-12-16-hard-query-readme.md`

## Files and Responsibilities

- Kaggle kernel script (temporary driver, not repo source): perturbation and hard-metric computation.
- `README.md`: add verified Results section with caveats.
- Plan/implementation docs in `docs/`.

## Tasks

- [ ] Run Kaggle kernel v4 and download outputs.
- [ ] Verify hard-query query counts equal original split query counts.
- [ ] Add README Results section using run v4 numbers only.
- [ ] Run tests, pre-PR cross-model review, open PR, verify CI, squash-merge.

## Verification

- `uv run pytest -q` passes.
- README metrics match `hard_metrics.json` and `run_summary.json`.
- PR merged, `main` clean.

## Progress

- Kaggle kernel version 4 completed. Exact-title test split: baseline/reranker MRR@5 both `1.0000`, as expected from exact-title labels.
- Hard-query test results (112 queries): `truncate_60` baseline MRR@5 `0.9457` vs reranker `0.1626`; `drop_every_4th` baseline `0.9673` vs reranker `0.3871`. Query counts match original splits.
- README Results section added with dataset coverage, exact-title caveat, hard-query tables, interpretation, and updated security/limitations notes.
- Hard-query artifacts copied to `Modeling/artifacts/kaggle-run-2026-12-16/` (ignored by git).
- Decision: document the reranker overfitting as the main modeling issue to fix next, rather than hiding hard-query degradation.

## Accepted Risks / Shortcut Limits

- Hard-query labels are still derived from exact normalized titles; perturbing only query titles is a stress test, not human-verified gold evaluation.
- Kaggle excluded 59 of 100 papers due to missing/invalid BibTeX; results describe the accepted subset, not all arXiv papers.
