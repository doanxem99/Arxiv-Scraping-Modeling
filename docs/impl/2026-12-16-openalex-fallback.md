# OpenAlex No-Key Reference Fallback Implementation Document

**Goal:** Add a no-key OpenAlex reference source to the scraper with automatic fallback from Semantic Scholar.

**Plan:** `docs/superpowers/plans/2026-12-16-openalex-reference-fallback.md`

## Files and Responsibilities

- `Scraping/src/config.py`: add `REFERENCE_SOURCE`, `OPENALEX_API_BASE`, `OPENALEX_MAILTO`, `OPENALEX_BATCH_SIZE`.
- `Scraping/src/lib/reference_extractor.py`: split Semantic Scholar fetch into retry-aware helper; add OpenAlex source lookup, batched reference fetch, and shaped payload conversion; dispatch by source mode.
- `.env.example`, `Scraping/README.md`, `README.md`: document optional key and OpenAlex mode.
- `Scraping/src/tests/test_reference_extractor.py`: offline fallback and mapping tests.

## Tasks

- [ ] Write failing tests for no-key OpenAlex use, Semantic Scholar 403 fallback, Semantic Scholar 200 priority, >50 batching and version stripping, and OpenAlex 404 handling.
- [ ] Add config settings and `.env.example` entries.
- [ ] Implement `ReferenceExtractor` helpers and source dispatch.
- [ ] Run `uv run pytest Scraping/src/tests/test_reference_extractor.py -q` then `uv run pytest -q`.
- [ ] Update docs, open PR, wait for CI, squash-merge.

## Verification

- `uv run pytest -q` passes.
- No live network calls in tests.
- PR merged, `main` clean.

## Progress

- Implemented `REFERENCE_SOURCE`, `OPENALEX_API_BASE`, `OPENALEX_MAILTO`, `OPENALEX_BATCH_SIZE`.
- Implemented Semantic Scholar helper with non-retryable 403, retryable 429/5xx, and OpenAlex fallback on missing key, rejected key, errors, or empty references.
- Implemented OpenAlex source lookup, 50-ID chunking, arXiv ID extraction with version stripping, author/year/title mapping, and Semantic Scholar-shaped output.
- Added five offline tests; full suite `33 passed`.
- Live probe: `2312.15844` returned `36` arXiv references from OpenAlex with no key.
- Review decisions: unknown `REFERENCE_SOURCE` falls back to `auto`; OpenAlex 4xx except 404/429 is non-retryable; references without arXiv IDs are skipped.

## Accepted Risks / Shortcut Limits

- OpenAlex only keeps references that have an arXiv ID; references without arXiv IDs are dropped to match the existing pipeline.
- OpenAlex free API shares a daily budget per IP and can rate-limit; retries cover transient 429/5xx but a hard quota failure returns no references for that paper and is logged.
- Real 50-100 paper Kaggle collection and human-trustworthy labels remain a separate step after this PR.
