# OpenAlex No-Key Reference Fallback Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the scraper collect arXiv references without a Semantic Scholar API key by falling back to OpenAlex, while preserving the existing `references.json` shape.

**Architecture:** Add an OpenAlex source to `ReferenceExtractor`. `REFERENCE_SOURCE=auto` uses Semantic Scholar only when a key exists and falls back to OpenAlex on 403/429/5xx/empty results. OpenAlex source lookup uses the arXiv DOI, then batches referenced-work IDs in groups of 50 and keeps only works with an arXiv ID.

**Tech Stack:** Python 3.11+, `requests`, `pytest`, existing `config.py` module.

**Spec:** User request 2026-12-16: run scraper without a Semantic Scholar API key; OpenAlex probe returned HTTP 200 and 36 of 43 references for `2312.15844` had arXiv IDs.

## Global Constraints

- No live network calls in tests; monkeypatch `requests.get`.
- Existing Semantic Scholar behavior remains available with `REFERENCE_SOURCE=semantic_scholar`.
- Return existing Semantic Scholar-shaped payload: `{"references": [{"title", "authors": [{"name"}], "year", "paperId", "externalIds": {"ArXiv"}}]}`.
- Config comes from environment variables; no secret values in code, tests, or logs.
- Default `REFERENCE_SOURCE=auto`: no key -> OpenAlex directly; key present -> try Semantic Scholar, then fall back to OpenAlex if it fails or returns no references.
- OpenAlex requests use `mailto` only when `OPENALEX_MAILTO` is non-empty.
- One branch, one PR, squash-merge to `main`.

## Review Focus

- Semantic Scholar returns 403 with the rejected old key: fallback must still produce OpenAlex references.
- OpenAlex has more than 50 referenced works: requests are split into batches of at most 50 IDs.
- OpenAlex referenced works without arXiv IDs: skipped without failing the paper.
- arXiv URL contains a version suffix (`v5`) or trailing slash: stored ID has no version suffix.
- OpenAlex source paper missing (`404`): returns `None` and records one error instead of raising.

---

### Task 1: OpenAlex reference extraction

**Files:**
- Modify: `Scraping/src/config.py`
- Modify: `Scraping/src/lib/reference_extractor.py`
- Modify: `.env.example`
- Create: `Scraping/src/tests/test_reference_extractor.py`

**Interfaces:**
- `config.REFERENCE_SOURCE: str` from `REFERENCE_SOURCE` env, default `"auto"`; valid modes `"auto"`, `"openalex"`, `"semantic_scholar"`.
- `config.OPENALEX_API_BASE: str = "https://api.openalex.org"`.
- `config.OPENALEX_MAILTO: str` from `OPENALEX_MAILTO` env, default `""`.
- `config.OPENALEX_BATCH_SIZE: int = 50`.
- `ReferenceExtractor.fetch_references(self, arxiv_id: str) -> Optional[Dict]` dispatches by `config.REFERENCE_SOURCE`; `fetch_references` must keep its existing signature.
- `ReferenceExtractor.fetch_openalex_references(self, arxiv_id: str) -> Optional[Dict]` returns shaped payload with `"source": "openalex"` or `None`.
- OpenAlex reference shape: `{"title": str, "authors": [{"name": str}], "year": int | None, "paperId": openalex_url, "externalIds": {"ArXiv": str}}`.
- Returned payload includes top-level `"source": "openalex"` or `"semantic_scholar"`.

- [ ] **Step 1: Write failing tests**

`Scraping/src/tests/test_reference_extractor.py` with a fake response object and monkeypatched `requests.get`:
- `test_no_key_uses_openalex_and_maps_arxiv_references`: no key -> no Semantic Scholar request; OpenAlex source and batch responses return two arXiv refs; assert mapped fields and `source == "openalex"`.
- `test_semantic_scholar_403_falls_back_to_openalex`: key set; Semantic Scholar returns 403 once, OpenAlex succeeds; assert fallback result and one Semantic Scholar call.
- `test_semantic_scholar_200_is_used_when_available`: key set; Semantic Scholar returns 200 with references; assert `source == "semantic_scholar"` and no OpenAlex call.
- `test_openalex_batches_more_than_50_references`: source response has 55 referenced-work URLs; fake OpenAlex works endpoint checks each `filter` has at most 50 IDs and returns works with arXiv links including a `v5` suffix; assert two batch calls and stripped arXiv IDs.
- `test_openalex_404_returns_none`: OpenAlex source endpoint returns 404; assert `None`, no exception, and one recorded error.

- [ ] **Step 2: Run tests and verify red**

Run from repo root: `uv run pytest Scraping/src/tests/test_reference_extractor.py -q`
Expected: FAIL because OpenAlex methods/config are missing.

- [ ] **Step 3: Implement config**

Add environment-backed settings to `Scraping/src/config.py` and document `REFERENCE_SOURCE` and `OPENALEX_MAILTO` in `.env.example`. Keep `SEMANTIC_SCHOLAR_API_KEY` optional. In tests, change config attributes with `monkeypatch.setattr` and reset them after each test via monkeypatch.

- [ ] **Step 4: Implement `ReferenceExtractor`**

Keep the current Semantic Scholar request logic in a helper `_fetch_semantic_scholar(arxiv_id: str) -> Optional[Dict]`. Treat HTTP 403 as non-retryable auth failure (return `None`), 404 as not found, 429/5xx as retryable with existing delay/retry limits. In `auto`, fall back to OpenAlex when Semantic Scholar returns `None` or a 200 payload with an empty `references` list.

Implement `fetch_openalex_references`:
- Look up `GET {OPENALEX_API_BASE}/works/https://doi.org/10.48550/arXiv.{arxiv_id}` with timeout 30; include `mailto` only if configured.
- Return `None` and record `"OpenAlex reference not found (404)"` on 404; retry 429/5xx; return `None` on other errors.
- Extract referenced-work IDs from URLs (`rsplit('/', 1)[-1]`), deduplicate preserving order, chunk by `OPENALEX_BATCH_SIZE`.
- For each chunk call `GET {OPENALEX_API_BASE}/works` with `filter="openalex_id:" + "|".join(chunk)`, `per-page=len(chunk)`, `select="id,display_name,publication_year,authorships,ids"`, and optional `mailto`.
- Keep works with `ids.arxiv`; parse the useful part after `/abs/` and remove a trailing `v\d+`.
- Format shaped references; include `"source": "openalex"` in the returned dict.

`fetch_references` chooses:
- `semantic_scholar`: only Semantic Scholar result.
- `openalex`: only OpenAlex result.
- `auto` (or unknown value): if key is empty, OpenAlex directly; else Semantic Scholar, then OpenAlex fallback on `None`/empty references.

- [ ] **Step 5: Run tests and verify green**

Run: `uv run pytest Scraping/src/tests/test_reference_extractor.py -q`
Expected: all new tests pass.

- [ ] **Step 6: Run full suite and commit**

Run: `uv run pytest -q`
Expected: all tests pass.
Commit: `feat: add OpenAlex reference fallback without API key`

### Task 2: Docs and PR

- [ ] Update `Scraping/README.md` and root `README.md` with a short note: Semantic Scholar key is optional; `REFERENCE_SOURCE=openalex` uses no key; `auto` falls back when Semantic Scholar is unavailable or rejects the key. Mention OpenAlex `mailto` env is optional.
- [ ] Verify docs commands: `uv run pytest -q`; `uv run python -m arxiv_matcher --help`.
- [ ] Branch `feat/openalex-no-key-fallback`, push, open PR, wait for CI, squash-merge, delete branch, update `main`.
- [ ] Report: PR number, test count, and how to set `REFERENCE_SOURCE=openalex` for the Kaggle run.

## Verification

- `uv run pytest -q`: all tests pass, including five new OpenAlex/Semantic Scholar fallback tests.
- `git status --short --branch`: clean on updated `main`.
- No network request happens during tests.
