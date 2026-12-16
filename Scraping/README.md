# arXiv Paper Scraper

The scraper harvests arXiv metadata, downloads LaTeX sources, and fetches reference data from Semantic Scholar.

## Setup

Run from the repository root:

```bash
uv sync --extra dev
```

An API key is optional. By default `REFERENCE_SOURCE=auto` uses Semantic Scholar when `SEMANTIC_SCHOLAR_API_KEY` is set, and otherwise uses OpenAlex. It also falls back to OpenAlex if Semantic Scholar rejects the key, rate-limits the request, or returns no references.

Force no-key mode:

```bash
export REFERENCE_SOURCE=openalex
export OPENALEX_MAILTO="you@example.com"
```

Use Semantic Scholar with a key:

```bash
export SEMANTIC_SCHOLAR_API_KEY="your-key"
export REFERENCE_SOURCE=semantic_scholar
```

`.env.example` lists the variable names; it is not loaded automatically.

## Run

```bash
uv run python Scraping/src/main.py
```

Edit `Scraping/src/config.py` to set arXiv ID ranges (`ARXIV_ID_RANGES`), API delays, batch sizes, and save intervals.

## Layout

- `src/main.py`: pipeline entry point.
- `src/config.py`: paths and scraping settings.
- `src/lib/`: restored scraper modules (`source_identifier`, `source_downloader`, `reference_extractor`, `paper_organizer`, `statistics_tracker`, `metadata_updater`).
- `reference_extractor.py`: Semantic Scholar plus OpenAlex no-key fallback; OpenAlex keeps only references that have arXiv IDs.
- `src/data/`: scraped data and checkpoints (mostly generated and ignored by git).

## Notes

- The old generator notebooks were removed because they duplicated the modules and contained a hardcoded API key.
- Scraped papers, logs, and temporary files are not committed.
- Live scraping is not covered by automated tests because it calls external APIs and needs network access.
- Revoke the old exposed API key if it was ever real; old git history still contains it.
