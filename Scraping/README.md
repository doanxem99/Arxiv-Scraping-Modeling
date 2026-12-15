# arXiv Paper Scraper

The scraper harvests arXiv metadata, downloads LaTeX sources, and fetches reference data from Semantic Scholar.

## Setup

Run from the repository root:

```bash
uv sync --extra dev
```

Set the Semantic Scholar API key in the environment. `.env.example` lists the variable name; it is not loaded automatically.

PowerShell:

```powershell
$env:SEMANTIC_SCHOLAR_API_KEY = "your-key"
```

Bash or zsh:

```bash
export SEMANTIC_SCHOLAR_API_KEY="your-key"
```

## Run

```bash
uv run python Scraping/src/main.py
```

Edit `Scraping/src/config.py` to set arXiv ID ranges (`ARXIV_ID_RANGES`), API delays, batch sizes, and save intervals.

## Layout

- `src/main.py`: pipeline entry point.
- `src/config.py`: paths and scraping settings.
- `src/lib/`: restored scraper modules (`source_identifier`, `source_downloader`, `reference_extractor`, `paper_organizer`, `statistics_tracker`, `metadata_updater`).
- `src/data/`: scraped data and checkpoints (mostly generated and ignored by git).

## Notes

- The old generator notebooks were removed because they duplicated the modules and contained a hardcoded API key.
- Scraped papers, logs, and temporary files are not committed.
- Live scraping is not covered by automated tests because it calls external APIs and needs network access.
- Revoke the old exposed API key if it was ever real; old git history still contains it.
