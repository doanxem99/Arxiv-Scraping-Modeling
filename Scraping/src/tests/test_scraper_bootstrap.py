import importlib
import re
from pathlib import Path


def test_scraper_modules_import_and_config_reads_env(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-key")
    import config

    importlib.reload(config)
    assert config.SEMANTIC_SCHOLAR_API_KEY == "test-key"

    for name in [
        "lib.statistics_tracker",
        "lib.paper_organizer",
        "lib.source_identifier",
        "lib.reference_extractor",
        "lib.source_downloader",
        "lib.metadata_updater",
    ]:
        importlib.import_module(name)


def test_no_hardcoded_semantic_scholar_key():
    root = Path(__file__).resolve().parents[3]
    pattern = r'SEMANTIC_KEY_API\s*=\s*["\'][A-Za-z0-9]{20,}["\']'
    for path in root.rglob("*"):
        if (
            path.is_file()
            and ".git" not in path.parts
            and path.suffix in {".py", ".ipynb", ".md", ".yaml"}
        ):
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert not re.search(pattern, text), path
