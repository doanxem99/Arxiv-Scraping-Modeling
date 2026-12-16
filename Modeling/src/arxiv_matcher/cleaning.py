import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import bibtexparser
from bibtexparser.bibdatabase import UndefinedString
from bibtexparser.bparser import BibTexParser

STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
        "will", "with",
    }
)


class DataValidationError(ValueError):
    """Raised when a paper's bibliography or references cannot be used safely."""


def normalize_arxiv_id(value: str) -> str:
    """Normalize an arXiv identifier for joining across dotted and hyphenated forms."""
    normalized = str(value or "").strip().lower()
    normalized = re.sub(r"^arxiv:\s*", "", normalized)
    normalized = re.sub(r"v\d+$", "", normalized)
    return re.sub(r"[^a-z0-9]", "", normalized)


def _normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def remove_latex_commands(text: str) -> str:
    """Unwrap simple LaTeX commands and drop remaining braces."""
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    return text.replace("{", "").replace("}", "")


def clean_title(title: str, remove_stopwords: bool = False) -> str:
    if not title:
        return ""
    text = _normalize_unicode(remove_latex_commands(str(title))).lower()
    text = re.sub(r"[^\w\s-]", " ", text)
    words = text.split()
    if remove_stopwords:
        words = [word for word in words if word not in STOP_WORDS]
    return " ".join(words)


def normalize_author_name(author: str) -> str:
    if not author:
        return ""
    text = _normalize_unicode(str(author)).lower()
    text = re.sub(r"\band\b", " ", text)
    text = re.sub(r"[.,]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _last_name(author: str) -> str:
    name = author.strip()
    if not name:
        return ""
    if "," in name:
        name = name.split(",", 1)[0]
    else:
        words = name.split()
        if not words:
            return ""
        name = words[-1]
    return normalize_author_name(name)


def extract_author_last_names(author_string: str) -> list[str]:
    if not author_string:
        return []
    return [last for part in re.split(r"\s+and\s+|;", author_string) if (last := _last_name(part))]


def extract_year(value: Any) -> int | None:
    if value is None:
        return None
    match = re.search(r"\b(?:19|20)\d{2}\b", str(value))
    return int(match.group(0)) if match else None


def _field_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    expr = getattr(value, "expr", None)
    if expr is not None:
        parts = []
        for item in expr:
            name = getattr(item, "name", None)
            parts.append(str(name) if name is not None else str(item))
        return " ".join(parts).strip()
    return str(value).strip()


def _field_map(entry: dict[str, Any]) -> dict[str, str]:
    return {
        str(key).lower(): _field_text(value)
        for key, value in entry.items()
        if key not in {"ID", "ENTRYTYPE"} and value is not None
    }


def _load_bibtex_entries(text: str) -> list[dict[str, Any]]:
    parser = BibTexParser(common_strings=True)
    parser.ignore_nonstandard_types = False
    try:
        return bibtexparser.loads(text, parser=parser).entries
    except UndefinedString:
        fallback = BibTexParser(common_strings=True, interpolate_strings=False)
        fallback.ignore_nonstandard_types = False
        return bibtexparser.loads(text, parser=fallback).entries


def clean_bibtex_entry(key: str, entry_type: str, fields: dict[str, str]) -> dict[str, Any]:
    title = fields.get("title", "")
    author = fields.get("author") or fields.get("editor") or ""
    year = extract_year(fields.get("year")) or extract_year(fields.get("note"))
    cleaned: dict[str, Any] = {
        "original_key": key,
        "entry_type": entry_type or "misc",
        "title_original": title,
        "title_cleaned": clean_title(title),
        "title_no_stopwords": clean_title(title, remove_stopwords=True),
        "author_original": author,
        "author_normalized": normalize_author_name(author),
        "author_last_names": extract_author_last_names(author),
        "year": year,
    }
    for field in ("journal", "booktitle", "volume", "pages"):
        if fields.get(field):
            cleaned[field] = fields[field]
    return cleaned


def parse_bibtex_file(path: Path, max_entries: int = 500) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise DataValidationError(f"BibTeX file not found: {path}")
    text = path.read_text(encoding="utf-8", errors="ignore")
    declared_entries = len(re.findall(r"(?m)^\s*@[A-Za-z]+\s*[{(]", text))
    if declared_entries > max_entries:
        raise DataValidationError(
            f"{path.name} has {declared_entries} entries, which exceeds the limit of {max_entries}"
        )
    entries = _load_bibtex_entries(text)
    if not entries:
        raise DataValidationError(f"No BibTeX entries found in {path.name}")
    if len(entries) > max_entries:
        raise DataValidationError(
            f"{path.name} has {len(entries)} entries, which exceeds the limit of {max_entries}"
        )

    cleaned: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for raw in entries:
        key = str(raw.get("ID", "")).strip()
        fields = _field_map(raw)
        if not key:
            raise DataValidationError(f"BibTeX entry without a key in {path.name}")
        if not fields.get("title"):
            raise DataValidationError(f"BibTeX entry '{key}' has no title in {path.name}")
        if key in seen_keys:
            continue
        seen_keys.add(key)
        cleaned.append(
            clean_bibtex_entry(key, str(raw.get("ENTRYTYPE", "misc")).lower(), fields)
        )
    return cleaned


def _reference_authors(raw_authors: Any) -> list[str]:
    if isinstance(raw_authors, str):
        return [raw_authors]
    if not isinstance(raw_authors, list):
        return []
    authors = []
    for author in raw_authors:
        if isinstance(author, dict):
            name = author.get("name")
        else:
            name = author
        if name:
            authors.append(str(name))
    return authors


def clean_reference(arxiv_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    title = str(raw.get("paper_title") or raw.get("title") or "").strip()
    authors = _reference_authors(raw.get("authors"))
    author_string = " and ".join(authors)
    year = extract_year(raw.get("year")) or extract_year(raw.get("submission_date"))
    cleaned: dict[str, Any] = {
        "arxiv_id": str(arxiv_id),
        "title_original": title,
        "title_cleaned": clean_title(title),
        "title_no_stopwords": clean_title(title, remove_stopwords=True),
        "authors_original": authors,
        "author_normalized": normalize_author_name(author_string),
        "author_last_names": extract_author_last_names(author_string),
        "year": year,
    }
    if raw.get("semantic_scholar_id"):
        cleaned["semantic_scholar_id"] = raw["semantic_scholar_id"]
    return cleaned


def load_references(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise DataValidationError(f"References file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataValidationError(f"Invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise DataValidationError(f"References file is empty: {path.name}")

    references = []
    for arxiv_id, raw in data.items():
        if not isinstance(raw, dict):
            raise DataValidationError(f"Reference '{arxiv_id}' in {path.name} is not an object")
        if not normalize_arxiv_id(arxiv_id):
            raise DataValidationError(f"Reference with empty arXiv ID in {path.name}")
        references.append(clean_reference(str(arxiv_id), raw))
    return references


def build_clean_dataset(
    papers_dir: Path,
    bibtex_dir: Path,
    output_dir: Path,
    max_entries: int = 500,
) -> dict[str, Any]:
    papers_dir = Path(papers_dir)
    bibtex_dir = Path(bibtex_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paper_ids = sorted(
        {path.name for path in papers_dir.iterdir() if path.is_dir()}
        | {path.name for path in bibtex_dir.iterdir() if path.is_dir()}
    )
    report: dict[str, Any] = {
        "papers_seen": len(paper_ids),
        "papers_accepted": 0,
        "papers_rejected": 0,
        "issues": [],
    }

    for paper_id in paper_ids:
        refs_path = papers_dir / paper_id / "references.json"
        bib_path = bibtex_dir / paper_id / "refs.bib"
        out_path = output_dir / paper_id / "cleaned_data.json"
        issues: list[tuple[str, str]] = []

        references: list[dict[str, Any]] = []
        entries: list[dict[str, Any]] = []
        if not refs_path.is_file():
            issues.append(("missing_references", f"Missing {refs_path}"))
        else:
            try:
                references = load_references(refs_path)
            except DataValidationError as exc:
                issues.append(("invalid_references", str(exc)))

        if not bib_path.is_file():
            issues.append(("missing_bibtex", f"Missing {bib_path}"))
        else:
            try:
                entries = parse_bibtex_file(bib_path, max_entries=max_entries)
            except DataValidationError as exc:
                issues.append(("invalid_bibtex", str(exc)))

        if issues:
            report["papers_rejected"] += 1
            for reason, detail in issues:
                report["issues"].append(
                    {"paper_id": paper_id, "reason": reason, "detail": detail}
                )
            if out_path.exists():
                out_path.unlink()
                try:
                    out_path.parent.rmdir()
                except OSError:
                    pass
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned = {
            "paper_id": paper_id,
            "bibtex_cleaned": entries,
            "references_cleaned": references,
            "statistics": {
                "num_bibtex": len(entries),
                "num_references": len(references),
            },
        }
        out_path.write_text(
            json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        report["papers_accepted"] += 1

    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
