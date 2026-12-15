import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m arxiv_matcher",
        description="Build datasets, evaluate citation matching, and predict ranked arXiv references.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    dataset = subparsers.add_parser("dataset", help="Clean papers and build a training table")
    dataset.add_argument("--papers-dir", required=True, type=Path)
    dataset.add_argument("--bibtex-dir", required=True, type=Path)
    dataset.add_argument("--labels", required=True, type=Path)
    dataset.add_argument("--output-dir", required=True, type=Path)
    dataset.add_argument("--max-entries", type=int, default=500)

    evaluate = subparsers.add_parser("evaluate", help="Clean data and run leakage-free evaluation")
    evaluate.add_argument("--papers-dir", required=True, type=Path)
    evaluate.add_argument("--bibtex-dir", required=True, type=Path)
    evaluate.add_argument("--labels", required=True, type=Path)
    evaluate.add_argument("--output-dir", required=True, type=Path)
    evaluate.add_argument("--max-entries", type=int, default=500)

    predict = subparsers.add_parser("predict", help="Rank references for every BibTeX key")
    predict.add_argument("--artifact", required=True, type=Path)
    predict.add_argument("--bib", required=True, type=Path)
    predict.add_argument("--references", required=True, type=Path)
    predict.add_argument("--top-k", type=int, default=5)
    return parser


def _cmd_dataset(args: argparse.Namespace) -> dict[str, Any]:
    from arxiv_matcher.cleaning import build_clean_dataset
    from arxiv_matcher.dataset import build_training_table

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = build_clean_dataset(
        Path(args.papers_dir),
        Path(args.bibtex_dir),
        output_dir,
        max_entries=args.max_entries,
    )
    training = build_training_table(
        output_dir, Path(args.labels), output_dir / "training_pairs.csv"
    )
    return {**report, "training": training}


def _cmd_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    from arxiv_matcher.cleaning import build_clean_dataset
    from arxiv_matcher.experiment import train_and_evaluate

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned_dir = output_dir / "cleaned"
    report = build_clean_dataset(
        Path(args.papers_dir),
        Path(args.bibtex_dir),
        cleaned_dir,
        max_entries=args.max_entries,
    )
    metrics = train_and_evaluate(cleaned_dir, Path(args.labels), output_dir)
    return {
        "metrics": str(output_dir / "metrics.json"),
        "artifact": str(output_dir / "model.joblib"),
        "papers_accepted": report["papers_accepted"],
        "test": metrics["metrics"]["test"],
    }


def _cmd_predict(args: argparse.Namespace) -> dict[str, Any]:
    import joblib

    from arxiv_matcher.cleaning import load_references, parse_bibtex_file
    from arxiv_matcher.ranking import rank_paper

    if args.top_k < 1:
        raise ValueError("top_k must be at least 1")
    artifact = joblib.load(args.artifact)
    if not isinstance(artifact, dict) or "model" not in artifact or "feature_extractor" not in artifact:
        raise ValueError("Invalid model artifact")
    paper = {
        "bibtex_cleaned": parse_bibtex_file(Path(args.bib)),
        "references_cleaned": load_references(Path(args.references)),
    }
    predictions = rank_paper(
        paper,
        artifact["model"],
        artifact["feature_extractor"],
        top_k=args.top_k,
    )
    return {"predictions": predictions}


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    from arxiv_matcher.cleaning import DataValidationError

    try:
        if args.command == "dataset":
            result = _cmd_dataset(args)
        elif args.command == "evaluate":
            result = _cmd_evaluate(args)
        else:
            result = _cmd_predict(args)
    except (DataValidationError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0
