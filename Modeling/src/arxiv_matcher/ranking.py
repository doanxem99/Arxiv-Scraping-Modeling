from typing import Any

from arxiv_matcher.features import FittedFeatureExtractor, extract_pair_features


def rank_paper(
    paper: dict[str, Any],
    model: Any,
    extractor: FittedFeatureExtractor,
    top_k: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Score every BibTeX entry against every reference and rank candidates."""
    references = paper.get("references_cleaned", [])
    predictions: dict[str, list[dict[str, Any]]] = {}
    for bib in paper.get("bibtex_cleaned", []):
        key = bib["original_key"]
        if not references:
            predictions[key] = []
            continue
        features = [extract_pair_features(bib, ref, extractor) for ref in references]
        scores = model.predict_proba(features)[:, 1]
        candidates = [
            {"arxiv_id": ref["arxiv_id"], "score": float(score)}
            for ref, score in zip(references, scores)
        ]
        candidates.sort(key=lambda item: (-item["score"], item["arxiv_id"]))
        predictions[key] = candidates if top_k is None else candidates[:top_k]
    return predictions
