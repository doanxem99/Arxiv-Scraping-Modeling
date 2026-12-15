from collections.abc import Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FEATURE_NAMES = (
    "title_similarity_original",
    "title_similarity_cleaned",
    "title_similarity_nostopwords",
    "title_length_ratio",
    "author_similarity",
    "year_diff",
    "tfidf_title_cosine",
)


@dataclass
class FittedFeatureExtractor:
    vectorizer: TfidfVectorizer


def _ratio(left: str, right: str) -> float:
    return SequenceMatcher(None, left or "", right or "").ratio()


def fit_feature_extractor(
    training_papers: Mapping[str, dict[str, Any]],
) -> FittedFeatureExtractor:
    """Fit TF-IDF on titles from training papers only."""
    titles: list[str] = []
    for paper in training_papers.values():
        for entry in paper.get("bibtex_cleaned", []):
            title = entry.get("title_no_stopwords", "")
            if title:
                titles.append(title)
        for ref in paper.get("references_cleaned", []):
            title = ref.get("title_no_stopwords", "")
            if title:
                titles.append(title)
    if not titles:
        raise ValueError("No training titles available to fit the feature extractor")

    vectorizer = TfidfVectorizer(
        min_df=2,
        max_df=0.7,
        ngram_range=(1, 3),
        max_features=5000,
        sublinear_tf=True,
    )
    try:
        vectorizer.fit(titles)
    except ValueError as exc:
        raise ValueError(
            "Training titles do not share enough terms to fit TF-IDF"
        ) from exc
    return FittedFeatureExtractor(vectorizer=vectorizer)


def extract_pair_features(
    bib: dict[str, Any], ref: dict[str, Any], extractor: FittedFeatureExtractor
) -> list[float]:
    bib_orig = bib.get("title_original", "")
    bib_clean = bib.get("title_cleaned", "")
    bib_nostop = bib.get("title_no_stopwords", "")
    ref_orig = ref.get("title_original", "")
    ref_clean = ref.get("title_cleaned", "")
    ref_nostop = ref.get("title_no_stopwords", "")

    len_bib = len(bib_orig)
    len_ref = len(ref_orig)
    length_ratio = (
        min(len_bib, len_ref) / max(len_bib, len_ref)
        if max(len_bib, len_ref) > 0
        else 0.0
    )

    bib_year = bib.get("year")
    ref_year = ref.get("year")
    year_diff = (
        abs(bib_year - ref_year)
        if bib_year is not None and ref_year is not None
        else 999
    )

    if bib_nostop and ref_nostop:
        vectors = extractor.vectorizer.transform([bib_nostop, ref_nostop])
        tfidf_cosine = float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0])
    else:
        tfidf_cosine = 0.0

    return [
        _ratio(bib_orig, ref_orig),
        _ratio(bib_clean, ref_clean),
        _ratio(bib_nostop, ref_nostop),
        length_ratio,
        _ratio(bib.get("author_normalized", ""), ref.get("author_normalized", "")),
        float(year_diff),
        tfidf_cosine,
    ]
