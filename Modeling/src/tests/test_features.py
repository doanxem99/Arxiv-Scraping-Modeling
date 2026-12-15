import pytest

from arxiv_matcher.features import (
    FEATURE_NAMES,
    extract_pair_features,
    fit_feature_extractor,
)


def _paper(title: str) -> dict:
    clean = title.lower()
    return {
        "bibtex_cleaned": [
            {
                "original_key": "key",
                "title_original": title,
                "title_cleaned": clean,
                "title_no_stopwords": clean,
                "author_normalized": "alice smith",
                "year": 2020,
            }
        ],
        "references_cleaned": [
            {
                "arxiv_id": "2001-00001",
                "title_original": title,
                "title_cleaned": clean,
                "title_no_stopwords": clean,
                "author_normalized": "alice smith",
                "year": 2020,
            }
        ],
    }


def _extractor():
    training = {}
    for index in range(5):
        title = "Shared Training Title" if index == 0 else f"Distinct Topic {index}"
        training[f"paper-{index}"] = _paper(title)
    return fit_feature_extractor(training)


def test_feature_names_and_values_for_identical_pair():
    train = _paper("Shared Training Title")
    extractor = _extractor()
    bib = train["bibtex_cleaned"][0]
    ref = train["references_cleaned"][0]

    features = extract_pair_features(bib, ref, extractor)

    assert len(features) == len(FEATURE_NAMES) == 7
    assert features[0] == 1.0
    assert features[4] == 1.0
    assert features[5] == 0
    assert features[6] == pytest.approx(1.0)


def test_missing_year_uses_penalty_and_empty_title_scores_zero():
    train = _paper("Shared Training Title")
    extractor = _extractor()
    bib = train["bibtex_cleaned"][0]
    ref = dict(train["references_cleaned"][0], title_original="", title_cleaned="", title_no_stopwords="", year=None)

    features = extract_pair_features(bib, ref, extractor)

    assert features[0] == 0.0
    assert features[3] == 0.0
    assert features[5] == 999
    assert features[6] == 0.0
