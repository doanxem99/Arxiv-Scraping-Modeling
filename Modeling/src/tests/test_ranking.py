import numpy as np

from arxiv_matcher.features import fit_feature_extractor
from arxiv_matcher.ranking import rank_paper


class FeatureScoreModel:
    def predict_proba(self, features):
        scores = np.asarray(features)[:, 0]
        return np.column_stack([1.0 - scores, scores])


def _entry(key: str, title: str) -> dict:
    clean = title.lower()
    return {
        "original_key": key,
        "title_original": title,
        "title_cleaned": clean,
        "title_no_stopwords": clean,
        "author_normalized": "alice smith",
        "year": 2020,
    }


def _ref(arxiv_id: str, title: str) -> dict:
    clean = title.lower()
    return {
        "arxiv_id": arxiv_id,
        "title_original": title,
        "title_cleaned": clean,
        "title_no_stopwords": clean,
        "author_normalized": "alice smith",
        "year": 2020,
    }


def test_rank_paper_returns_every_bibtex_key_without_labels():
    paper = {
        "bibtex_cleaned": [
            _entry("labeled", "Neural Retrieval"),
            _entry("unlabeled", "Completely Different Words"),
        ],
        "references_cleaned": [
            _ref("2001-00002", "Neural Retrieval"),
            _ref("2001-00001", "Unrelated Work"),
        ],
    }
    extractor = fit_feature_extractor({"train": paper})

    predictions = rank_paper(paper, FeatureScoreModel(), extractor)

    assert set(predictions) == {"labeled", "unlabeled"}
    assert predictions["labeled"][0]["arxiv_id"] == "2001-00002"
    assert set(predictions["labeled"][0]) == {"arxiv_id", "score"}
    assert len(predictions["unlabeled"]) == 2


def test_rank_paper_breaks_score_ties_by_arxiv_id_and_honors_top_k():
    paper = {
        "bibtex_cleaned": [_entry("key", "zzz")],
        "references_cleaned": [
            _ref("2001-00002", "bbb"),
            _ref("2001-00001", "aaa"),
        ],
    }
    training = {}
    for index in range(5):
        title = "Alpha Gamma" if index == 0 else f"Other Topic {index}"
        training[f"paper-{index}"] = {
            "bibtex_cleaned": [_entry(f"train{index}", title)],
            "references_cleaned": [_ref(f"2000-0000{index}", title)],
        }
    extractor = fit_feature_extractor(training)

    predictions = rank_paper(paper, FeatureScoreModel(), extractor, top_k=1)

    assert predictions["key"] == [{"arxiv_id": "2001-00001", "score": 0.0}]
