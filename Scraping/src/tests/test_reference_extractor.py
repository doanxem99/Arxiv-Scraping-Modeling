import pytest

import config
from lib import reference_extractor as reference_module
from lib.reference_extractor import ReferenceExtractor


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        return self._payload


class FakeStats:
    def __init__(self):
        self.errors = []

    def record_error(self, message):
        self.errors.append(message)


@pytest.fixture(autouse=True)
def default_config(monkeypatch):
    monkeypatch.setattr(config, "REFERENCE_SOURCE", "auto")
    monkeypatch.setattr(config, "SEMANTIC_SCHOLAR_API_KEY", "")
    monkeypatch.setattr(config, "OPENALEX_API_BASE", "https://api.openalex.org")
    monkeypatch.setattr(config, "OPENALEX_MAILTO", "")
    monkeypatch.setattr(config, "OPENALEX_BATCH_SIZE", 50)
    monkeypatch.setattr(config, "MAX_RETRIES", 1)
    monkeypatch.setattr(config, "RETRY_DELAY", 0)


SOURCE_WORK = {
    "referenced_works": [
        "https://openalex.org/W1",
        "https://openalex.org/W2",
        "https://openalex.org/W3",
    ]
}

BATCH_WORK = {
    "results": [
        {
            "id": "https://openalex.org/W1",
            "display_name": "Attention Is All You Need",
            "publication_year": 2017,
            "authorships": [{"author": {"display_name": "Ashish Vaswani"}}],
            "ids": {"openalex": "https://openalex.org/W1", "arxiv": "https://arxiv.org/abs/1706.03762v5"},
        },
        {
            "id": "https://openalex.org/W2",
            "display_name": "Reference Without arXiv",
            "publication_year": 2018,
            "authorships": [],
            "ids": {"openalex": "https://openalex.org/W2"},
        },
        {
            "id": "https://openalex.org/W3",
            "display_name": "CLIP",
            "publication_year": 2021,
            "authorships": [{"author": {"display_name": "Alec Radford"}}],
            "ids": {"openalex": "https://openalex.org/W3", "arxiv": "https://arxiv.org/abs/2103.00020/"},
        },
    ]
}


def _openalex_fake(calls, source_work=SOURCE_WORK, batch_work=BATCH_WORK):
    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        if url == "https://api.openalex.org/works/https://doi.org/10.48550/arXiv.2312.15844":
            return FakeResponse(200, source_work)
        if url == "https://api.openalex.org/works":
            return FakeResponse(200, batch_work)
        raise AssertionError(f"unexpected URL: {url}")

    return fake_get


def test_no_key_uses_openalex_and_maps_arxiv_references(monkeypatch):
    calls = []
    monkeypatch.setattr(reference_module.requests, "get", _openalex_fake(calls))

    result = ReferenceExtractor().fetch_references("2312.15844")

    assert result["source"] == "openalex"
    assert len(result["references"]) == 2
    first = result["references"][0]
    assert first["title"] == "Attention Is All You Need"
    assert first["authors"] == [{"name": "Ashish Vaswani"}]
    assert first["year"] == 2017
    assert first["paperId"] == "https://openalex.org/W1"
    assert first["externalIds"] == {"ArXiv": "1706.03762"}
    assert result["references"][1]["externalIds"] == {"ArXiv": "2103.00020"}
    assert all("semanticscholar" not in url for url, _ in calls)


def test_semantic_scholar_403_falls_back_to_openalex(monkeypatch):
    monkeypatch.setattr(config, "SEMANTIC_SCHOLAR_API_KEY", "test-key")
    calls = []
    openalex_get = _openalex_fake(calls)

    def fake_get(url, **kwargs):
        if "semanticscholar" in url:
            calls.append((url, kwargs))
            return FakeResponse(403, text="Forbidden")
        return openalex_get(url, **kwargs)

    monkeypatch.setattr(reference_module.requests, "get", fake_get)

    result = ReferenceExtractor().fetch_references("2312.15844")

    assert result["source"] == "openalex"
    assert sum("semanticscholar" in url for url, _ in calls) == 1


def test_semantic_scholar_200_is_used_when_available(monkeypatch):
    monkeypatch.setattr(config, "SEMANTIC_SCHOLAR_API_KEY", "test-key")
    calls = []
    semantic_payload = {
        "references": [
            {
                "title": "A Semantic Scholar Reference",
                "authors": [{"name": "A. Author"}],
                "year": 2020,
                "paperId": "s2-paper",
                "externalIds": {"ArXiv": "2001.00001"},
            }
        ]
    }

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        if "semanticscholar" in url:
            return FakeResponse(200, semantic_payload)
        raise AssertionError("OpenAlex should not be called when Semantic Scholar succeeds")

    monkeypatch.setattr(reference_module.requests, "get", fake_get)

    result = ReferenceExtractor().fetch_references("2312.15844")

    assert result["source"] == "semantic_scholar"
    assert result["references"] == semantic_payload["references"]
    assert len(calls) == 1


def test_openalex_batches_more_than_50_references(monkeypatch):
    referenced = [f"https://openalex.org/W{i}" for i in range(1, 56)]
    source_work = {"referenced_works": referenced}
    batches = []

    def fake_get(url, **kwargs):
        if url.endswith("/works/https://doi.org/10.48550/arXiv.2312.15844"):
            return FakeResponse(200, source_work)
        if url == "https://api.openalex.org/works":
            filter_value = kwargs["params"]["filter"]
            work_ids = filter_value.removeprefix("openalex_id:").split("|")
            batches.append(work_ids)
            results = []
            for index, work_id in enumerate(work_ids, 1):
                results.append(
                    {
                        "id": f"https://openalex.org/{work_id}",
                        "display_name": f"Title {work_id}",
                        "publication_year": 2020,
                        "authorships": [],
                        "ids": {"arxiv": f"https://arxiv.org/abs/2001.{index:05d}v5"},
                    }
                )
            return FakeResponse(200, {"results": results})
        raise AssertionError(url)

    monkeypatch.setattr(reference_module.requests, "get", fake_get)

    result = ReferenceExtractor().fetch_references("2312.15844")

    assert [len(batch) for batch in batches] == [50, 5]
    assert len(result["references"]) == 55
    assert result["references"][0]["externalIds"] == {"ArXiv": "2001.00001"}
    assert all("v5" not in ref["externalIds"]["ArXiv"] for ref in result["references"])


def test_openalex_404_returns_none(monkeypatch):
    def fake_get(url, **kwargs):
        return FakeResponse(404, text="Not Found")

    monkeypatch.setattr(reference_module.requests, "get", fake_get)
    stats = FakeStats()

    result = ReferenceExtractor(stats_tracker=stats).fetch_references("2312.15844")

    assert result is None
    assert stats.errors == ["OpenAlex reference not found (404)"]
