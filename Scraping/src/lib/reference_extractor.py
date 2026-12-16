import requests
import logging
import json
import re
import time
from pathlib import Path
from typing import Dict, Optional
import config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'references.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ReferenceExtractor:
    """Extract reference information using Semantic Scholar or OpenAlex."""

    def __init__(self, stats_tracker=None):
        self.api_base = config.SEMANTIC_SCHOLAR_API_BASE
        self.max_retries = config.MAX_RETRIES
        self.retry_delay = config.RETRY_DELAY
        self.stats = stats_tracker
        self.openalex_base = config.OPENALEX_API_BASE.rstrip('/')
        self.openalex_mailto = config.OPENALEX_MAILTO
        self.openalex_batch_size = config.OPENALEX_BATCH_SIZE
        source = getattr(config, 'REFERENCE_SOURCE', 'auto')
        self.source = source if source in {'auto', 'openalex', 'semantic_scholar'} else 'auto'

    def fetch_references(self, arxiv_id: str) -> Optional[Dict]:
        """
        Fetch reference information for a paper.
        --------
        Params:
            arxiv_id: arXiv identifier of the paper

        Returns:
            Dictionary with reference data or None if not found/error
        """
        if self.source == 'openalex':
            return self.fetch_openalex_references(arxiv_id)
        if self.source == 'semantic_scholar':
            data = self._fetch_semantic_scholar(arxiv_id)
            if data is not None:
                data = dict(data)
                data.setdefault('source', 'semantic_scholar')
            return data

        if not config.SEMANTIC_SCHOLAR_API_KEY:
            return self.fetch_openalex_references(arxiv_id)

        data = self._fetch_semantic_scholar(arxiv_id)
        if data and data.get('references'):
            data = dict(data)
            data.setdefault('source', 'semantic_scholar')
            return data
        logger.info(f"Falling back to OpenAlex references for arXiv:{arxiv_id}")
        return self.fetch_openalex_references(arxiv_id)

    def _fetch_semantic_scholar(self, arxiv_id: str) -> Optional[Dict]:
        url = f"{self.api_base}/paper/arXiv:{arxiv_id}"
        headers = {}
        if config.SEMANTIC_SCHOLAR_API_KEY:
            headers['x-api-key'] = config.SEMANTIC_SCHOLAR_API_KEY
        params = {
            'fields': config.SEMANTIC_SCHOLAR_FIELDS
        }

        for attempt in range(self.max_retries):
            try:
                logger.info(f"Fetching references for arXiv:{arxiv_id} (attempt {attempt + 1})")

                response = requests.get(
                    url,
                    headers=headers,
                    params=params,
                    timeout=30
                )

                if response.status_code == 200:
                    data = response.json()
                    logger.info(f"Successfully fetched references for {arxiv_id}")
                    return data

                elif response.status_code == 404:
                    logger.warning(f"Paper not found in Semantic Scholar: {arxiv_id}")
                    if self.stats:
                        self.stats.record_error("Reference not found (404)")
                    return None

                elif response.status_code == 403:
                    logger.warning(f"Semantic Scholar rejected the API key for arXiv:{arxiv_id}")
                    if self.stats:
                        self.stats.record_error("Semantic Scholar HTTP 403")
                    return None

                elif response.status_code == 429:
                    wait_time = self.retry_delay
                    logger.warning(f"Rate limited. Waiting {wait_time}s...")
                    time.sleep(wait_time)
                    continue

                else:
                    logger.error(f"Error {response.status_code}: {response.text[:200]}")
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay)
                        continue
                    if self.stats:
                        self.stats.record_error(f"HTTP {response.status_code}")
                    return None

            except requests.exceptions.RequestException as e:
                logger.error(f"Request error for {arxiv_id}: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                    continue
                if self.stats:
                    self.stats.record_error(f"Request error: {type(e).__name__}")
                return None

        return None

    def fetch_openalex_references(self, arxiv_id: str) -> Optional[Dict]:
        """Fetch arXiv references from OpenAlex without requiring an API key."""
        source_url = f"{self.openalex_base}/works/https://doi.org/10.48550/arXiv.{arxiv_id}"
        source = self._openalex_get(
            source_url,
            {},
            not_found_error="OpenAlex reference not found (404)",
        )
        if not isinstance(source, dict):
            return None

        work_ids = []
        seen_ids = set()
        for referenced_url in source.get('referenced_works') or []:
            if not isinstance(referenced_url, str):
                continue
            work_id = referenced_url.rstrip('/').rsplit('/', 1)[-1]
            if work_id and work_id not in seen_ids:
                seen_ids.add(work_id)
                work_ids.append(work_id)

        references = []
        batch_size = max(1, int(self.openalex_batch_size))
        for start in range(0, len(work_ids), batch_size):
            batch = work_ids[start:start + batch_size]
            payload = self._openalex_get(
                f"{self.openalex_base}/works",
                {
                    'filter': 'openalex_id:' + '|'.join(batch),
                    'per-page': len(batch),
                    'select': 'id,display_name,publication_year,authorships,ids',
                },
                not_found_error="OpenAlex references batch not found (404)",
            )
            if not payload:
                continue
            for work in payload.get('results', []):
                reference = self._convert_openalex_work(work)
                if reference:
                    references.append(reference)

        logger.info(f"OpenAlex returned {len(references)} arXiv references for {arxiv_id}")
        return {'references': references, 'source': 'openalex'}

    def _openalex_get(self, url: str, params: Dict, not_found_error: str):
        request_params = dict(params)
        if self.openalex_mailto:
            request_params['mailto'] = self.openalex_mailto
        headers = {'User-Agent': 'arxiv-reference-matcher/0.1'}
        if self.openalex_mailto:
            headers['User-Agent'] += f" (mailto:{self.openalex_mailto})"

        attempts = max(1, self.max_retries)
        for attempt in range(attempts):
            try:
                logger.info(f"Fetching OpenAlex data: {url}")
                response = requests.get(
                    url,
                    headers=headers,
                    params=request_params,
                    timeout=30,
                )
                if response.status_code == 200:
                    return response.json()
                if response.status_code == 404:
                    logger.warning(f"OpenAlex data not found: {url}")
                    if self.stats:
                        self.stats.record_error(not_found_error)
                    return None
                if response.status_code in (400, 401, 403):
                    logger.error(f"OpenAlex error {response.status_code}: {response.text[:200]}")
                    if self.stats:
                        self.stats.record_error(f"OpenAlex HTTP {response.status_code}")
                    return None
                if response.status_code == 429 or response.status_code >= 500:
                    logger.warning(f"OpenAlex rate limited or unavailable ({response.status_code})")
                    if attempt < attempts - 1:
                        time.sleep(self.retry_delay)
                        continue
                logger.error(f"OpenAlex error {response.status_code}: {response.text[:200]}")
                if attempt < attempts - 1:
                    time.sleep(self.retry_delay)
                    continue
                if self.stats:
                    self.stats.record_error(f"OpenAlex HTTP {response.status_code}")
                return None
            except requests.exceptions.RequestException as e:
                logger.error(f"OpenAlex request error: {e}")
                if attempt < attempts - 1:
                    time.sleep(self.retry_delay)
                    continue
                if self.stats:
                    self.stats.record_error(f"OpenAlex request error: {type(e).__name__}")
                return None
        return None

    @staticmethod
    def _convert_openalex_work(work: Dict) -> Optional[Dict]:
        ids = work.get('ids') or {}
        arxiv_url = ids.get('arxiv')
        if not arxiv_url:
            return None
        raw_id = str(arxiv_url).split('?', 1)[0].rstrip('/')
        if '/abs/' in raw_id:
            raw_id = raw_id.split('/abs/', 1)[1]
        else:
            raw_id = raw_id.rsplit('/', 1)[-1]
        raw_id = re.sub(r'v\d+$', '', raw_id, flags=re.IGNORECASE)
        if not raw_id:
            return None

        authors = []
        for authorship in work.get('authorships') or []:
            author = (authorship or {}).get('author') or {}
            name = author.get('display_name')
            if name:
                authors.append({'name': name})

        return {
            'title': work.get('display_name') or 'Unknown',
            'authors': authors,
            'year': work.get('publication_year'),
            'paperId': work.get('id') or ids.get('openalex') or '',
            'externalIds': {'ArXiv': raw_id},
        }
