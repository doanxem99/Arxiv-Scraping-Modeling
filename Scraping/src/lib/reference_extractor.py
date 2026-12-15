import requests
import logging
import json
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
    """Extract reference information using Semantic Scholar API."""

    def __init__(self, stats_tracker=None):
        self.api_base = config.SEMANTIC_SCHOLAR_API_BASE
        self.max_retries = config.MAX_RETRIES
        self.retry_delay = config.RETRY_DELAY
        self.stats = stats_tracker

    def fetch_references(self, arxiv_id: str) -> Optional[Dict]:
        """
        Fetch reference information for a paper from Semantic Scholar.
        --------
        Params:
            arxiv_id: arXiv identifier of the paper

        Returns:
            Dictionary with reference data or None if not found/error
        """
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