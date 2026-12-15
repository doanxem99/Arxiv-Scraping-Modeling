import logging
import time
import arxiv
from typing import List, Dict, Optional
import json
import config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'arxiv_harvester.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ArxivHarvester:
    """Harvest metadata from arXiv using the arxiv Python API."""

    def __init__(self, id_ranges: List[tuple], checkpoint_interval: int = 10):
        """
        Initialize the harvester.
        ----------
        Params:
            id_ranges: List of (YYMM, start_id, end_id) tuples
                      e.g., [("2312", 15844, 99999), ("2401", 0, 3095)]
            checkpoint_interval: Save checkpoint every N batches
        """
        self.id_ranges = id_ranges
        self.checkpoint_interval = checkpoint_interval
        self.client = arxiv.Client(
            page_size=config.ARXIV_MAX_RESULTS,
            delay_seconds=config.ARXIV_DELAY,
            num_retries=config.MAX_RETRIES
        )
        self.checkpoint_file = config.DATA_DIR / 'harvest_checkpoint.json'
        self.failed_batches_file = config.DATA_DIR / 'failed_batches.json'

    def generate_arxiv_ids(self, yymm: str, start_id: int, end_id: int) -> List[str]:
        """
        Generate arXiv IDs for a given range.
        ----------
        Params:
            yymm: Year-month string (e.g., "2312")
            start_id: Starting ID number
            end_id: Ending ID number

        Returns:
            List of arXiv IDs (e.g., ["2312.15844", "2312.15845", ...])
        """
        return [f"{yymm}.{str(i).zfill(5)}" for i in range(start_id, end_id + 1)]

    def fetch_paper_batch(self, arxiv_ids: List[str], yymm: str) -> tuple[List[Dict], Optional[str]]:
        """
        Fetch metadata for a batch of arXiv IDs.
        ----------
        Params:
            arxiv_ids: List of arXiv IDs
            yymm: Year-month string for error tracking

        Returns:
            Tuple of (list of paper metadata dictionaries, error_type if failed)
        """
        papers = []
        error_type = None

        try:
            search = arxiv.Search(id_list=arxiv_ids)
            results = self.client.results(search)

            for paper in results:
                try:
                    paper_data = self._parse_paper(paper)
                    if paper_data:
                        papers.append(paper_data)
                except Exception as e:
                    logger.error(f"Error parsing paper: {e}")
                    continue

        except Exception as e:
            error_msg = str(e).lower()
            if '429' in error_msg or 'rate limit' in error_msg or 'too many requests' in error_msg:
                error_type = '429_rate_limit'
                logger.error(f"Rate limit error (429): {e}")
            else:
                error_type = 'other_error'
                logger.error(f"Error fetching batch: {e}")

        return papers, error_type

    def _parse_paper(self, paper: arxiv.Result) -> Optional[Dict]:
        """
        Parse an arxiv.Result object into our metadata format.
        ----------
        Params:
            paper: arxiv.Result object

        Returns:
            Dictionary with paper metadata
        """
        try:
            # Extract base arXiv ID (without version)
            arxiv_id = paper.entry_id.split('/')[-1].split('v')[0]

            # Get version from entry_id - the API returns the latest version
            entry_with_version = paper.entry_id.split('/')[-1]
            if 'v' in entry_with_version:
                latest_version = int(entry_with_version.split('v')[-1])
                versions = [f"{arxiv_id}v{i}" for i in range(1, latest_version + 1)]
            else:
                versions = [f"{arxiv_id}v1"]

            # Format dates
            published = paper.published.date().isoformat()
            updated = paper.updated.date().isoformat()

            # Extract authors
            authors = [author.name for author in paper.authors]

            # Extract categories
            categories = [paper.primary_category] + paper.categories
            categories = list(set(categories))  # Remove duplicates

            paper_data = {
                'arxiv_id': arxiv_id,
                'title': paper.title.strip(),
                'authors': authors,
                'categories': categories,
                'abstract': paper.summary.strip().replace('\n', ' '),
                'published': published,
                'updated': updated,
                'comments': paper.comment if paper.comment else '',
                'license': paper.journal_ref if paper.journal_ref else '',
                'versions': versions,
                'pdf_url': paper.pdf_url,
                'entry_id': paper.entry_id
            }

            return paper_data

        except Exception as e:
            logger.error(f"Error parsing paper: {e}")
            return None

    def harvest_all_papers(self) -> List[Dict]:
        """
        Harvest all papers across the specified ID ranges and Date ranges.

        Returns:
            List of paper metadata dictionaries
        """

        all_papers = []
        processed_ranges = {}

        # Process each range
        for yymm, start_id, end_id in self.id_ranges:
            range_key = f"{yymm}_{start_id}_{end_id}"

            logger.info(f"Processing range: {yymm}.{start_id} to {yymm}.{end_id}")

            # Generate all IDs
            all_ids = self.generate_arxiv_ids(yymm, start_id, end_id)
            logger.info(f"Generated {len(all_ids)} potential IDs")

            # Split into batches
            batch_size = config.ARXIV_BATCH_SIZE
            batches = [all_ids[i:min(i + batch_size, len(all_ids))] for i in range(0, len(all_ids), batch_size)]

            # Resume from last batch if exists
            start_batch = 0

            papers_in_range = []
            consecutive_no_paper_count = 0

            # Process batches sequentially (to respect rate limits)
            for i in range(start_batch, len(batches)):
                batch = batches[i]
                logger.info(f"Batch {i+1}/{len(batches)}: fetching {len(batch)} IDs")

                papers, error = self.fetch_paper_batch(batch, yymm)

                if papers:
                    papers_in_range.extend(papers)
                    all_papers.extend(papers)
                    consecutive_no_paper_count = 0
                    logger.info(f"Found {len(papers)} papers (range: {len(papers_in_range)}, total: {len(all_papers)})")
                else:
                    consecutive_no_paper_count += 1
                    logger.info(f"No papers found in this batch (consecutive: {consecutive_no_paper_count})")

                    # If too many consecutive empty batches, assume no more papers
                    if consecutive_no_paper_count >= 2:
                        logger.info("No more papers found in recent batches, stopping early for this range.")
                        break

                # Rate limiting
                time.sleep(config.ARXIV_DELAY)

            # Mark range as complete
            logger.info(f"Completed {yymm}: found {len(papers_in_range)} papers\n")
            processed_ranges[range_key] = True

        logger.info(f"="*80)
        logger.info(f"Harvesting complete! Total papers: {len(all_papers)}")
        logger.info(f"="*80)

        return all_papers