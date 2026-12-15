import logging
import json
import shutil
from pathlib import Path
from typing import Dict
from datetime import datetime
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'organizer.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PaperOrganizer:
    """Organize papers in the new required structure."""

    def __init__(self):
        self.papers_dir = config.PAPERS_DIR
        self.temp_dir = config.TEMP_DIR

    def format_arxiv_id(self, arxiv_id: str) -> str:
        """Convert arxiv ID '2312.12345' -> '2312-12345'"""
        return arxiv_id.replace('.', '-')

    def get_paper_dir(self, arxiv_id: str) -> Path:
        """Get the directory for a paper."""
        formatted_id = self.format_arxiv_id(arxiv_id)
        return self.papers_dir / formatted_id

    def create_paper_structure(self, arxiv_id: str) -> Dict[str, Path]:
        """Create the directory structure for a paper."""
        paper_dir = self.get_paper_dir(arxiv_id)
        tex_dir = paper_dir / "tex"

        paper_dir.mkdir(parents=True, exist_ok=True)
        tex_dir.mkdir(exist_ok=True)

        return {
            'paper_dir': paper_dir,
            'tex_dir': tex_dir,
            'metadata_file': paper_dir / 'metadata.json',
            'references_file': paper_dir / 'references.json',
        }

    def save_metadata(self, arxiv_id: str, paper_data: Dict):
        """Save paper metadata in ISO format."""
        paths = self.create_paper_structure(arxiv_id)

        # format dates to ISO format
        published = paper_data.get('published', '')
        updated = paper_data.get('updated', '')

        # parse and convert to ISO format
        try:
            if isinstance(published, str):
                pub_date = datetime.fromisoformat(published.replace('Z', '+00:00'))
                published_iso = pub_date.date().isoformat()
            else:
                published_iso = str(published)
        except:
            published_iso = str(published)

        # get all revision dates from version_dates if available
        revised_dates = []

        metadata = {
            'title': paper_data.get('title', 'Unknown'),
            'authors': paper_data.get('authors', []),
            'submission_date': published_iso,
            'revised_dates': revised_dates,
            'categories': paper_data.get('categories', []),
            'abstract': paper_data.get('abstract', ''),
            'arxiv_id': arxiv_id,
            'versions': paper_data.get('versions', []),
            'comments': paper_data.get('comments', ''),
            'license': paper_data.get('license', ''),
        }

        with open(paths['metadata_file'], 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved metadata for {arxiv_id}")

    def save_references(self, arxiv_id: str, ref_data: Dict):
        """
        Save references in required format with yyyymm-id keys.

        Expected format:
        {
            "1706-03762": {
                "paper_title": "...",
                "authors": [...],
                "submission_date": "2017-06-12",
                "semantic_scholar_id": "..."
            }
        }
        """
        paths = self.create_paper_structure(arxiv_id)

        references = {}

        if 'references' in ref_data:
            for ref in ref_data['references']:
                # try to extract arXiv ID from externalIds
                ref_arxiv_id = None

                if ref.get('externalIds'):
                    external_ids = ref['externalIds']
                    if 'ArXiv' in external_ids:
                        ref_arxiv_id = external_ids['ArXiv']

                # only include references that have arXiv IDs
                # otherwise skip
                if ref_arxiv_id:
                    formatted_ref_id = self.format_arxiv_id(ref_arxiv_id)

                    # extract authors, only get names
                    authors = []
                    if ref.get('authors'):
                        authors = [author.get('name', 'Unknown') for author in ref['authors']]

                    # parse submission date from year
                    submission_date = ''
                    if ref.get('year'):
                        submission_date = f"{ref['year']}-01-01"

                    references[formatted_ref_id] = {
                        'paper_title': ref.get('title', 'Unknown'),
                        'authors': authors,
                        'submission_date': submission_date,
                        'semantic_scholar_id': ref.get('paperId', '')
                    }

        with open(paths['references_file'], 'w', encoding='utf-8') as f:
            json.dump(references, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(references)} arXiv references for {arxiv_id}")

    def copy_source_files(self, arxiv_id: str, version: str, source_dir: Path):
        """
        Copy .tex files to tex folder and .bib files to paper folder.
        Delete temp directory after copying.
        """
        paths = self.create_paper_structure(arxiv_id)
        tex_dir = paths['tex_dir']
        paper_dir = paths['paper_dir']

        if not source_dir.exists():
            logger.warning(f"Source directory does not exist: {source_dir}")
            return

        tex_count = 0
        bib_count = 0

        for file_path in source_dir.rglob('*'):
            if file_path.is_file():
                file_ext = file_path.suffix.lower()

                if file_ext == '.tex':
                    # Copy .tex files to tex folder, maintaining structure
                    rel_path = file_path.relative_to(source_dir)
                    dest_path = tex_dir / version / rel_path
                    dest_path.parent.mkdir(parents=True, exist_ok=True)

                    try:
                        shutil.copy2(file_path, dest_path)
                        tex_count += 1
                    except Exception as e:
                        logger.debug(f"Could not copy {file_path.name}: {e}")

                elif file_ext == '.bib':
                    dest_path = tex_dir / version / file_path.name
                    dest_path.parent.mkdir(parents=True, exist_ok=True)

                    try:
                        shutil.copy2(file_path, dest_path)
                        bib_count += 1
                    except Exception as e:
                        logger.debug(f"Could not copy {file_path.name}: {e}")

        logger.info(f"Copied {tex_count} .tex files and {bib_count} .bib files for {arxiv_id}")

        # Delete temp directory if configured
        if config.DELETE_TEMP_AFTER_COPY:
            try:
                shutil.rmtree(source_dir)
                logger.debug(f"Deleted temp directory: {source_dir}")
            except Exception as e:
                logger.debug(f"Could not delete temp directory: {e}")


    def is_paper_complete(self, arxiv_id: str) -> bool:
        """Check if a paper has been fully processed."""
        paths = self.create_paper_structure(arxiv_id)

        # check if all required files exist
        has_metadata = paths['metadata_file'].exists()
        has_tex = paths['tex_dir'].exists() and any(paths['tex_dir'].rglob('*.tex'))
        has_references = paths['references_file'].exists()

        return has_metadata and has_tex and has_references