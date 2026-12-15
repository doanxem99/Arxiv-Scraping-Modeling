"""
Script to update metadata.json with actual file modification dates from .tex files
and remove papers that don't have any LaTeX source files.
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import shutil
import config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'update_metadata.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class MetadataUpdater:
    """Update metadata.json files with actual file dates and clean up empty papers."""

    def __init__(self, papers_dir: Path):
        self.papers_dir = papers_dir
        self.stats = {
            'total_papers': 0,
            'updated_papers': 0,
            'deleted_papers': 0,
            'papers_without_tex': 0,
            'errors': 0
        }

    def get_tex_file_dates(self, tex_dir: Path) -> Dict[str, str]:
        """
        Get modification dates of .tex files in each version directory.

        Args:
            tex_dir: Path to the tex folder (contains v1/, v2/, etc.)

        Returns:
            Dictionary mapping version to date (e.g., {"v1": "2023-12-15", "v2": "2023-12-18"})
        """
        version_dates = {}

        # Find all version directories (v1, v2, v3, etc.)
        version_dirs = sorted([d for d in tex_dir.iterdir() if d.is_dir()])

        if not version_dirs:
            logger.debug(f"No version directories found in {tex_dir}")
            return version_dates

        for version_dir in version_dirs:
            version_name = version_dir.name  # e.g., "v1", "v2"

            # Find all .tex files in this version
            tex_files = list(version_dir.glob('*.tex'))

            if not tex_files:
                logger.debug(f"No .tex files in {version_dir}")
                continue

            # Get the latest modification time among all .tex files
            latest_mtime = max(f.stat().st_mtime for f in tex_files)

            # Convert to ISO date format
            date = datetime.fromtimestamp(latest_mtime).date().isoformat()
            version_dates[version_name] = date

            logger.debug(f"  {version_name}: {date} (from {len(tex_files)} .tex files)")

        return version_dates

    def update_metadata(self, paper_dir: Path) -> bool:
        """
        Update metadata.json with actual file dates.

        Args:
            paper_dir: Path to the paper directory

        Returns:
            True if paper has .tex files, False if should be deleted
        """
        metadata_file = paper_dir / 'metadata.json'
        tex_dir = paper_dir / 'tex'

        # Check if metadata exists
        if not metadata_file.exists():
            logger.warning(f"No metadata.json in {paper_dir.name}")
            return False

        # If there is no folder or files, return empty
        if not tex_dir.exists() or not any(tex_dir.iterdir()):
            logger.info(f"No tex directory or files in {paper_dir.name} - marking for deletion")
            return False

        # Get version dates from actual files
        version_dates = self.get_tex_file_dates(tex_dir)

        if not version_dates:
            logger.info(f"No .tex files found in {paper_dir.name} - marking for deletion")
            return False

        # Load metadata
        try:
            with open(metadata_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        except Exception as e:
            logger.error(f"Error loading metadata from {paper_dir.name}: {e}")
            self.stats['errors'] += 1
            return True  # Keep the paper even if we can't read metadata

        # Update revised_dates (all dates except v1)
        sorted_versions = sorted(version_dates.keys())
        print(sorted_versions)
        sorted_versions = sorted(version_dates.keys(), key=lambda x: (x[1:]))
        if len(sorted_versions) > 1:
            metadata['revised_dates'] = [version_dates[v] for v in sorted_versions[1:]]
        else:
            metadata['revised_dates'] = []

        # Save updated metadata
        try:
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)

            # Log changes if dates were updated
            logger.info(f"✓ Updated {paper_dir.name}:")
            logger.info(f"    Versions: {len(version_dates)}")
            logger.info(f"    Dates: {version_dates}")
            self.stats['updated_papers'] += 1

            return True

        except Exception as e:
            logger.error(f"Error saving metadata for {paper_dir.name}: {e}")
            self.stats['errors'] += 1
            return True  # Keep the paper even if we can't save

    def delete_paper(self, paper_dir: Path):
        """Delete a paper directory that has no .tex files."""
        try:
            shutil.rmtree(paper_dir)
            logger.info(f"✗ Deleted {paper_dir.name} (no .tex files)")
            self.stats['deleted_papers'] += 1
        except Exception as e:
            logger.error(f"Error deleting {paper_dir.name}: {e}")
            self.stats['errors'] += 1

    def process_all_papers(self, delete_empty: bool = True):
        """
        Process all papers in the papers directory.

        Args:
            delete_empty: If True, delete papers without .tex files
        """
        if not self.papers_dir.exists():
            logger.error(f"Papers directory not found: {self.papers_dir}")
            return

        # Get all paper directories
        paper_dirs = sorted([d for d in self.papers_dir.iterdir() if d.is_dir()])
        self.stats['total_papers'] = len(paper_dirs)

        logger.info("="*80)
        logger.info(f"Processing {len(paper_dirs)} papers")
        logger.info(f"Delete empty papers: {delete_empty}")
        logger.info("="*80)

        papers_to_delete = []

        for i, paper_dir in enumerate(paper_dirs, 1):
            logger.info(f"\n[{i}/{len(paper_dirs)}] Processing {paper_dir.name}")

            has_tex = self.update_metadata(paper_dir)

            if not has_tex:
                papers_to_delete.append(paper_dir)
                self.stats['papers_without_tex'] += 1

        # Delete papers without .tex files
        if delete_empty and papers_to_delete:
            logger.info(f"\n{'='*80}")
            logger.info(f"Deleting {len(papers_to_delete)} papers without .tex files")
            logger.info(f"{'='*80}")

            for paper_dir in papers_to_delete:
                self.delete_paper(paper_dir)
        elif papers_to_delete:
            logger.info(f"\n{'='*80}")
            logger.info(f"Found {len(papers_to_delete)} papers without .tex files (not deleted)")
            logger.info(f"{'='*80}")
            for paper_dir in papers_to_delete:
                logger.info(f"  - {paper_dir.name}")

    def print_summary(self):
        """Print summary statistics."""
        logger.info(f"\n{'='*80}")
        logger.info("SUMMARY")
        logger.info(f"{'='*80}")
        logger.info(f"Total papers processed:       {self.stats['total_papers']}")
        logger.info(f"Papers with updated dates:    {self.stats['updated_papers']}")
        logger.info(f"Papers without .tex files:    {self.stats['papers_without_tex']}")
        logger.info(f"Papers deleted:               {self.stats['deleted_papers']}")
        logger.info(f"Errors:                       {self.stats['errors']}")
        logger.info(f"{'='*80}")

        remaining_papers = self.stats['total_papers'] - self.stats['deleted_papers']
        logger.info(f"\nRemaining papers: {remaining_papers}")

        if self.stats['deleted_papers'] > 0:
            deletion_rate = (self.stats['deleted_papers'] / self.stats['total_papers']) * 100
            logger.info(f"Deletion rate: {deletion_rate:.1f}%")