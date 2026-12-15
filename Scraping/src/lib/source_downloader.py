import tarfile
import gzip
import logging
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
import config
import requests

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOGS_DIR / 'downloader.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class SourceDownloader:
    """Download and extract arXiv paper sources with figure removal."""

    def __init__(self, stats_tracker=None, paper_organizer=None):
        self.temp_dir = config.TEMP_DIR
        self.figure_extensions = config.FIGURE_EXTENSIONS
        self.stats = stats_tracker
        self.organizer = paper_organizer

    def download_paper_source(self, arxiv_id: str, version: str) -> Optional[Path]:
        """
        Download source files for a specific paper version.
        --------
        Params:
            arxiv_id: arXiv identifier (e.g., "2312.15844")
            version: Version string (e.g., "2312.15844v1")

        Returns:
            Path to the downloaded .tar.gz file, or None on failure.
        """
        try:
            # Create temporary directory for this version
            version_temp_dir = self.temp_dir / arxiv_id / version
            tar_path = version_temp_dir / f"{version}.tar.gz"

            logger.info(f"Downloading source for {version}")
            version_temp_dir.mkdir(parents=True, exist_ok=True)

            # Download source for the specific version
            # Construct the source URL manually for the specific version
            source_url = f"https://arxiv.org/e-print/{version}"

            try:
                response = requests.get(source_url, timeout=30)
                response.raise_for_status()

                # Save the downloaded content
                with open(tar_path, 'wb') as f:
                    f.write(response.content)

                logger.info(f"Downloaded {version}")
                return tar_path

            except requests.exceptions.RequestException as e:
                logger.error(f"Error downloading from {source_url}: {e}")
                if self.stats:
                    self.stats.record_error(f"Download request error: {type(e).__name__}")
                return None

        except StopIteration:
            logger.warning(f"Paper {version} not found in arXiv")
            if self.stats:
                self.stats.record_error("Paper not found")
            return None
        except Exception as e:
            logger.error(f"Error downloading {version}: {e}")
            if self.stats:
                self.stats.record_error(f"Download error: {type(e).__name__}")
            return None

    def get_directory_size(self, directory: Path) -> int:
        """
        Get total size of directory in bytes.
        --------
        Params:
            directory: Path to the directory

        Returns:
            Total size in bytes
        """
        total_size = 0
        try:
            for path in directory.rglob('*'):
                if path.is_file():
                    total_size += path.stat().st_size
        except Exception as e:
            logger.error(f"Error calculating directory size: {e}")
        return total_size

    def remove_figures_from_directory(self, directory: Path) -> int:
        """
        Remove figure files from a directory.
        --------
        Params:
            directory: Path to the directory

        Returns:
            Number of figure files removed
        """
        removed_count = 0

        try:
            for file_path in directory.rglob('*'):
                if file_path.is_file():
                    if any(file_path.suffix.lower() == ext for ext in self.figure_extensions):
                        try:
                            file_path.unlink()
                            removed_count += 1
                            logger.debug(f"Removed figure: {file_path.name}")
                        except Exception as e:
                            logger.debug(f"Could not remove {file_path.name}: {e}")

            if removed_count > 0:
                logger.info(f"Removed {removed_count} figure files from {directory.name}")

        except Exception as e:
            logger.error(f"Error removing figures from {directory}: {e}")
            if self.stats:
                self.stats.record_error(f"Figure removal error: {type(e).__name__}")

        return removed_count

    def extract_nested_archives(self, directory: Path, depth: int = 0, max_depth: int = 3):
        """
        Recursively extract nested tar/tar.gz files.
        --------
        Params:
            directory: Directory to search for archives
            depth: Current recursion depth
            max_depth: Maximum recursion depth to prevent infinite loops

        Returns:
            None
        """
        if depth >= max_depth:
            logger.warning(f"Maximum extraction depth ({max_depth}) reached")
            return

        archive_extensions = ['.tar', '.tar.gz', '.tgz', '.gz']

        for file_path in list(directory.rglob('*')):
            if not file_path.is_file():
                continue

            # Check if it's an archive
            is_archive = any(
                str(file_path).endswith(ext) for ext in archive_extensions
            )

            if not is_archive:
                continue

            try:
                extract_subdir = file_path.parent / file_path.stem
                extract_subdir.mkdir(exist_ok=True)

                logger.debug(f"Extracting nested archive: {file_path.name}")

                # Try different extraction methods
                extracted = False

                # Method 1: tar.gz
                if str(file_path).endswith(('.tar.gz', '.tgz')):
                    try:
                        with tarfile.open(file_path, 'r:gz') as tar:
                            tar.extractall(path=extract_subdir)
                        extracted = True
                    except Exception:
                        pass

                # Method 2: plain tar
                if not extracted and str(file_path).endswith('.tar'):
                    try:
                        with tarfile.open(file_path, 'r:') as tar:
                            tar.extractall(path=extract_subdir)
                        extracted = True
                    except Exception:
                        pass

                # Method 3: plain gzip (decompress to single file)
                if not extracted and str(file_path).endswith('.gz'):
                    try:
                        output_file = extract_subdir.parent / file_path.stem
                        with gzip.open(file_path, 'rb') as f_in:
                            with open(output_file, 'wb') as f_out:
                                shutil.copyfileobj(f_in, f_out)
                        extracted = True
                        # If it's a .tar after decompression, extract it
                        if output_file.suffix == '.tar':
                            try:
                                with tarfile.open(output_file, 'r:') as tar:
                                    tar.extractall(path=extract_subdir)
                                output_file.unlink()
                            except Exception:
                                pass
                    except Exception:
                        pass

                if extracted:
                    # Remove the archive file after successful extraction
                    file_path.unlink()
                    logger.debug(f"Extracted and removed: {file_path.name}")

                    # Recursively extract nested archives
                    self.extract_nested_archives(extract_subdir, depth + 1, max_depth)
                else:
                    logger.debug(f"Could not extract: {file_path.name}")

            except Exception as e:
                logger.debug(f"Error extracting nested archive {file_path.name}: {e}")

    def extract_tarball(self, tar_path: Path, arxiv_id: str, version: str) -> Tuple[Optional[Path], int, int, int]:
        """
        Extract a .tar.gz file and remove figures.
        --------
        Params:
            tar_path: Path to the .tar.gz file
            arxiv_id: arXiv identifier
            version: Version string

        Returns:
            Tuple of (extract_dir, raw_size, extracted_size, figures_removed)
        """
        if not tar_path or not tar_path.exists():
            logger.warning(f"Tar file not found: {tar_path}")
            return None, 0, 0, 0

        extract_dir = self.temp_dir / arxiv_id / version / "extracted"
        try:
            extract_dir.mkdir(parents=True, exist_ok=True)

            # Get raw size
            raw_size = tar_path.stat().st_size

            logger.info(f"Extracting {tar_path.name} ({raw_size} bytes)")

            extracted = False

            # Try multiple extraction methods
            # Method 1: tar.gz
            try:
                with tarfile.open(tar_path, 'r:gz') as tar:
                    tar.extractall(path=extract_dir)
                extracted = True
                logger.debug("Extracted as tar.gz")
            except (tarfile.ReadError, gzip.BadGzipFile) as e:
                logger.debug(f"Not a gzipped tar: {e}")

            # Method 2: plain tar
            if not extracted:
                try:
                    with tarfile.open(tar_path, 'r:') as tar:
                        tar.extractall(path=extract_dir)
                    extracted = True
                    logger.debug("Extracted as plain tar")
                except tarfile.ReadError as e:
                    logger.debug(f"Not a plain tar: {e}")

            # Method 3: gzip only (decompress then check if tar)
            if not extracted:
                try:
                    decompressed_path = extract_dir / "decompressed.tar"
                    with gzip.open(tar_path, 'rb') as f_in:
                        with open(decompressed_path, 'wb') as f_out:
                            shutil.copyfileobj(f_in, f_out)

                    # Try to open as tar
                    try:
                        with tarfile.open(decompressed_path, 'r:') as tar:
                            tar.extractall(path=extract_dir)
                        decompressed_path.unlink()
                        extracted = True
                        logger.debug("Extracted as gzip -> tar")
                    except tarfile.ReadError:
                        # It's just a gzipped file, not a tar
                        extracted = True
                        logger.debug("Extracted as plain gzip")

                except (gzip.BadGzipFile, OSError) as e:
                    logger.debug(f"Not gzipped: {e}")

            # Method 4: Copy as-is (might be a single .tex file)
            if not extracted:
                logger.warning(f"Could not extract {tar_path.name}, copying as-is")
                shutil.copy(tar_path, extract_dir / tar_path.name)
                extracted = True

            # Extract any nested archives (tar/tar.gz inside)
            logger.debug("Checking for nested archives...")
            self.extract_nested_archives(extract_dir)

            # Remove figures
            figures_removed = self.remove_figures_from_directory(extract_dir)

            # Delete raw file if configured
            if config.DELETE_RAW_AFTER_EXTRACT:
                try:
                    tar_path.unlink()
                    logger.debug(f"Deleted raw file: {tar_path.name}")
                except Exception as e:
                    logger.debug(f"Could not delete raw file: {e}")

            # Get size after figure removal (only .tex and .bib files)
            extracted_size = 0
            tex_bib_files = []
            for file_path in extract_dir.rglob('*'):
                if file_path.is_file():
                    if file_path.suffix.lower() in ['.tex', '.bib', '.sty', '.cls', '.bst']:
                        extracted_size += file_path.stat().st_size
                        tex_bib_files.append(file_path.name)

            if tex_bib_files:
                logger.info(f"Found {len(tex_bib_files)} LaTeX files")
            else:
                logger.warning(f"No LaTeX files found in {version}")

            logger.info(f"Extracted {version}: {raw_size} -> {extracted_size} bytes ({figures_removed} figures removed)")

            return extract_dir, raw_size, extracted_size, figures_removed

        except Exception as e:
            logger.error(f"Error extracting {tar_path}: {e}")
            if self.stats:
                self.stats.record_error(f"Extraction error: {type(e).__name__}")
            return None, 0, 0, 0

    def download_and_extract_version(self, arxiv_id: str, version: str) -> bool:
        """
        Download and extract a single version.
        --------
        Params:
            arxiv_id: arXiv identifier
            version: Version string

        Returns:
            True on success, False on failure
        """
        try:
            # Download
            tar_path = self.download_paper_source(arxiv_id, version)

            if not tar_path:
                if self.stats:
                    self.stats.record_version(success=False)
                return False

            # Extract
            extract_dir, raw_size, extracted_size, figures_removed = self.extract_tarball(
                tar_path, arxiv_id, version
            )

            if extract_dir:
                # Copy extracted files to organized structure
                if self.organizer:
                    try:
                        self.organizer.copy_source_files(arxiv_id, version, extract_dir)
                        logger.info(f"Success: Organized {version}")
                    except Exception as e:
                        logger.error(f"Error organizing files: {e}")

                if self.stats:
                    self.stats.record_file_sizes(raw_size, extracted_size, figures_removed)
                    self.stats.record_version(success=True)

                # Clean up temp directory if configured
                if config.DELETE_TEMP_AFTER_COPY:
                    try:
                        shutil.rmtree(extract_dir)
                        logger.debug(f"Cleaned up temp dir for {version}")
                    except Exception as e:
                        logger.debug(f"Could not clean up temp: {e}")

                return True
            else:
                if self.stats:
                    self.stats.record_version(success=False)
                return False

        except Exception as e:
            logger.error(f"Error processing {version}: {e}")
            if self.stats:
                self.stats.record_error(f"Processing error: {type(e).__name__}")
                self.stats.record_version(success=False)
            return False