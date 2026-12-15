import psutil
import time
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import logging
import config

logger = logging.getLogger(__name__)


class StatisticsTracker:
    """Track and report statistics for the scraping process."""

    def __init__(self):
        self.stats = {
            'start_time': None,
            'end_time': None,
            'total_duration': 0,

            # Paper statistics
            'papers': {
                'total_identified': 0,
                'total_attempted': 0,
                'successfully_downloaded': 0,
                'failed_downloads': 0,
                'download_success_rate': 0,
            },

            # Version statistics
            'versions': {
                'total_versions': 0,
                'successfully_processed': 0,
                'failed_versions': 0,
            },

            # File size statistics
            'file_sizes': {
                'raw_sizes': [],  # Size before removing figures
                'extracted_sizes': [],  # Size after removing figures
                'total_raw_size': 0,
                'total_extracted_size': 0,
                'average_raw_size': 0,
                'average_extracted_size': 0,
                'space_saved_by_figure_removal': 0,
                'figures_removed': 0,
            },

            # Reference statistics
            'references': {
                'papers_with_references': 0,
                'papers_without_references': 0,
                'total_references': 0,
                'average_references_per_paper': 0,
                'reference_success_rate': 0,
            },

            # Performance metrics
            'performance': {
                'phase_times': {},  # Time for each phase
                'paper_processing_times': [],
                'average_time_per_paper': 0,
                'fastest_paper_time': float('inf'),
                'slowest_paper_time': 0,
            },

            # Memory statistics
            'memory': {
                'initial_ram_mb': 0,
                'peak_ram_mb': 0,
                'average_ram_mb': 0,
                'ram_samples': [],
                'initial_disk_gb': 0,
                'final_disk_gb': 0,
                'disk_space_used_gb': 0,
            },

            # Errors
            'errors': {
                'total_errors': 0,
                'error_types': {},
            }
        }

        self.process = psutil.Process()
        self.current_phase = None
        self.phase_start_time = None
        self.papers_processed_since_save = 0
        self.save_interval = config.STATS_SAVE_INTERVAL

    def start(self):
        """Start tracking."""
        self.stats['start_time'] = datetime.now()
        self.stats['memory']['initial_ram_mb'] = self.process.memory_info().rss / (1024 * 1024)
        self.stats['memory']['initial_disk_gb'] = self._get_disk_usage()
        logger.info("Statistics tracking started")

        # Try to load existing stats if resuming
        self.load_checkpoint()

    def end(self):
        """End tracking and calculate final statistics."""
        self.stats['end_time'] = datetime.now()
        self.stats['total_duration'] = (self.stats['end_time'] - self.stats['start_time']).total_seconds()

        # Calculate final memory stats
        self.stats['memory']['final_disk_gb'] = self._get_disk_usage()
        self.stats['memory']['disk_space_used_gb'] = (
            self.stats['memory']['final_disk_gb'] - self.stats['memory']['initial_disk_gb']
        )

        if self.stats['memory']['ram_samples']:
            self.stats['memory']['average_ram_mb'] = sum(self.stats['memory']['ram_samples']) / len(self.stats['memory']['ram_samples'])

        # Calculate success rates
        if self.stats['papers']['total_attempted'] > 0:
            self.stats['papers']['download_success_rate'] = (
                self.stats['papers']['successfully_downloaded'] / self.stats['papers']['total_attempted']
            ) * 100

        # Calculate reference success rate
        total_ref_attempts = (
            self.stats['references']['papers_with_references'] +
            self.stats['references']['papers_without_references']
        )
        if total_ref_attempts > 0:
            self.stats['references']['reference_success_rate'] = (
                self.stats['references']['papers_with_references'] / total_ref_attempts
            ) * 100

        # Calculate average references per paper
        if self.stats['references']['papers_with_references'] > 0:
            self.stats['references']['average_references_per_paper'] = (
                self.stats['references']['total_references'] /
                self.stats['references']['papers_with_references']
            )

        # Calculate file size averages
        if self.stats['file_sizes']['raw_sizes']:
            self.stats['file_sizes']['average_raw_size'] = (
                sum(self.stats['file_sizes']['raw_sizes']) / len(self.stats['file_sizes']['raw_sizes'])
            )
            self.stats['file_sizes']['total_raw_size'] = sum(self.stats['file_sizes']['raw_sizes'])

        if self.stats['file_sizes']['extracted_sizes']:
            self.stats['file_sizes']['average_extracted_size'] = (
                sum(self.stats['file_sizes']['extracted_sizes']) / len(self.stats['file_sizes']['extracted_sizes'])
            )
            self.stats['file_sizes']['total_extracted_size'] = sum(self.stats['file_sizes']['extracted_sizes'])

        self.stats['file_sizes']['space_saved_by_figure_removal'] = (
            self.stats['file_sizes']['total_raw_size'] - self.stats['file_sizes']['total_extracted_size']
        )

        # Calculate average time per paper
        if self.stats['performance']['paper_processing_times']:
            self.stats['performance']['average_time_per_paper'] = (
                sum(self.stats['performance']['paper_processing_times']) /
                len(self.stats['performance']['paper_processing_times'])
            )
            self.stats['performance']['fastest_paper_time'] = min(self.stats['performance']['paper_processing_times'])
            self.stats['performance']['slowest_paper_time'] = max(self.stats['performance']['paper_processing_times'])

        logger.info("Statistics tracking completed")

    def start_phase(self, phase_name: str):
        """Start tracking a processing phase."""
        self.current_phase = phase_name
        self.phase_start_time = time.time()
        logger.info(f"Started phase: {phase_name}")

    def end_phase(self):
        """End tracking current phase."""
        if self.current_phase and self.phase_start_time:
            duration = time.time() - self.phase_start_time
            self.stats['performance']['phase_times'][self.current_phase] = duration
            logger.info(f"Completed phase '{self.current_phase}' in {duration:.2f}s")
            self.current_phase = None
            self.phase_start_time = None

    def record_paper_identified(self):
        """Record a paper was identified."""
        self.stats['papers']['total_identified'] += 1

    def record_paper_attempt(self):
        """Record a paper download attempt."""
        self.stats['papers']['total_attempted'] += 1

    def record_paper_success(self, processing_time: float):
        """Record successful paper processing."""
        self.stats['papers']['successfully_downloaded'] += 1
        self.stats['performance']['paper_processing_times'].append(processing_time)

    def record_paper_failure(self):
        """Record failed paper processing."""
        self.stats['papers']['failed_downloads'] += 1

    def record_version(self, success: bool = True):
        """Record version processing."""
        self.stats['versions']['total_versions'] += 1
        if success:
            self.stats['versions']['successfully_processed'] += 1
        else:
            self.stats['versions']['failed_versions'] += 1

    def record_file_sizes(self, raw_size: int, extracted_size: int, figures_removed: int = 0):
        """Record file sizes before and after figure removal."""
        self.stats['file_sizes']['raw_sizes'].append(raw_size)
        self.stats['file_sizes']['extracted_sizes'].append(extracted_size)
        self.stats['file_sizes']['figures_removed'] += figures_removed

    def record_references(self, reference_count: int):
        """Record reference extraction."""
        if reference_count > 0:
            self.stats['references']['papers_with_references'] += 1
            self.stats['references']['total_references'] += reference_count
        else:
            self.stats['references']['papers_without_references'] += 1

    def record_error(self, error_type: str):
        """Record an error."""
        self.stats['errors']['total_errors'] += 1
        if error_type not in self.stats['errors']['error_types']:
            self.stats['errors']['error_types'][error_type] = 0
        self.stats['errors']['error_types'][error_type] += 1

    def sample_memory(self):
        """Sample current memory usage."""
        current_ram_mb = self.process.memory_info().rss / (1024 * 1024)
        self.stats['memory']['ram_samples'].append(current_ram_mb)

        if current_ram_mb > self.stats['memory']['peak_ram_mb']:
            self.stats['memory']['peak_ram_mb'] = current_ram_mb

    def _get_disk_usage(self) -> float:
        """Get current disk usage of data directory in GB."""
        total_size = 0
        try:
            for path in config.DATA_DIR.rglob('*'):
                if path.is_file():
                    total_size += path.stat().st_size
        except Exception as e:
            logger.warning(f"Error calculating disk usage: {e}")
        return total_size / (1024 ** 3)  # Convert to GB

    def get_summary(self) -> Dict[str, Any]:
        """Get statistics summary."""
        return self.stats

    def save_to_file(self, output_path: Optional[Path] = None):
        """Save statistics to JSON file."""
        if output_path is None:
            output_path = config.DATA_DIR / 'statistics.json'

        # Convert datetime objects to strings
        stats_copy = self._serialize_stats(self.stats)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(stats_copy, f, indent=2)

        logger.info(f"Statistics saved to {output_path}")

    def save_checkpoint(self):
        """Save incremental checkpoint."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_file = config.STATS_DIR / f'checkpoint_{timestamp}.json'

        # Also save to latest checkpoint
        latest_file = config.STATS_DIR / 'checkpoint_latest.json'

        stats_copy = self._serialize_stats(self.stats)

        for file_path in [checkpoint_file, latest_file]:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(stats_copy, f, indent=2)
            except Exception as e:
                logger.error(f"Error saving checkpoint to {file_path}: {e}")

        logger.info(f"Checkpoint saved to {checkpoint_file}")
        self.papers_processed_since_save = 0

    def load_checkpoint(self):
        """Load latest checkpoint if exists."""
        latest_file = config.STATS_DIR / 'checkpoint_latest.json'

        if latest_file.exists():
            try:
                with open(latest_file, 'r', encoding='utf-8') as f:
                    loaded_stats = json.load(f)

                # Merge loaded stats with current stats
                # Convert string dates back to datetime
                if 'start_time' in loaded_stats and loaded_stats['start_time']:
                    self.stats['start_time'] = datetime.fromisoformat(loaded_stats['start_time'])

                # Merge other stats
                for key in loaded_stats:
                    if key not in ['start_time', 'end_time']:
                        if isinstance(loaded_stats[key], dict):
                            self.stats[key].update(loaded_stats[key])
                        else:
                            self.stats[key] = loaded_stats[key]

                logger.info(f"Resumed from checkpoint: {latest_file}")
            except Exception as e:
                logger.warning(f"Could not load checkpoint: {e}")

    def maybe_save_checkpoint(self):
        """Save checkpoint if interval reached."""
        self.papers_processed_since_save += 1

        if self.papers_processed_since_save >= self.save_interval:
            self.save_checkpoint()

    def _serialize_stats(self, obj):
        """Serialize datetime objects for JSON."""
        if isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, dict):
            return {k: self._serialize_stats(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._serialize_stats(item) for item in obj]
        return obj

    def print_summary(self):
        """Print formatted statistics summary."""
        print("\n" + "=" * 80)
        print("SCRAPING STATISTICS REPORT")
        print("=" * 80)

        # Time information
        print(f"\nTIME INFORMATION:")
        print(f"  Start Time: {self.stats['start_time']}")
        print(f"  End Time: {self.stats['end_time']}")
        print(f"  Total Duration: {timedelta(seconds=int(self.stats['total_duration']))}")

        # Phase times
        print(f"\nPHASE DURATIONS:")
        for phase, duration in self.stats['performance']['phase_times'].items():
            print(f"  {phase}: {timedelta(seconds=int(duration))}")

        # Paper statistics
        print(f"\nPAPER STATISTICS:")
        print(f"  Total Identified: {self.stats['papers']['total_identified']}")
        print(f"  Total Attempted: {self.stats['papers']['total_attempted']}")
        print(f"  Successfully Downloaded: {self.stats['papers']['successfully_downloaded']}")
        print(f"  Failed Downloads: {self.stats['papers']['failed_downloads']}")
        print(f"  Success Rate: {self.stats['papers']['download_success_rate']:.2f}%")

        # Version statistics
        print(f"\nVERSION STATISTICS:")
        print(f"  Total Versions: {self.stats['versions']['total_versions']}")
        print(f"  Successfully Processed: {self.stats['versions']['successfully_processed']}")
        print(f"  Failed Versions: {self.stats['versions']['failed_versions']}")

        # Performance
        print(f"\nPERFORMANCE METRICS:")
        if self.stats['performance']['paper_processing_times']:
            print(f"  Average Time per Paper: {self.stats['performance']['average_time_per_paper']:.2f}s")
            print(f"  Fastest Paper: {self.stats['performance']['fastest_paper_time']:.2f}s")
            print(f"  Slowest Paper: {self.stats['performance']['slowest_paper_time']:.2f}s")

        # File sizes
        print(f"\nFILE SIZE STATISTICS:")
        print(f"  Average Size Before Figure Removal: {self._format_bytes(self.stats['file_sizes']['average_raw_size'])}")
        print(f"  Average Size After Figure Removal: {self._format_bytes(self.stats['file_sizes']['average_extracted_size'])}")
        print(f"  Total Raw Size: {self._format_bytes(self.stats['file_sizes']['total_raw_size'])}")
        print(f"  Total Extracted Size: {self._format_bytes(self.stats['file_sizes']['total_extracted_size'])}")
        print(f"  Space Saved: {self._format_bytes(self.stats['file_sizes']['space_saved_by_figure_removal'])}")
        print(f"  Figures Removed: {self.stats['file_sizes']['figures_removed']}")

        # References
        print(f"\nREFERENCE STATISTICS:")
        print(f"  Papers with References: {self.stats['references']['papers_with_references']}")
        print(f"  Papers without References: {self.stats['references']['papers_without_references']}")
        print(f"  Total References: {self.stats['references']['total_references']}")
        print(f"  Average References per Paper: {self.stats['references']['average_references_per_paper']:.2f}")
        print(f"  Reference Success Rate: {self.stats['references']['reference_success_rate']:.2f}%")

        # Memory
        print(f"\nMEMORY USAGE:")
        print(f"  Initial RAM: {self.stats['memory']['initial_ram_mb']:.2f} MB")
        print(f"  Peak RAM: {self.stats['memory']['peak_ram_mb']:.2f} MB")
        print(f"  Average RAM: {self.stats['memory']['average_ram_mb']:.2f} MB")
        print(f"  Initial Disk Usage: {self.stats['memory']['initial_disk_gb']:.2f} GB")
        print(f"  Final Disk Usage: {self.stats['memory']['final_disk_gb']:.2f} GB")
        print(f"  Disk Space Used: {self.stats['memory']['disk_space_used_gb']:.2f} GB")

        # Errors
        if self.stats['errors']['total_errors'] > 0:
            print(f"\nERROR STATISTICS:")
            print(f"  Total Errors: {self.stats['errors']['total_errors']}")
            print(f"  Error Types:")
            for error_type, count in self.stats['errors']['error_types'].items():
                print(f"    {error_type}: {count}")

        print("\n" + "=" * 80)

    def _format_bytes(self, bytes_value: float) -> str:
        """Format bytes to human readable format."""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if bytes_value < 1024.0:
                return f"{bytes_value:.2f} {unit}"
            bytes_value /= 1024.0
        return f"{bytes_value:.2f} TB"