#!/usr/bin/env python3
"""
Download PDF files from arXiv for research papers.

This script reads paper metadata and downloads the corresponding PDF files,
organizing them into category subdirectories.
"""

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set

import jsonlines
import yaml
import requests
from tqdm import tqdm
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

# Type aliases
PaperMetadata = Dict[str, Any]
ArxivCategory = str


def setup_logging(log_file: Path) -> logging.Logger:
    """
    Configure logging to both file and console.

    Args:
        log_file: Path to the log file.

    Returns:
        Configured logger instance.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("arxiv_pdf_downloader")
    logger.setLevel(logging.DEBUG)

    # File handler - detailed logs
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(file_formatter)

    # Console handler - info level
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter("%(levelname)s: %(message)s")
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def load_config(config_file: Path) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_file: Path to the YAML configuration file.

    Returns:
        Dictionary containing configuration data.
    """
    with open(config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_metadata(
    metadata_file: Path, logger: logging.Logger
) -> List[PaperMetadata]:
    """
    Load paper metadata from JSONL file.

    Args:
        metadata_file: Path to the JSONL metadata file.
        logger: Logger instance.

    Returns:
        List of paper metadata dictionaries.
    """
    if not metadata_file.exists():
        logger.error(f"Metadata file not found: {metadata_file}")
        return []

    try:
        with jsonlines.open(metadata_file, "r") as reader:
            papers = list(reader)
        logger.info(f"Loaded {len(papers)} papers from {metadata_file}")
        return papers
    except Exception as e:
        logger.error(f"Failed to load metadata: {e}")
        return []


def get_existing_pdfs(pdf_dir: Path, logger: logging.Logger) -> Set[str]:
    """
    Get set of arXiv IDs for already downloaded PDFs.

    Args:
        pdf_dir: Root directory containing PDF subdirectories.
        logger: Logger instance.

    Returns:
        Set of arXiv IDs that have already been downloaded.
    """
    existing_ids: Set[str] = set()

    if not pdf_dir.exists():
        logger.info(f"PDF directory does not exist yet: {pdf_dir}")
        return existing_ids

    for category_dir in pdf_dir.iterdir():
        if category_dir.is_dir():
            for pdf_file in category_dir.glob("*.pdf"):
                arxiv_id = pdf_file.stem
                existing_ids.add(arxiv_id)

    logger.info(f"Found {len(existing_ids)} existing PDFs")
    return existing_ids


def sanitize_filename(arxiv_id: str) -> str:
    """
    Sanitize arXiv ID for use as filename.

    Args:
        arxiv_id: Raw arXiv ID (e.g., "2401.12345v2").

    Returns:
        Sanitized filename-safe string.
    """
    # Remove version suffix for cleaner filename
    return arxiv_id.split("v")[0]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((requests.RequestException, TimeoutError)),
)
def download_pdf(
    url: str,
    output_path: Path,
    logger: logging.Logger,
    timeout: int = 30,
) -> bool:
    """
    Download a PDF file from the given URL.

    Args:
        url: URL to download from.
        output_path: Path where the PDF should be saved.
        logger: Logger instance.
        timeout: Request timeout in seconds.

    Returns:
        True if download was successful, False otherwise.
    """
    try:
        response = requests.get(url, stream=True, timeout=timeout)
        response.raise_for_status()

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        # Verify file size is reasonable
        file_size = output_path.stat().st_size
        if file_size < 1024:  # Less than 1KB is likely an error page
            output_path.unlink()
            logger.warning(
                f"Downloaded file too small ({file_size} bytes): {
                    output_path.name}"
            )
            return False

        return True

    except requests.RequestException as e:
        logger.error(f"Failed to download {url}: {e}")
        return False
    except IOError as e:
        logger.error(f"Failed to save PDF to {output_path}: {e}")
        return False


def process_category(
    papers: List[PaperMetadata],
    category: ArxivCategory,
    pdf_dir: Path,
    existing_ids: Set[str],
    rate_limit_delay: float,
    max_retries: int,
    timeout: int,
    logger: logging.Logger,
) -> Dict[str, int]:
    """
    Download PDFs for all papers in a category.

    Args:
        papers: List of paper metadata for this category.
        category: arXiv category identifier.
        pdf_dir: Root directory for PDFs.
        existing_ids: Set of already downloaded arXiv IDs.
        rate_limit_delay: Delay between downloads in seconds.
        max_retries: Maximum number of retry attempts.
        timeout: Request timeout in seconds.
        logger: Logger instance.

    Returns:
        Dictionary with counts: downloaded, skipped, failed.
    """
    stats = {"downloaded": 0, "skipped": 0, "failed": 0}

    category_dir = (
        pdf_dir / category.replace(".", "_")
    )  # Sanitize category name
    category_dir.mkdir(parents=True, exist_ok=True)

    for i, paper in enumerate(papers):
        arxiv_id = paper.get("arxiv_id", "")
        pdf_url = paper.get("pdf_url", "")

        if not arxiv_id:
            logger.warning(
                f"Paper missing arxiv_id, skipping: {
                    paper.get(
                        'title', 'unknown')}"
            )
            stats["failed"] += 1
            continue

        if not pdf_url:
            logger.warning(f"Paper {arxiv_id} missing pdf_url, skipping")
            stats["failed"] += 1
            continue

        # Skip if already downloaded
        if arxiv_id in existing_ids:
            stats["skipped"] += 1
            logger.debug(f"Skipping already downloaded: {arxiv_id}")
            continue

        # Rate limiting
        if i > 0:
            time.sleep(rate_limit_delay)

        # Download PDF
        filename = f"{arxiv_id}.pdf"
        output_path = category_dir / filename

        if download_pdf(pdf_url, output_path, logger, timeout):
            stats["downloaded"] += 1
            logger.info(f"Downloaded: {arxiv_id}")
        else:
            stats["failed"] += 1

    return stats


def generate_summary_report(
    stats_by_category: Dict[ArxivCategory, Dict[str, int]],
    start_time: datetime,
    logger: logging.Logger,
) -> None:
    """
    Generate and log a summary report of the download operation.

    Args:
        stats_by_category: Dictionary mapping categories to download stats.
        start_time: Start time of the operation.
        logger: Logger instance.
    """
    elapsed = datetime.now() - start_time

    total_downloaded = sum(s["downloaded"] for s in stats_by_category.values())
    total_skipped = sum(s["skipped"] for s in stats_by_category.values())
    total_failed = sum(s["failed"] for s in stats_by_category.values())

    logger.info("=" * 60)
    logger.info("DOWNLOAD SUMMARY REPORT")
    logger.info("=" * 60)
    logger.info(f"Total execution time: {elapsed}")
    logger.info(
        f"Total papers processed: {
            total_downloaded +
            total_skipped +
            total_failed}"
    )
    logger.info(f"  Downloaded: {total_downloaded}")
    logger.info(f"  Skipped (already exist): {total_skipped}")
    logger.info(f"  Failed: {total_failed}")
    logger.info("")

    logger.info("Results by category:")
    for category, stats in stats_by_category.items():
        logger.info(
            f"  {category}: {stats['downloaded']} downloaded, "
            f"{stats['skipped']} skipped, {stats['failed']} failed"
        )

    logger.info("=" * 60)


def main() -> None:
    """Main entry point for the PDF download script."""
    parser = argparse.ArgumentParser(
        description="Download PDF files from arXiv for research papers."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "settings.yaml",
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=(
            Path(__file__).parent.parent
            / "data"
            / "raw"
            / "metadata"
            / "papers_metadata.jsonl"
        ),
        help="Path to metadata JSONL file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "raw" / "pdfs",
        help="Directory to save PDF files.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=(
            Path(__file__).parent.parent / "data" /
            "logs" / "download_pdfs.log"
        ),
        help="Path to log file.",
    )

    args = parser.parse_args()

    # Setup
    logger = setup_logging(args.log)
    start_time = datetime.now()

    logger.info(f"Starting arXiv PDF download at {start_time}")
    logger.info(f"Config file: {args.config}")
    logger.info(f"Metadata file: {args.metadata}")
    logger.info(f"Output directory: {args.output_dir}")

    # Load configuration
    try:
        config = load_config(args.config)
        download_settings = config.get("download", {})
        rate_limit_delay = download_settings.get("rate_limit_delay", 2)
        max_retries = download_settings.get("max_retries", 3)
        timeout = download_settings.get("timeout", 30)
        logger.info(
            f"Download settings: delay={rate_limit_delay}s, "
            f"retries={max_retries}, timeout={timeout}s"
        )
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return

    # Load metadata
    papers = load_metadata(args.metadata, logger)
    if not papers:
        logger.error("No papers to process. Exiting.")
        return

    # Get existing PDFs
    existing_ids = get_existing_pdfs(args.output_dir, logger)

    # Group papers by primary category
    papers_by_category: Dict[ArxivCategory, List[PaperMetadata]] = {}
    for paper in papers:
        category = paper.get("primary_category", "unknown")
        if category not in papers_by_category:
            papers_by_category[category] = []
        papers_by_category[category].append(paper)

    logger.info(f"Found {len(papers_by_category)} categories")

    # Process each category
    stats_by_category: Dict[ArxivCategory, Dict[str, int]] = {}

    with tqdm(papers_by_category.items(), desc="Downloading PDFs") as pbar:
        for category, category_papers in pbar:
            pbar.set_description(f"Processing {category}")

            stats = process_category(
                papers=category_papers,
                category=category,
                pdf_dir=args.output_dir,
                existing_ids=existing_ids,
                rate_limit_delay=rate_limit_delay,
                max_retries=max_retries,
                timeout=timeout,
                logger=logger,
            )

            stats_by_category[category] = stats
            pbar.set_postfix({
                "downloaded": stats["downloaded"],
                "skipped": stats["skipped"],
                "failed": stats["failed"]
            })

    # Generate summary report
    generate_summary_report(stats_by_category, start_time, logger)

    logger.info("Download complete!")


if __name__ == "__main__":
    main()
