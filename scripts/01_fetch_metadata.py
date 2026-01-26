#!/usr/bin/env python3
"""
Fetch metadata from arXiv for research papers.

This script retrieves the most recent papers from specified arXiv categories
and saves their metadata to a JSONL file for further processing.
"""

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Any

import yaml
import arxiv
import jsonlines
from tqdm import tqdm
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from langdetect import detect, LangDetectException


# Type aliases
ArxivCategory = str
PaperMetadata = Dict[str, Any]


def setup_logging(log_file: Path) -> logging.Logger:
    """
    Configure logging to both file and console.

    Args:
        log_file: Path to the log file.

    Returns:
        Configured logger instance.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("arxiv_metadata_fetcher")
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


def detect_language(text: str) -> Optional[str]:
    """
    Detect the language of a text string.

    Args:
        text: Text to analyze.

    Returns:
        ISO 639-1 language code or None if detection fails.
    """
    try:
        # Use abstract for language detection
        if text and len(text.strip()) > 50:
            return detect(text)
    except LangDetectException:
        pass
    return None


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((ConnectionError, TimeoutError)),
)
def fetch_papers_from_category(
    category: ArxivCategory,
    max_results: int,
    logger: logging.Logger,
) -> List[arxiv.Result]:
    """
    Fetch papers from a specific arXiv category with retry logic.

    Args:
        category: arXiv category identifier (e.g., "cs.AI").
        max_results: Maximum number of results to fetch.
        logger: Logger instance for recording events.

    Returns:
        List of arXiv paper results.

    Raises:
        arxiv.ArxivError: If fetching fails after retries.
    """
    search = arxiv.Search(
        query=f"cat:{category}",
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    logger.info(f"Fetching {max_results} papers from category {category}")
    results = list(search.results())
    logger.info(f"Retrieved {len(results)} papers from {category}")

    return results


def extract_paper_metadata(
    paper: arxiv.Result,
    primary_category: ArxivCategory,
    logger: logging.Logger,
) -> PaperMetadata:
    """
    Extract comprehensive metadata from an arXiv paper result.

    Args:
        paper: arXiv result object.
        primary_category: The primary category for this paper.
        logger: Logger instance for recording events.

    Returns:
        Dictionary containing paper metadata.
    """
    arxiv_id = paper.entry_id.split("/")[-1]

    # Detect language from abstract
    language = detect_language(paper.summary)

    # Extract categories (primary + all cross-lists)
    categories = paper.categories if hasattr(paper, "categories") else []
    primary_cat = (
        paper.primary_category
        if hasattr(paper, "primary_category")
        else primary_category
    )

    # Extract authors with affiliations if available
    authors = []
    for author in paper.authors:
        author_info = {"name": str(author)}
        # arxiv library doesn't provide affiliations directly
        # This would need additional API calls if needed
        authors.append(author_info)

    metadata: PaperMetadata = {
        "arxiv_id": arxiv_id,
        "title": paper.title,
        "authors": authors,
        "abstract": paper.summary,
        "primary_category": primary_cat,
        "all_categories": categories,
        "submission_date": (
            paper.published.isoformat() if paper.published else None
        ),
        "update_date": paper.updated.isoformat() if paper.updated else None,
        "doi": paper.doi,
        "journal_ref": paper.journal_ref,
        "comments": getattr(paper, "comment", None),
        "language": language,
        "is_english": language == "en" if language else None,
        "pdf_url": paper.pdf_url,
        "entry_id": paper.entry_id,
    }

    return metadata


def process_category(
    category: ArxivCategory,
    papers_per_category: int,
    seen_ids: Set[str],
    logger: logging.Logger,
) -> List[PaperMetadata]:
    """
    Process a single arXiv category and return paper metadata.

    Args:
        category: arXiv category identifier.
        papers_per_category: Number of papers to fetch.
        seen_ids: Set of already processed arXiv IDs.
        logger: Logger instance.

    Returns:
        List of paper metadata for this category.
    """
    metadata_list: List[PaperMetadata] = []

    try:
        papers = fetch_papers_from_category(
            category, papers_per_category, logger
        )
    except Exception as e:
        logger.error(f"Failed to fetch papers from {category}: {e}")
        return metadata_list

    for paper in papers:
        arxiv_id = paper.entry_id.split("/")[-1]

        # Skip if we've already processed this paper
        if arxiv_id in seen_ids:
            logger.debug(f"Skipping duplicate paper {arxiv_id}")
            continue

        try:
            metadata = extract_paper_metadata(paper, category, logger)
            metadata_list.append(metadata)
            seen_ids.add(arxiv_id)
        except Exception as e:
            logger.error(f"Error extracting metadata for {arxiv_id}: {e}")
            continue

    logger.info(f"Processed {len(metadata_list)} new papers from {category}")
    return metadata_list


def generate_summary_report(
    results_by_category: Dict[ArxivCategory, List[PaperMetadata]],
    start_time: datetime,
    total_papers: int,
    logger: logging.Logger,
) -> None:
    """
    Generate and log a summary report of the fetch operation.

    Args:
        results_by_category: Dictionary mapping categories to paper lists.
        start_time: Start time of the operation.
        total_papers: Total number of unique papers fetched.
        logger: Logger instance.
    """
    elapsed = datetime.now() - start_time

    logger.info("=" * 60)
    logger.info("FETCH SUMMARY REPORT")
    logger.info("=" * 60)
    logger.info(f"Total execution time: {elapsed}")
    logger.info(f"Total unique papers retrieved: {total_papers}")
    logger.info("")

    logger.info("Papers per category:")
    for category, papers in results_by_category.items():
        logger.info(f"  {category}: {len(papers)} papers")

    logger.info("")

    # Language distribution
    english_count = sum(
        1 for papers in results_by_category.values()
        for p in papers if p.get("is_english")
    )
    non_english_count = total_papers - english_count

    logger.info("Language distribution:")
    logger.info(f"  English: {english_count}")
    logger.info(f"  Non-English/Unknown: {non_english_count}")

    logger.info("=" * 60)


def validate_output(
    output_file: Path,
    expected_categories: List[str],
    expected_papers_per_category: int,
    logger: logging.Logger,
) -> None:
    """
    Validate the output file and generate warnings for any issues.

    Args:
        output_file: Path to the output JSONL file.
        expected_categories: List of expected categories.
        expected_papers_per_category: Expected papers per category.
        logger: Logger instance.
    """
    if not output_file.exists():
        logger.error(f"Output file {output_file} does not exist!")
        return

    try:
        with jsonlines.open(output_file, "r") as reader:
            papers = list(reader)

        logger.info(f"Validation: Found {len(papers)} papers in output file")

        # Count by primary category
        category_counts: Dict[str, int] = {}
        for paper in papers:
            cat = paper.get("primary_category", "unknown")
            category_counts[cat] = category_counts.get(cat, 0) + 1

        for category in expected_categories:
            count = category_counts.get(category, 0)
            if count < expected_papers_per_category * 0.9:  # Warn if < 90%
                logger.warning(
                    f"Category {category} has only {count} papers "
                    f"(expected ~{expected_papers_per_category})"
                )

        # Verify JSON structure
        for i, paper in enumerate(papers[:5]):  # Check first 5
            required_fields = [
                "arxiv_id", "title", "authors", "abstract",
                "primary_category", "submission_date"
            ]
            missing = [f for f in required_fields if f not in paper]
            if missing:
                logger.warning(
                    f"Paper at index {i} missing fields: {missing}"
                )

    except Exception as e:
        logger.error(f"Validation error: {e}")


def main() -> None:
    """Main entry point for the metadata fetch script."""
    parser = argparse.ArgumentParser(
        description="Fetch metadata from arXiv for research papers."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "categories.yaml",
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            Path(__file__).parent.parent
            / "data"
            / "raw"
            / "metadata"
            / "papers_metadata.jsonl"
        ),
        help="Path to output JSONL file.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=(
            Path(__file__).parent.parent
            / "data"
            / "logs"
            / "fetch_metadata.log"
        ),
        help="Path to log file.",
    )
    parser.add_argument(
        "--papers-per-category",
        type=int,
        default=None,
        help="Override papers per category from config.",
    )

    args = parser.parse_args()

    # Setup
    logger = setup_logging(args.log)
    start_time = datetime.now()

    logger.info(f"Starting arXiv metadata fetch at {start_time}")
    logger.info(f"Config file: {args.config}")
    logger.info(f"Output file: {args.output}")

    # Load configuration
    try:
        config = load_config(args.config)
        categories = list(config["arxiv_categories"].keys())
        fetch_settings = config["fetch_settings"]
        papers_per_category = (
            args.papers_per_category or fetch_settings["papers_per_category"]
        )
        logger.info(f"Configured {len(categories)} categories")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return

    # Create output directory
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Track seen papers to avoid duplicates across categories
    seen_ids: Set[str] = set()

    # Process each category
    results_by_category: Dict[ArxivCategory, List[PaperMetadata]] = {}
    all_metadata: List[PaperMetadata] = []

    with tqdm(categories, desc="Fetching categories") as pbar:
        for category in pbar:
            pbar.set_description(f"Fetching {category}")

            # Respect rate limiting
            if category != categories[0]:  # Don't delay first request
                time.sleep(fetch_settings.get("rate_limit_delay", 3))

            metadata_list = process_category(
                category,
                papers_per_category,
                seen_ids,
                logger,
            )

            results_by_category[category] = metadata_list
            all_metadata.extend(metadata_list)
            pbar.set_postfix({"papers": len(all_metadata)})

    # Save to JSONL
    try:
        with jsonlines.open(args.output, mode="w") as writer:
            writer.write_all(all_metadata)
        logger.info(f"Saved {len(all_metadata)} papers to {args.output}")
    except Exception as e:
        logger.error(f"Failed to save output file: {e}")
        return

    # Generate summary report
    generate_summary_report(
        results_by_category, start_time, len(all_metadata), logger
    )

    # Validate output
    validate_output(args.output, categories, papers_per_category, logger)

    logger.info("Fetch complete!")


if __name__ == "__main__":
    main()
