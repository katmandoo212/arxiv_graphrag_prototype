#!/usr/bin/env python3
"""
Extract clean text content from downloaded PDFs.

This script iterates through downloaded PDFs and extracts text content,
applying cleaning rules to remove headers, footers, and reference sections.
"""

import argparse
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pypdf import PdfReader
from tqdm import tqdm

# Type aliases
ExtractionStats = Dict[str, Any]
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

    logger = logging.getLogger("arxiv_text_extractor")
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


def is_reference_section(text: str) -> bool:
    """
    Check if text appears to be part of the references section.

    Args:
        text: Text to analyze.

    Returns:
        True if text appears to be in references section.
    """
    # Common reference section headings
    reference_patterns = [
        r"^\s*(references|bibliography)\s*$",
        r"^\s*(references|bibliography)\s+\d*$",
    ]

    # Check for reference section heading
    for pattern in reference_patterns:
        if re.match(pattern, text, re.IGNORECASE):
            return True

    return False


def is_page_header_footer(text: str, page_num: int, total_pages: int) -> bool:
    """
    Heuristic detection of page headers and footers.

    Args:
        text: Text to analyze.
        page_num: Current page number (0-indexed).
        total_pages: Total number of pages.

    Returns:
        True if text appears to be a header or footer.
    """
    # Very short text on many pages is likely a header/footer
    if len(text.strip()) < 50:
        return True

    # Common footer patterns (page numbers, copyright notices)
    footer_patterns = [
        r"^\d+$",  # Just a page number
        r"^\d+\s*/\s*\d+$",  # Page numbers like "1/10"
        r"^\d+\s+of\s+\d+$",  # "1 of 10"
        r"\d{1,3}\s*$",  # Page number at end
    ]

    for pattern in footer_patterns:
        if re.match(pattern, text.strip()):
            return True

    # ArXiv footer pattern
    if "arXiv:" in text.lower() and len(text.strip()) < 150:
        return True

    # Copyright notices
    copyright_patterns = [
        r"copyright\s+\(c\)",
        r"\d{4}\s+ieee",
        r"\d{4}\s+acm",
        r"springer",
    ]

    for pattern in copyright_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return True

    return False


def extract_text_from_pdf(
    pdf_path: Path,
    logger: logging.Logger,
    max_pages: int = 50,
) -> tuple[str, Optional[ExtractionStats]]:
    """
    Extract text from a PDF file with cleaning.

    Args:
        pdf_path: Path to the PDF file.
        max_pages: Maximum number of pages to process.
        logger: Logger instance.

    Returns:
        Tuple of (extracted_text, stats) or (None, None) if extraction fails.
    """
    try:
        reader = PdfReader(str(pdf_path))
        num_pages = len(reader.pages)

        # Limit pages if configured
        pages_to_process = min(num_pages, max_pages)

        extracted_pages: List[str] = []
        references_start_page = None

        for page_idx in range(pages_to_process):
            page = reader.pages[page_idx]
            page_text = page.extract_text()

            if not page_text:
                continue

            # Check if we've hit references
            if is_reference_section(page_text.strip().split("\n")[0]):
                references_start_page = page_idx
                break

            # Clean page text
            lines = page_text.split("\n")
            cleaned_lines: List[str] = []

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Skip headers/footers (heuristic)
                if is_page_header_footer(line, page_idx, num_pages):
                    continue

                cleaned_lines.append(line)

            if cleaned_lines:
                extracted_pages.append("\n".join(cleaned_lines))

        if not extracted_pages:
            logger.warning(f"No text extracted from {pdf_path.name}")
            return None, None

        # Join all pages
        full_text = "\n\n".join(extracted_pages)

        # Final cleanup
        # Remove excessive lines
        full_text = re.sub(r"\n{3,}", "\n\n", full_text)
        full_text = re.sub(r" +", " ", full_text)  # Remove extra spaces

        stats: ExtractionStats = {
            "total_pages": num_pages,
            "pages_processed": pages_to_process,
            "references_page": references_start_page,
            "character_count": len(full_text),
            "word_count": len(full_text.split()),
        }

        return full_text, stats

    except Exception as e:
        logger.error(f"Failed to extract text from {pdf_path.name}: {e}")
        return None, None


def process_category_dir(
    category_dir: Path,
    output_dir: Path,
    extraction_config: Dict[str, Any],
    logger: logging.Logger,
) -> Dict[str, int]:
    """
    Process all PDFs in a category directory.

    Args:
        category_dir: Directory containing PDFs for a category.
        output_dir: Directory to save extracted text.
        extraction_config: Text extraction configuration.
        logger: Logger instance.

    Returns:
        Dictionary with counts: extracted, failed.
    """
    stats = {"extracted": 0, "failed": 0}

    max_pages = extraction_config.get("max_pages", 50)

    # Create corresponding output directory
    category_name = category_dir.name
    output_category_dir = output_dir / category_name
    output_category_dir.mkdir(parents=True, exist_ok=True)

    # Process each PDF
    pdf_files = list(category_dir.glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDFs in {category_name}")

    for pdf_path in pdf_files:
        arxiv_id = pdf_path.stem
        output_path = output_category_dir / f"{arxiv_id}.txt"

        # Skip if already extracted
        if output_path.exists():
            stats["extracted"] += 1
            logger.debug(f"Skipping already extracted: {arxiv_id}")
            continue

        # Extract text
        text, extract_stats = extract_text_from_pdf(
            pdf_path,
            max_pages=max_pages,
            logger=logger,
        )

        if text is None:
            stats["failed"] += 1
            continue

        # Save extracted text
        try:
            with open(
                output_path, "w", encoding="utf-8", errors="replace"
            ) as f:
                f.write(text)

            # Save stats alongside text (optional metadata file)
            stats_path = output_category_dir / f"{arxiv_id}_stats.json"
            with open(stats_path, "w", encoding="utf-8") as f:
                json.dump(extract_stats, f, indent=2)

            stats["extracted"] += 1
            logger.debug(f"Extracted text from {arxiv_id}")

        except IOError as e:
            logger.error(f"Failed to save extracted text for {arxiv_id}: {e}")
            stats["failed"] += 1

    return stats


def generate_manifest(
    pdf_dir: Path,
    output_dir: Path,
    manifest_path: Path,
    logger: logging.Logger,
) -> None:
    """
    Generate a manifest file listing all extracted papers.

    Args:
        pdf_dir: Directory containing PDFs.
        output_dir: Directory containing extracted text.
        manifest_path: Path to save manifest file.
        logger: Logger instance.
    """
    manifest: List[Dict[str, Any]] = []

    for category_dir in output_dir.iterdir():
        if not category_dir.is_dir():
            continue

        category_name = category_dir.name

        for text_file in category_dir.glob("*.txt"):
            # Skip stats files
            if text_file.name.endswith("_stats.json"):
                continue

            arxiv_id = text_file.stem

            # Try to load stats
            stats_path = text_file.parent / f"{arxiv_id}_stats.json"
            stats = {}
            if stats_path.exists():
                try:
                    with open(stats_path, "r", encoding="utf-8") as f:
                        stats = json.load(f)
                except Exception:
                    pass

            # Check if PDF exists
            pdf_path = pdf_dir / category_name / f"{arxiv_id}.pdf"
            pdf_exists = pdf_path.exists()

            manifest.append({
                "arxiv_id": arxiv_id,
                "category": category_name,
                "text_path": str(text_file.relative_to(output_dir)),
                "pdf_path": (
                    str(pdf_path.relative_to(pdf_dir)) if pdf_exists else None
                ),
                "stats": stats,
            })

    try:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        logger.info(
            f"Saved manifest with {len(manifest)} entries to {manifest_path}"
        )
    except Exception as e:
        logger.error(f"Failed to save manifest: {e}")


def generate_summary_report(
    stats_by_category: Dict[ArxivCategory, Dict[str, int]],
    start_time: datetime,
    logger: logging.Logger,
) -> None:
    """
    Generate and log a summary report of the extraction operation.

    Args:
        stats_by_category: Dictionary mapping categories to extraction stats.
        start_time: Start time of the operation.
        logger: Logger instance.
    """
    elapsed = datetime.now() - start_time

    total_extracted = sum(s["extracted"] for s in stats_by_category.values())
    total_failed = sum(s["failed"] for s in stats_by_category.values())

    logger.info("=" * 60)
    logger.info("EXTRACTION SUMMARY REPORT")
    logger.info("=" * 60)
    logger.info(f"Total execution time: {elapsed}")
    logger.info(f"Total papers processed: {total_extracted + total_failed}")
    logger.info(f"  Extracted: {total_extracted}")
    logger.info(f"  Failed: {total_failed}")
    logger.info("")

    logger.info("Results by category:")
    for category, stats in stats_by_category.items():
        logger.info(
            f"  {category}: {
                stats['extracted']} extracted, {
                stats['failed']} failed"
        )

    logger.info("=" * 60)


def main() -> None:
    """Main entry point for the text extraction script."""
    parser = argparse.ArgumentParser(
        description="Extract clean text content from downloaded PDFs."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "settings.yaml",
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "raw" / "pdfs",
        help="Directory containing PDF files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            Path(__file__).parent.parent
            / "data"
            / "processed"
            / "extracted_text"
        ),
        help="Directory to save extracted text.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=(
            Path(__file__).parent.parent / "data" / "logs" / "extract_text.log"
        ),
        help="Path to log file.",
    )

    args = parser.parse_args()

    # Setup
    logger = setup_logging(args.log)
    start_time = datetime.now()

    logger.info(f"Starting text extraction at {start_time}")
    logger.info(f"Config file: {args.config}")
    logger.info(f"PDF directory: {args.pdf_dir}")
    logger.info(f"Output directory: {args.output_dir}")

    # Load configuration
    try:
        config = load_config(args.config)
        extraction_config = config.get("extraction", {})
        logger.info(f"Extraction config: {extraction_config}")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return

    # Check PDF directory
    if not args.pdf_dir.exists():
        logger.error(f"PDF directory not found: {args.pdf_dir}")
        return

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Get all category directories
    category_dirs = [d for d in args.pdf_dir.iterdir() if d.is_dir()]
    logger.info(f"Found {len(category_dirs)} category directories")

    if not category_dirs:
        logger.warning(
            "No category directories found. Run 02_download_pdfs.py first.")
        return

    # Process each category
    stats_by_category: Dict[ArxivCategory, Dict[str, int]] = {}

    with tqdm(category_dirs, desc="Extracting text") as pbar:
        for category_dir in pbar:
            pbar.set_description(f"Processing {category_dir.name}")

            stats = process_category_dir(
                category_dir,
                args.output_dir,
                extraction_config,
                logger,
            )

            stats_by_category[category_dir.name] = stats
            pbar.set_postfix({
                "extracted": stats["extracted"],
                "failed": stats["failed"]
            })

    # Generate manifest
    manifest_path = args.output_dir.parent / "extraction_manifest.json"
    generate_manifest(args.pdf_dir, args.output_dir, manifest_path, logger)

    # Generate summary report
    generate_summary_report(stats_by_category, start_time, logger)

    logger.info("Extraction complete!")


if __name__ == "__main__":
    main()
