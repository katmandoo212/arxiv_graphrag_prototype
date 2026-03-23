#!/usr/bin/env python3
"""
Script 13: Incremental Updates - Fetch and process new arXiv papers.

This script handles incremental updates by:
1. Tracking the last fetched date in the database
2. Fetching only new papers from arXiv
3. Processing new papers (download PDFs, extract text, generate embeddings)
4. Updating the citation graph

Usage:
    python scripts/13_update_papers.py
    python scripts/13_update_papers.py --force --days 7
    python scripts/13_update_papers.py --skip-download --skip-embeddings
    python scripts/13_update_papers.py --dry-run
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import arxiv
import yaml
from neo4j import GraphDatabase
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
from ollama_embedder import OllamaEmbedder
from lib.job_tracker import JobTracker


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """Set up logging configuration."""
    log_file = Path(config.get("log_dir", "data/logs")) / "13_update_papers.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("incremental_updates")
    logger.setLevel(logging.DEBUG)

    # File handler - detailed logs
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(file_formatter)

    # Console handler - info and above
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter("%(levelname)s: %(message)s")
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


class IncrementalUpdater:
    """Handle incremental updates for arXiv papers."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
        ollama_url: str = "http://localhost:11434",
        categories_path: Optional[Path] = None,
        data_dir: Optional[Path] = None,
    ):
        """
        Initialize the incremental updater.

        Args:
            neo4j_uri: Neo4j connection URI
            neo4j_username: Neo4j username
            neo4j_password: Neo4j password
            ollama_url: Ollama API URL
            categories_path: Path to categories configuration
            data_dir: Directory for data files
        """
        self.driver = GraphDatabase.driver(
            neo4j_uri, auth=(neo4j_username, neo4j_password)
        )
        self.ollama = OllamaEmbedder(base_url=ollama_url)

        # Paths
        self.categories_path = categories_path or Path("config/categories.yaml")
        self.data_dir = data_dir or Path("data")
        self.raw_dir = self.data_dir / "raw"
        self.pdfs_dir = self.data_dir / "pdfs"

        self.logger = logging.getLogger("incremental_updates")

    def close(self):
        """Close Neo4j driver and Ollama session."""
        self.driver.close()
        self.ollama.close()

    def get_last_fetch_date(self) -> Optional[datetime]:
        """
        Get the last fetch date from the database.

        Returns:
            The last fetch date as a datetime object, or None if not found.
        """
        with self.driver.session() as session:
            result = session.run("""
                MATCH (p:Paper)
                WHERE p.submission_date IS NOT NULL
                RETURN max(p.submission_date) AS last_date
            """)
            record = result.single()
            if record and record["last_date"]:
                # Parse the date string
                date_str = record["last_date"]
                try:
                    return datetime.fromisoformat(date_str.replace('Z', '+00:00'))
                except (ValueError, AttributeError):
                    return None
        return None

    def set_last_fetch_date(self, date: datetime) -> None:
        """
        Update the last fetch date in configuration.

        Args:
            date: The new last fetch date
        """
        config_file = Path("config/update_config.yaml")
        config_file.parent.mkdir(parents=True, exist_ok=True)

        if config_file.exists():
            with open(config_file, "r") as f:
                config = yaml.safe_load(f) or {}
        else:
            config = {}

        config["last_fetch_date"] = date.isoformat()

        with open(config_file, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

        self.logger.info(f"Updated last_fetch_date to {date.isoformat()}")

    def get_latest_date_in_db(self) -> Optional[datetime]:
        """
        Get the latest submission date in the database.

        Returns:
            The latest date as a datetime object, or None if no papers found.
        """
        with self.driver.session() as session:
            result = session.run("""
                MATCH (p:Paper)
                WHERE p.submission_date IS NOT NULL
                RETURN p.submission_date AS date
                ORDER BY p.submission_date DESC
                LIMIT 1
            """)
            record = result.single()
            if record and record["date"]:
                try:
                    # Parse various date formats
                    date_str = record["date"]
                    return datetime.fromisoformat(date_str.replace('Z', '+00:00'))
                except (ValueError, AttributeError):
                    return None
        return None

    def get_categories(self) -> List[str]:
        """
        Load arXiv categories from configuration.

        Returns:
            List of category codes
        """
        if not self.categories_path.exists():
            # Default categories
            return ["cs.AI", "cs.LG", "cs.CV", "cs.CL", "cs.NE"]

        with open(self.categories_path, "r") as f:
            config = yaml.safe_load(f)
            return config.get("categories", ["cs.AI", "cs.LG", "cs.CV"])

    def fetch_new_papers(
        self,
        days: int = 7,
        max_results: int = 100,
        dry_run: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Fetch new papers from arXiv since the last fetch date.

        Args:
            days: Number of days to look back (if no last fetch date)
            max_results: Maximum number of papers to fetch
            dry_run: If True, don't actually fetch (just show what would be fetched)

        Returns:
            List of paper metadata dictionaries
        """
        categories = self.get_categories()
        last_date = self.get_latest_date_in_db()

        if last_date:
            # Look for papers after the last date
            start_date = last_date
            self.logger.info(f"Fetching papers published after {start_date.date()}")
        else:
            # No papers in DB, look at recent papers
            start_date = datetime.now() - timedelta(days=days)
            self.logger.info(f"No previous papers found, fetching from {start_date.date()}")

        if dry_run:
            self.logger.info(f"DRY RUN: Would fetch papers from categories: {categories}")
            return []

        # Use arxiv client to fetch papers
        # Note: arxiv API doesn't support date filtering directly,
        # so we'll fetch and filter client-side
        all_papers = []
        seen_ids = set()

        for category in categories:
            self.logger.info(f"Fetching papers from category: {category}")
            try:
                search = arxiv.Search(
                    query=f"cat:{category}",
                    max_results=max_results,
                    sort_by=arxiv.SortCriterion.SubmittedDate,
                    sort_order=arxiv.SortOrder.Descending,
                )

                for result in search.results():
                    arxiv_id = result.get_short_id()

                    # Skip if already seen
                    if arxiv_id in seen_ids:
                        continue
                    seen_ids.add(arxiv_id)

                    # Parse the published date
                    published_date = result.published
                    if published_date.tzinfo:
                        published_date = published_date.replace(tzinfo=None)

                    # Skip if before last date
                    if last_date and published_date <= last_date:
                        continue

                    # Build metadata
                    paper = {
                        "arxiv_id": arxiv_id,
                        "title": result.title,
                        "authors": [a.name for a in result.authors],
                        "summary": result.summary,
                        "published": published_date.isoformat(),
                        "primary_category": result.primary_category,
                        "categories": result.categories,
                        "doi": result.doi,
                        "journal_ref": result.journal_ref,
                    }

                    # Extract year and month
                    paper["year"] = published_date.year
                    paper["month"] = published_date.month

                    all_papers.append(paper)

                    if len(all_papers) >= max_results:
                        break

            except Exception as e:
                self.logger.error(f"Error fetching from category {category}: {e}")

        self.logger.info(f"Fetched {len(all_papers)} new papers")
        return all_papers

    def save_new_papers(self, papers: List[Dict[str, Any]]) -> Path:
        """
        Save new papers to a JSONL file.

        Args:
            papers: List of paper metadata dictionaries

        Returns:
            Path to the saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.raw_dir / f"new_papers_{timestamp}.jsonl"

        self.raw_dir.mkdir(parents=True, exist_ok=True)

        with jsonlines.open(output_file, "w") as writer:
            for paper in papers:
                writer.write(paper)

        self.logger.info(f"Saved {len(papers)} papers to {output_file}")
        return output_file

    def import_to_neo4j(self, metadata_file: Path) -> int:
        """
        Import new papers to Neo4j.

        Args:
            metadata_file: Path to the JSONL file with paper metadata

        Returns:
            Number of papers imported
        """
        self.logger.info(f"Importing papers from {metadata_file}")

        # Run the import script
        import_script = Path(__file__).parent / "05_import_to_neo4j.py"
        result = subprocess.run(
            [sys.executable, str(import_script), "--input", str(metadata_file)],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            self.logger.error(f"Import failed: {result.stderr}")
            return 0

        # Count imported papers
        with jsonlines.open(metadata_file) as reader:
            imported_count = sum(1 for _ in reader)

        self.logger.info(f"Imported {imported_count} papers to Neo4j")
        return imported_count

    def download_pdfs(self, arxiv_ids: List[str], dry_run: bool = False) -> int:
        """
        Download PDFs for new papers.

        Args:
            arxiv_ids: List of arXiv IDs to download
            dry_run: If True, don't actually download

        Returns:
            Number of PDFs downloaded
        """
        if not arxiv_ids:
            return 0

        if dry_run:
            self.logger.info(f"DRY RUN: Would download {len(arxiv_ids)} PDFs")
            return len(arxiv_ids)

        # Run the PDF download script
        download_script = Path(__file__).parent / "02_download_pdfs.py"
        ids_file = self.data_dir / "new_ids.txt"

        with open(ids_file, "w") as f:
            for arxiv_id in arxiv_ids:
                f.write(f"{arxiv_id}\n")

        result = subprocess.run(
            [sys.executable, str(download_script), "--input", str(ids_file)],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            self.logger.error(f"PDF download failed: {result.stderr}")
            return 0

        self.logger.info(f"Downloaded PDFs for {len(arxiv_ids)} papers")
        return len(arxiv_ids)

    def extract_text(self, arxiv_ids: List[str], dry_run: bool = False) -> int:
        """
        Extract text from PDFs.

        Args:
            arxiv_ids: List of arXiv IDs to extract text from
            dry_run: If True, don't actually extract

        Returns:
            Number of papers with text extracted
        """
        if not arxiv_ids:
            return 0

        if dry_run:
            self.logger.info(f"DRY RUN: Would extract text from {len(arxiv_ids)} PDFs")
            return len(arxiv_ids)

        # Run the text extraction script
        extract_script = Path(__file__).parent / "03_extract_text.py"
        ids_file = self.data_dir / "new_ids.txt"

        result = subprocess.run(
            [sys.executable, str(extract_script), "--input", str(ids_file)],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            self.logger.error(f"Text extraction failed: {result.stderr}")
            return 0

        self.logger.info(f"Extracted text from {len(arxiv_ids)} papers")
        return len(arxiv_ids)

    def generate_embeddings(
        self,
        models: List[str],
        arxiv_ids: List[str],
        dry_run: bool = False,
    ) -> int:
        """
        Generate embeddings for new papers.

        Args:
            models: List of embedding models to use
            arxiv_ids: List of arXiv IDs to generate embeddings for
            dry_run: If True, don't actually generate embeddings

        Returns:
            Number of papers processed
        """
        if not arxiv_ids or not models:
            return 0

        if dry_run:
            self.logger.info(f"DRY RUN: Would generate embeddings for {len(arxiv_ids)} papers")
            return len(arxiv_ids)

        # Run the embedding enrichment script
        enrich_script = Path(__file__).parent / "08_enrich_embeddings.py"
        models_arg = " ".join(models)

        result = subprocess.run(
            [
                sys.executable,
                str(enrich_script),
                "--models",
                models_arg,
                "--paper-id", ",".join(arxiv_ids[:1]),  # Process one at a time for now
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            self.logger.error(f"Embedding generation failed: {result.stderr}")
            return 0

        self.logger.info(f"Generated embeddings for papers")
        return len(arxiv_ids)

    def update_citations(self, dry_run: bool = False) -> int:
        """
        Update citation graph for new papers.

        Args:
            dry_run: If True, don't actually update

        Returns:
            Number of papers processed
        """
        if dry_run:
            self.logger.info("DRY RUN: Would update citation graph")
            return 0

        # Run the citation building script
        citations_script = Path(__file__).parent / "07_build_citations.py"

        result = subprocess.run(
            [sys.executable, str(citations_script)],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            self.logger.error(f"Citation update failed: {result.stderr}")
            return 0

        self.logger.info(f"Updated citation graph")
        return 1

    def get_papers_without_embeddings(
        self,
        model: str = "nomic-embed-text-v2-moe",
    ) -> List[str]:
        """
        Get papers that don't have embeddings for a specific model.

        Args:
            model: Model to check

        Returns:
            List of arXiv IDs
        """
        property_map = {
            "nomic-embed-text-v2-moe": "title_embedding_nomic_v2",
            "mxbai-embed-large": "title_embedding_mxbai_large",
            "bge-m3": "title_embedding_bge_m3",
        }

        property_name = property_map.get(model)
        if not property_name:
            return []

        with self.driver.session() as session:
            result = session.run(f"""
                MATCH (p:Paper)
                WHERE p.{property_name} IS NULL
                RETURN p.arxiv_id AS arxiv_id
                ORDER BY p.submission_date DESC
            """)
            return [r["arxiv_id"] for r in result]

    def get_papers_without_text(self) -> List[str]:
        """
        Get papers that don't have full_text extracted.

        Returns:
            List of arXiv IDs
        """
        with self.driver.session() as session:
            result = session.run("""
                MATCH (p:Paper)
                WHERE p.full_text IS NULL
                RETURN p.arxiv_id AS arxiv_id
                ORDER BY p.submission_date DESC
            """)
            return [r["arxiv_id"] for r in result]

    def get_database_stats(self) -> Dict[str, Any]:
        """
        Get current database statistics.

        Returns:
            Dictionary with statistics
        """
        stats = {}

        with self.driver.session() as session:
            # Total papers
            result = session.run("MATCH (p:Paper) RETURN count(p) AS total")
            stats["total_papers"] = result.single()["total"]

            # Papers by date range
            result = session.run("""
                MATCH (p:Paper)
                WHERE p.submission_date IS NOT NULL
                RETURN min(p.submission_date) AS earliest,
                       max(p.submission_date) AS latest
            """)
            record = result.single()
            stats["earliest_date"] = record["earliest"] if record else None
            stats["latest_date"] = record["latest"] if record else None

            # Papers without full_text
            result = session.run("""
                MATCH (p:Paper)
                WHERE p.full_text IS NULL
                RETURN count(p) AS total
            """)
            stats["without_text"] = result.single()["total"]

            # Papers without embeddings
            for model, prop in [
                ("nomic", "title_embedding_nomic_v2"),
                ("mxbai", "title_embedding_mxbai_large"),
                ("bge", "title_embedding_bge_m3"),
            ]:
                result = session.run(f"""
                    MATCH (p:Paper)
                    WHERE p.{prop} IS NULL
                    RETURN count(p) AS total
                """)
                stats[f"without_{model}_embeddings"] = result.single()["total"]

        return stats


def print_stats(stats: Dict[str, Any]) -> None:
    """Print database statistics."""
    print("\n" + "=" * 60)
    print("DATABASE STATISTICS")
    print("=" * 60)
    print(f"Total papers: {stats.get('total_papers', 0)}")
    print(f"Earliest paper: {stats.get('earliest_date', 'N/A')}")
    print(f"Latest paper: {stats.get('latest_date', 'N/A')}")
    print(f"Papers without full_text: {stats.get('without_text', 0)}")
    print(f"Papers without nomic embeddings: {stats.get('without_nomic_embeddings', 0)}")
    print(f"Papers without mxbai embeddings: {stats.get('without_mxbai_embeddings', 0)}")
    print(f"Papers without bge embeddings: {stats.get('without_bge_embeddings', 0)}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Incremental updates for arXiv papers"
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to configuration file (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Number of days to look back (default: 7)",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=100,
        help="Maximum number of papers to fetch (default: 100)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["nomic-embed-text-v2-moe", "mxbai-embed-large", "bge-m3"],
        default=["nomic-embed-text-v2-moe"],
        help="Embedding models to use (default: nomic-embed-text-v2-moe)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip PDF download step",
    )
    parser.add_argument(
        "--skip-text",
        action="store_true",
        help="Skip text extraction step",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip embedding generation step",
    )
    parser.add_argument(
        "--skip-citations",
        action="store_true",
        help="Skip citation graph update",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force update even if no new papers found",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without actually doing it",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only show database statistics",
    )

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Setup logger
    logger = setup_logger(config)
    logger.info("Starting incremental update")
    logger.info(f"Days: {args.days}, Max results: {args.max_results}")
    logger.info(f"Dry run: {args.dry_run}, Force: {args.force}")

    # Get Neo4j credentials from centralized config
    from lib.config import get_neo4j_credentials
    neo4j_creds = get_neo4j_credentials(args.config)

    # Initialize updater
    updater = IncrementalUpdater(
        neo4j_uri=neo4j_creds["uri"],
        neo4j_username=neo4j_creds["username"],
        neo4j_password=neo4j_creds["password"],
        ollama_url="http://localhost:11434",
    )

    # Initialize job tracker
    job_tracker = JobTracker(str(config_path))

    job_id = None

    try:
        if args.stats_only:
            # Show statistics only
            stats = updater.get_database_stats()
            print_stats(stats)
            return

        # Step 1: Fetch new papers
        logger.info("Step 1: Fetching new papers from arXiv...")
        new_papers = updater.fetch_new_papers(
            days=args.days,
            max_results=args.max_results,
            dry_run=args.dry_run,
        )

        if not new_papers:
            logger.info("No new papers found")
            stats = updater.get_database_stats()
            print_stats(stats)
            return

        # Create job tracking record
        if not args.dry_run:
            categories = list(set(p.get("primary_category", "unknown") for p in new_papers))
            job_id = job_tracker.create_job(
                categories=categories,
                total_papers=len(new_papers),
                stage="fetching"
            )
            logger.info(f"Created job tracking: {job_id}")

        # Step 2: Save to file
        logger.info("Step 2: Saving new papers...")
        metadata_file = updater.save_new_papers(new_papers)
        if job_id:
            job_tracker.update_job_stage(job_id, "saving")

        # Step 3: Import to Neo4j
        logger.info("Step 3: Importing to Neo4j...")
        arxiv_ids = [p["arxiv_id"] for p in new_papers]
        imported = updater.import_to_neo4j(metadata_file)
        if job_id and imported > 0:
            job_tracker.update_job_stage(job_id, "importing", processed=imported)

        # Step 4: Download PDFs
        if not args.skip_download:
            logger.info("Step 4: Downloading PDFs...")
            if job_id:
                job_tracker.update_job_stage(job_id, "downloading")
            downloader_count = updater.download_pdfs(arxiv_ids, dry_run=args.dry_run)
            if job_id:
                job_tracker.increment_processed(job_id, downloader_count)

        # Step 5: Extract text
        if not args.skip_text:
            logger.info("Step 5: Extracting text from PDFs...")
            if job_id:
                job_tracker.update_job_stage(job_id, "extracting")
            extractor_count = updater.extract_text(arxiv_ids, dry_run=args.dry_run)
            if job_id:
                job_tracker.increment_processed(job_id, extractor_count)

        # Step 6: Generate embeddings
        if not args.skip_embeddings:
            logger.info("Step 6: Generating embeddings...")
            if job_id:
                job_tracker.update_job_stage(job_id, "embedding")
            embedder_count = updater.generate_embeddings(args.models, arxiv_ids, dry_run=args.dry_run)
            if job_id:
                job_tracker.increment_processed(job_id, embedder_count)

        # Step 7: Update citations
        if not args.skip_citations:
            logger.info("Step 7: Updating citation graph...")
            if job_id:
                job_tracker.update_job_stage(job_id, "citations")
            updater.update_citations(dry_run=args.dry_run)

        # Step 8: Update last fetch date
        if not args.dry_run:
            updater.set_last_fetch_date(datetime.now())

        # Final statistics
        logger.info("=" * 60)
        logger.info("INCREMENTAL UPDATE SUMMARY")
        logger.info("=" * 60)
        logger.info(f"New papers fetched: {len(new_papers)}")
        logger.info(f"Papers imported: {imported}")
        logger.info("")

        stats = updater.get_database_stats()
        print_stats(stats)

        # Mark job as completed
        if job_id and not args.dry_run:
            job_tracker.complete_job(job_id, processed_papers=imported)
            logger.info(f"Job {job_id} completed successfully")

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        if job_id and not args.dry_run:
            job_tracker.fail_job(job_id, str(e))
            logger.info(f"Job {job_id} marked as failed")
        raise
    finally:
        updater.close()
        job_tracker.close()
        logger.info("Incremental update completed")


if __name__ == "__main__":
    main()