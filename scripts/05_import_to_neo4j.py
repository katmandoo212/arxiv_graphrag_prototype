#!/usr/bin/env python3
"""
Import metadata and extracted text into Neo4j for the arXiv GraphRAG system.

This script reads paper metadata and extracted text files, then creates
nodes and relationships in the Neo4j graph database.
"""

import argparse
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml
import jsonlines
from neo4j import GraphDatabase
from tqdm import tqdm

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

    logger = logging.getLogger("arxiv_neo4j_importer")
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


def load_categories_config(
    categories_file: Path,
    logger: logging.Logger,
) -> Dict[ArxivCategory, Dict[str, str]]:
    """
    Load category definitions from configuration.

    Args:
        categories_file: Path to categories YAML file.
        logger: Logger instance.

    Returns:
        Dictionary mapping category codes to category info.
    """
    try:
        with open(categories_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        categories = config.get("arxiv_categories", {})
        logger.info(f"Loaded {len(categories)} category definitions")
        return categories
    except Exception as e:
        logger.error(f"Failed to load categories config: {e}")
        return {}


def load_extracted_text(
    text_path: Path,
) -> Optional[str]:
    """
    Load extracted text from file.

    Args:
        text_path: Path to extracted text file.

    Returns:
        Extracted text content or None if file doesn't exist.
    """
    if text_path.exists():
        try:
            with open(text_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            pass
    return None


def parse_journal_ref(journal_ref: Optional[str]) -> Optional[Dict[str, str]]:
    """
    Parse journal reference into structured data.

    Args:
        journal_ref: Journal reference string (e.g., "Phys. Rev. Lett. 123 (2024) 456")

    Returns:
        Dictionary with venue name, year, volume, issue, pages or None.
    """
    if not journal_ref:
        return None

    try:
        result = {"name": journal_ref}

        # Extract year (4 digits)
        year_match = re.search(r"\b(19|20)\d{2}\b", journal_ref)
        if year_match:
            result["year"] = int(year_match.group())

        # Extract volume (number after comma or space before year)
        volume_match = re.search(r"\b(\d+)\s*(?:\(|$)", journal_ref)
        if volume_match:
            result["volume"] = volume_match.group(1)

        # Extract pages (at end or after year)
        pages_match = re.search(r"(\d+[\-\u2013\u2014]\d+|\d+)$", journal_ref)
        if pages_match:
            result["pages"] = pages_match.group(1)

        return result

    except Exception:
        return None


class Neo4jImporter:
    """
    Handles importing arXiv data into Neo4j graph database.
    """

    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
        database: str,
        logger: logging.Logger,
    ):
        """
        Initialize the Neo4j connection.

        Args:
            uri: Neo4j connection URI.
            username: Neo4j username.
            password: Neo4j password.
            database: Database name.
            logger: Logger instance.
        """
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database
        self.logger = logger
        self.driver = None

        # Track created nodes for summary
        self.stats: Dict[str, int] = {
            "papers": 0,
            "authors": 0,
            "categories": 0,
            "venues": 0,
            "authored_by": 0,
            "belongs_to": 0,
            "published_in": 0,
        }

    def connect(self) -> bool:
        """
        Establish connection to Neo4j database.

        Returns:
            True if connection successful, False otherwise.
        """
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.username, self.password)
            )

            # Test connection
            with self.driver.session(database=self.database) as session:
                session.run("RETURN 1")

            self.logger.info(f"Connected to Neo4j at {self.uri}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to connect to Neo4j: {e}")
            return False

    def close(self) -> None:
        """Close the Neo4j connection."""
        if self.driver:
            self.driver.close()
            self.logger.info("Neo4j connection closed")

    def create_category_nodes(
        self, categories: Dict[ArxivCategory, Dict[str, str]]
    ) -> int:
        """
        Create Category nodes from configuration.

        Args:
            categories: Dictionary mapping category codes to category info.

        Returns:
            Number of categories created.
        """
        query = """
        MERGE (c:Category {code: $code})
        SET c.name = $name, c.description = $description
        """

        count = 0
        with self.driver.session(database=self.database) as session:
            for code, info in categories.items():
                session.run(
                    query,
                    code=code,
                    name=info.get("name", ""),
                    description=info.get("description", ""),
                )
                count += 1

        self.stats["categories"] = count
        self.logger.info(f"Created {count} category nodes")
        return count

    def get_author_id(self, name: str) -> str:
        """
        Get or create an author node and return its internal ID.

        Args:
            name: Author name.

        Returns:
            Author's arXiv ID-based identifier.
        """
        query = """
        MERGE (a:Author {name: $name})
        ON CREATE SET a.paper_count = 0
        RETURN a
        """

        with self.driver.session(database=self.database) as session:
            session.run(query, name=name)

        return name  # Use name as the ID for simplicity

    def create_paper_with_relationships(
        self,
        paper: PaperMetadata,
        extracted_text: Optional[str],
        existing_authors: Set[str],
    ) -> None:
        """
        Create a Paper node and its relationships.

        Args:
            paper: Paper metadata dictionary.
            extracted_text: Extracted text content or None.
            existing_authors: Set of author names already created.
        """
        arxiv_id = paper.get("arxiv_id", "")
        title = paper.get("title", "")
        abstract = paper.get("abstract", "")
        primary_category = paper.get("primary_category", "")
        all_categories = paper.get("all_categories", [])
        authors = paper.get("authors", [])
        journal_ref = paper.get("journal_ref")
        submission_date = paper.get("submission_date")
        update_date = paper.get("update_date")
        doi = paper.get("doi")
        comments = paper.get("comments")

        # Extract year and month from submission date
        year = None
        month = None
        if submission_date:
            try:
                dt = datetime.fromisoformat(
                    submission_date.replace("Z", "+00:00")
                )
                year = dt.year
                month = dt.month
            except Exception:
                pass

        with self.driver.session(database=self.database) as session:
            # Create Paper node
            paper_query = """
            MERGE (p:Paper {arxiv_id: $arxiv_id})
            SET p.title = $title,
                p.abstract = $abstract,
                p.submission_date = $submission_date,
                p.update_date = $update_date,
                p.doi = $doi,
                p.journal_ref = $journal_ref,
                p.comments = $comments,
                p.year = $year,
                p.month = $month,
                p.primary_category = $primary_category
            """

            session.run(
                paper_query,
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                submission_date=submission_date,
                update_date=update_date,
                doi=doi,
                journal_ref=journal_ref,
                comments=comments,
                year=year,
                month=month,
                primary_category=primary_category,
            )

            # Add extracted text if available
            if extracted_text:
                text_query = """
                MATCH (p:Paper {arxiv_id: $arxiv_id})
                SET p.full_text = $full_text
                """
                session.run(
                    text_query,
                    arxiv_id=arxiv_id,
                    full_text=extracted_text,
                )

            # Create or link authors
            for order, author_info in enumerate(authors):
                author_name = author_info.get("name", "")
                if not author_name:
                    continue

                # Create author node
                author_query = """
                MERGE (a:Author {name: $name})
                ON CREATE SET a.paper_count = 1
                ON MATCH SET a.paper_count = a.paper_count + 1
                """

                session.run(author_query, name=author_name)

                # Create relationship
                rel_query = """
                MATCH (p:Paper {arxiv_id: $arxiv_id})
                MATCH (a:Author {name: $name})
                MERGE (p)-[r:AUTHORED_BY]->(a)
                SET r.order = $order
                """

                session.run(
                    rel_query, arxiv_id=arxiv_id, name=author_name, order=order
                )
                existing_authors.add(author_name)

            # Create category relationships
            for category in all_categories:
                if category:
                    cat_query = """
                    MATCH (p:Paper {arxiv_id: $arxiv_id})
                    MATCH (c:Category {code: $category})
                    MERGE (p)-[r:BELONGS_TO]->(c)
                    SET r.is_primary = (p.primary_category = $category)
                    """
                    session.run(
                        cat_query,
                        arxiv_id=arxiv_id,
                        category=category,
                    )

            # Create venue relationship if journal reference exists
            if journal_ref:
                venue_info = parse_journal_ref(journal_ref)
                if venue_info:
                    venue_name = venue_info.get("name", journal_ref)

                    # Create venue node
                    venue_query = """
                    MERGE (v:Venue {name: $name})
                    SET v.type = 'journal'
                    """

                    session.run(venue_query, name=venue_name)

                    # Create relationship
                    venue_rel_query = """
                    MATCH (p:Paper {arxiv_id: $arxiv_id})
                    MATCH (v:Venue {name: $name})
                    MERGE (p)-[r:PUBLISHED_IN]->(v)
                    """

                    params = {"arxiv_id": arxiv_id, "name": venue_name}
                    if venue_info.get("year"):
                        venue_rel_query += " SET r.year = $year"
                        params["year"] = venue_info["year"]
                    if venue_info.get("volume"):
                        venue_rel_query += ", r.volume = $volume"
                        params["volume"] = venue_info["volume"]
                    if venue_info.get("pages"):
                        venue_rel_query += ", r.pages = $pages"
                        params["pages"] = venue_info["pages"]

                    session.run(venue_rel_query, **params)

        self.stats["papers"] += 1

    def get_import_stats(self) -> Dict[str, int]:
        """
        Get current import statistics from Neo4j.

        Returns:
            Dictionary with node and relationship counts.
        """
        stats: Dict[str, int] = {}

        with self.driver.session(database=self.database) as session:
            # Node counts
            for label in ["Paper", "Author", "Category", "Venue"]:
                result = session.run(
                    f"MATCH (n:{label}) RETURN count(n) as count"
                )
                stats[f"{label.lower()}_count"] = result.single()["count"]

            # Relationship counts
            for rel_type in ["AUTHORED_BY", "BELONGS_TO", "PUBLISHED_IN"]:
                result = session.run(
                    f"MATCH ()-[r:{rel_type}]->() RETURN count(r) as count"
                )
                stats[f"{rel_type.lower()}_count"] = result.single()["count"]

        return stats

    def import_papers_batch(
        self,
        papers: List[PaperMetadata],
        text_dir: Optional[Path],
        existing_authors: Set[str],
    ) -> None:
        """
        Import a batch of papers into Neo4j.

        Args:
            papers: List of paper metadata.
            text_dir: Directory containing extracted text files.
            existing_authors: Set of existing author names.
        """
        for paper in tqdm(papers, desc="Importing batch", leave=False):
            arxiv_id = paper.get("arxiv_id", "")
            category = paper.get("primary_category", "unknown")

            # Load extracted text if available
            extracted_text = None
            if text_dir:
                category_dir_name = category.replace(".", "_")
                text_path = text_dir / category_dir_name / f"{arxiv_id}.txt"
                extracted_text = load_extracted_text(text_path)

            self.create_paper_with_relationships(
                paper, extracted_text, existing_authors
            )


def main() -> None:
    """Main entry point for the data import script."""
    parser = argparse.ArgumentParser(
        description=(
            "Import metadata and extracted text into Neo4j for the arXiv GraphRAG system."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "settings.yaml",
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--categories-config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "categories.yaml",
        help="Path to categories YAML file.",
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
        "--text-dir",
        type=Path,
        default=(
            Path(__file__).parent.parent
            / "data"
            / "processed"
            / "extracted_text"
        ),
        help="Directory containing extracted text files.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size from config.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=(
            Path(__file__).parent.parent / "data" /
            "logs" / "import_to_neo4j.log"
        ),
        help="Path to log file.",
    )

    args = parser.parse_args()

    # Setup
    logger = setup_logging(args.log)
    start_time = datetime.now()

    logger.info(f"Starting Neo4j import at {start_time}")
    logger.info(f"Config file: {args.config}")
    logger.info(f"Categories config: {args.categories_config}")
    logger.info(f"Metadata file: {args.metadata}")
    logger.info(f"Text directory: {args.text_dir}")

    # Load configuration
    try:
        config = load_config(args.config)
        neo4j_config = config["neo4j"]
        import_config = config.get("import", {})
        batch_size = args.batch_size or import_config.get("batch_size", 100)

        uri = neo4j_config["uri"]
        username = neo4j_config["username"]
        password = neo4j_config["password"]
        database = neo4j_config.get("database", "neo4j")

        logger.info(
            f"Neo4j config: uri={uri}, user={username}, database={database}"
        )
        logger.info(f"Import config: batch_size={batch_size}")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return

    # Load data
    papers = load_metadata(args.metadata, logger)
    if not papers:
        logger.error("No papers to import. Exiting.")
        return

    categories = load_categories_config(args.categories_config, logger)
    if not categories:
        logger.warning("No category definitions found.")

    # Check text directory
    text_dir = args.text_dir
    if text_dir and not text_dir.exists():
        logger.warning(f"Text directory not found: {text_dir}")
        text_dir = None

    # Initialize importer
    importer = Neo4jImporter(
        uri=uri,
        username=username,
        password=password,
        database=database,
        logger=logger,
    )

    # Connect to Neo4j
    if not importer.connect():
        return

    try:
        # Create category nodes
        if categories:
            importer.create_category_nodes(categories)

        # Track existing authors
        existing_authors: Set[str] = set()

        # Import papers in batches
        total_papers = len(papers)
        batches = [
            papers[i:i + batch_size]
            for i in range(0, total_papers, batch_size)
        ]

        with tqdm(batches, desc="Importing papers") as pbar:
            for batch in pbar:
                pbar.set_postfix({"papers": importer.stats["papers"]})
                importer.import_papers_batch(batch, text_dir, existing_authors)

        # Get final statistics
        final_stats = importer.get_import_stats()

        # Generate summary report
        elapsed = datetime.now() - start_time

        logger.info("")
        logger.info("=" * 60)
        logger.info("IMPORT SUMMARY REPORT")
        logger.info("=" * 60)
        logger.info(f"Total execution time: {elapsed}")
        logger.info(f"Total papers processed: {importer.stats['papers']}")
        logger.info("")
        logger.info("Nodes created:")
        logger.info(f"  Papers: {final_stats['paper_count']}")
        logger.info(f"  Authors: {final_stats['author_count']}")
        logger.info(f"  Categories: {final_stats['category_count']}")
        logger.info(f"  Venues: {final_stats['venue_count']}")
        logger.info("")
        logger.info("Relationships created:")
        logger.info(f"  AUTHORED_BY: {final_stats['authored_by_count']}")
        logger.info(f"  BELONGS_TO: {final_stats['belongs_to_count']}")
        logger.info(f"  PUBLISHED_IN: {final_stats['published_in_count']}")
        logger.info("=" * 60)

        logger.info("Import complete!")

    finally:
        importer.close()


if __name__ == "__main__":
    main()
