#!/usr/bin/env python3
"""
Script 07a: Chunk papers using configurable strategies for GraphRAG.

This script chunks paper full_text using configurable strategies based on
category settings. Chunks are stored as Chunk nodes in Neo4j with HAS_CHUNK
relationships to Paper nodes.

Usage:
    python scripts/07a_chunk_papers.py
    python scripts/07a_chunk_papers.py --paper-id 2301.12345v1
    python scripts/07a_chunk_papers.py --limit 50 --strategy semantic
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from neo4j import GraphDatabase
from tqdm import tqdm

# Add parent directory to path for importing chunking_strategies
sys.path.insert(0, str(Path(__file__).parent))
from chunking_strategies import ChunkingRegistry, Document, Chunk


def setup_logger(log_dir: Path) -> logging.Logger:
    """Set up logging configuration."""
    log_file = log_dir / "07a_chunk_papers.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("chunk_papers")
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


def load_config(config_file: Path, logger: logging.Logger) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from {config_file}")
        return config
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return {}


class PaperChunker:
    """Chunks papers and stores them in Neo4j."""

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_username: str,
        neo4j_password: str,
        database: str,
        logger: logging.Logger,
        chunking_config: Dict[str, Any],
    ):
        """
        Initialize the paper chunker.

        Args:
            neo4j_uri: Neo4j connection URI
            neo4j_username: Neo4j username
            neo4j_password: Neo4j password
            database: Database name
            logger: Logger instance
            chunking_config: Chunking configuration from settings.yaml
        """
        self.uri = neo4j_uri
        self.username = neo4j_username
        self.password = neo4j_password
        self.database = database
        self.logger = logger
        self.chunking_config = chunking_config
        self.driver = None

        # Statistics
        self.stats: Dict[str, int] = {
            "papers_processed": 0,
            "chunks_created": 0,
            "failed": 0,
            "by_strategy": {},
        }

    def connect(self) -> bool:
        """Establish connection to Neo4j database."""
        try:
            self.driver = GraphDatabase.driver(
                self.uri, auth=(self.username, self.password)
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

    def setup_schema(self) -> None:
        """Set up schema for Chunk nodes and relationships."""
        self.logger.info("Setting up chunk schema...")

        with self.driver.session(database=self.database) as session:
            # Create unique constraint for chunk_id
            try:
                session.run("""
                    CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
                    FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE
                """)
                self.logger.info("Created/verified chunk_id_unique constraint")
            except Exception as e:
                self.logger.warning(f"Could not create chunk constraint: {e}")

            # Create indexes
            try:
                session.run("""
                    CREATE INDEX chunk_paper_id_index IF NOT EXISTS
                    FOR (c:Chunk) ON (c.paper_id)
                """)
                self.logger.info("Created/verified chunk_paper_id_index")
            except Exception as e:
                self.logger.warning(f"Could not create chunk index: {e}")

    def get_strategy_for_category(
        self, category: Optional[str]
    ) -> tuple[str, Dict[str, Any]]:
        """
        Get the chunking strategy and parameters for a given category.

        Args:
            category: arXiv category code (e.g., "cs.AI")

        Returns:
            Tuple of (strategy_name, strategy_parameters)
        """
        default_strategy = self.chunking_config.get("default_strategy", "paragraph")
        strategy_per_category = self.chunking_config.get("strategy_per_category", {})
        strategies_config = self.chunking_config.get("strategies", {})

        # Get strategy for category
        if category and category in strategy_per_category:
            strategy_name = strategy_per_category[category]
        else:
            strategy_name = default_strategy

        # Get parameters for strategy
        strategy_params = strategies_config.get(strategy_name, {})

        return strategy_name, strategy_params

    def get_papers(
        self, paper_id: Optional[str] = None, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get papers from Neo4j that have full_text.

        Args:
            paper_id: Optional paper ID to get a single paper
            limit: Optional limit on number of papers

        Returns:
            List of paper dictionaries
        """
        if paper_id:
            query = """
                MATCH (p:Paper {arxiv_id: $arxiv_id})
                WHERE p.full_text IS NOT NULL
                RETURN p.arxiv_id AS arxiv_id,
                       p.title AS title,
                       p.full_text AS full_text,
                       p.primary_category AS primary_category
            """
            params = {"arxiv_id": paper_id}
        else:
            query = """
                MATCH (p:Paper)
                WHERE p.full_text IS NOT NULL
                RETURN p.arxiv_id AS arxiv_id,
                       p.title AS title,
                       p.full_text AS full_text,
                       p.primary_category AS primary_category
                ORDER BY p.arxiv_id
            """
            if limit:
                query += f" LIMIT {limit}"
            params = {}

        with self.driver.session(database=self.database) as session:
            result = session.run(query, params)
            return [dict(record) for record in result]

    def chunk_paper(
        self, paper: Dict[str, Any], override_strategy: Optional[str] = None
    ) -> List[Chunk]:
        """
        Chunk a single paper using the configured strategy.

        Args:
            paper: Paper dictionary with arxiv_id, full_text, primary_category
            override_strategy: Optional strategy override

        Returns:
            List of Chunk objects
        """
        arxiv_id = paper["arxiv_id"]
        full_text = paper.get("full_text", "")
        category = paper.get("primary_category")

        if not full_text or not full_text.strip():
            self.logger.warning(f"Paper {arxiv_id} has no full_text, skipping")
            return []

        # Determine strategy
        if override_strategy:
            strategy_name = override_strategy
            strategy_params = {}
        else:
            strategy_name, strategy_params = self.get_strategy_for_category(category)

        self.logger.debug(
            f"Chunking {arxiv_id} with strategy: {strategy_name} "
            f"(category: {category})"
        )

        try:
            # Get chunker from registry
            chunker = ChunkingRegistry.get(strategy_name)

            # Create document and chunk
            doc = Document(content=full_text, metadata={"arxiv_id": arxiv_id})
            chunks = chunker.chunk(doc, **strategy_params)

            # Update metadata
            for chunk in chunks:
                chunk.metadata["paper_arxiv_id"] = arxiv_id
                chunk.metadata["paper_category"] = category
                if not chunk.parent_strategy:
                    chunk.parent_strategy = strategy_name

            self.logger.info(f"Created {len(chunks)} chunks for {arxiv_id}")

            # Update stats
            if strategy_name not in self.stats["by_strategy"]:
                self.stats["by_strategy"][strategy_name] = 0
            self.stats["by_strategy"][strategy_name] += len(chunks)

            return chunks

        except Exception as e:
            self.logger.error(f"Failed to chunk {arxiv_id}: {e}")
            return []

    def store_chunks(self, arxiv_id: str, chunks: List[Chunk]) -> int:
        """
        Store chunks for a paper in Neo4j.

        Args:
            arxiv_id: arXiv ID of the paper
            chunks: List of Chunk objects

        Returns:
            Number of chunks stored
        """
        if not chunks:
            return 0

        stored = 0
        with self.driver.session(database=self.database) as session:
            for chunk in chunks:
                chunk_id = f"{arxiv_id}:chunk_{chunk.index}"

                # Serialize metadata to JSON
                metadata_json = json.dumps(chunk.metadata)

                # Create chunk node
                chunk_query = """
                MERGE (c:Chunk {chunk_id: $chunk_id})
                SET c.content = $content,
                    c.index = $index,
                    c.paper_id = $paper_id,
                    c.parent_strategy = $strategy,
                    c.metadata = $metadata,
                    c.created_at = datetime()
                """
                session.run(
                    chunk_query,
                    chunk_id=chunk_id,
                    content=chunk.content,
                    index=chunk.index,
                    paper_id=arxiv_id,
                    strategy=chunk.parent_strategy,
                    metadata=metadata_json,
                )

                # Create relationship to paper
                rel_query = """
                MATCH (p:Paper {arxiv_id: $paper_id})
                MATCH (c:Chunk {chunk_id: $chunk_id})
                MERGE (p)-[r:HAS_CHUNK]->(c)
                SET r.order = $index
                """
                session.run(
                    rel_query, paper_id=arxiv_id, chunk_id=chunk_id, index=chunk.index
                )

                stored += 1

            # Create NEXT relationships between consecutive chunks
            for i in range(len(chunks) - 1):
                chunk_id_1 = f"{arxiv_id}:chunk_{chunks[i].index}"
                chunk_id_2 = f"{arxiv_id}:chunk_{chunks[i + 1].index}"

                next_query = """
                MATCH (c1:Chunk {chunk_id: $chunk_id_1})
                MATCH (c2:Chunk {chunk_id: $chunk_id_2})
                MERGE (c1)-[:NEXT]->(c2)
                """
                session.run(next_query, chunk_id_1=chunk_id_1, chunk_id_2=chunk_id_2)

        return stored

    def process_papers(
        self,
        paper_id: Optional[str] = None,
        limit: Optional[int] = None,
        override_strategy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process papers and create chunks.

        Args:
            paper_id: Optional paper ID to process a single paper
            limit: Optional limit on number of papers to process
            override_strategy: Optional strategy override for all papers

        Returns:
            Summary dictionary with processing statistics
        """
        # Get papers to process
        papers = self.get_papers(paper_id, limit)
        self.logger.info(f"Processing {len(papers)} papers")

        for paper in tqdm(papers, desc="Chunking papers", unit="paper"):
            arxiv_id = paper["arxiv_id"]

            try:
                # Chunk the paper
                chunks = self.chunk_paper(paper, override_strategy)

                if chunks:
                    # Store chunks
                    stored = self.store_chunks(arxiv_id, chunks)
                    self.stats["chunks_created"] += stored
                    self.stats["papers_processed"] += 1
                else:
                    self.stats["failed"] += 1

            except Exception as e:
                self.logger.error(f"Failed to process {arxiv_id}: {e}")
                self.stats["failed"] += 1

        return self.stats

    def get_chunk_stats(self) -> Dict[str, Any]:
        """Get statistics on chunks in the database."""
        stats = {
            "total_chunks": 0,
            "papers_with_chunks": 0,
            "avg_chunks_per_paper": 0,
            "by_strategy": {},
            "chunk_size_distribution": {"small": 0, "medium": 0, "large": 0},
        }

        with self.driver.session(database=self.database) as session:
            # Total chunks
            result = session.run("MATCH (c:Chunk) RETURN count(c) AS total")
            stats["total_chunks"] = result.single()["total"]

            # Papers with chunks
            result = session.run("""
                MATCH (p:Paper)-[:HAS_CHUNK]->(c:Chunk)
                RETURN count(DISTINCT p) AS total
            """)
            stats["papers_with_chunks"] = result.single()["total"]

            # Average chunks per paper
            if stats["papers_with_chunks"] > 0:
                stats["avg_chunks_per_paper"] = round(
                    stats["total_chunks"] / stats["papers_with_chunks"], 2
                )

            # By strategy
            result = session.run("""
                MATCH (c:Chunk)
                RETURN c.parent_strategy AS strategy, count(c) AS count
                ORDER BY count DESC
            """)
            for record in result:
                stats["by_strategy"][record["strategy"]] = record["count"]

            # Chunk size distribution
            result = session.run("""
                MATCH (c:Chunk)
                WITH c, size(c.content) AS length
                RETURN
                    sum(CASE WHEN length < 500 THEN 1 ELSE 0 END) AS small,
                    sum(CASE WHEN length >= 500 AND length < 2000 THEN 1 ELSE 0 END) AS medium,
                    sum(CASE WHEN length >= 2000 THEN 1 ELSE 0 END) AS large
            """)
            record = result.single()
            if record:
                stats["chunk_size_distribution"]["small"] = record["small"]
                stats["chunk_size_distribution"]["medium"] = record["medium"]
                stats["chunk_size_distribution"]["large"] = record["large"]

        return stats


def main():
    """Main entry point for the chunking pipeline."""
    parser = argparse.ArgumentParser(
        description="Chunk papers using configurable strategies"
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to configuration file (default: config/settings.yaml)",
    )
    parser.add_argument(
        "--paper-id",
        help="Process a specific paper by arXiv ID (e.g., 2301.12345v1)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of papers to process",
    )
    parser.add_argument(
        "--strategy",
        choices=ChunkingRegistry.list_strategies(),
        help="Override strategy for all papers",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Only show chunk statistics, don't process new papers",
    )

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Setup logger
    log_dir = Path(config.get("log_dir", "data/logs"))
    logger = setup_logger(log_dir)
    logger.info("Starting paper chunking")
    logger.info(f"Config file: {config_path}")

    # Check if chunking is enabled
    chunking_config = config.get("chunking", {})
    if not chunking_config.get("enabled", True):
        logger.info("Chunking is disabled in configuration")
        return

    logger.info(
        f"Default strategy: {chunking_config.get('default_strategy', 'paragraph')}"
    )
    logger.info(
        f"Strategies available: {', '.join(ChunkingRegistry.list_strategies())}"
    )

    # Get Neo4j credentials from centralized config
    from lib.config import get_neo4j_credentials
    neo4j_creds = get_neo4j_credentials(args.config)

    # Initialize chunker
    chunker = PaperChunker(
        neo4j_uri=neo4j_creds["uri"],
        neo4j_username=neo4j_creds["username"],
        neo4j_password=neo4j_creds["password"],
        database=neo4j_creds.get("database", "neo4j"),
        logger=logger,
        chunking_config=chunking_config,
    )

    try:
        if not chunker.connect():
            return

        # Set up schema
        chunker.setup_schema()

        if args.stats_only:
            # Show statistics only
            stats = chunker.get_chunk_stats()
            logger.info("=" * 60)
            logger.info("CHUNK STATISTICS")
            logger.info("=" * 60)
            logger.info(f"Total chunks: {stats['total_chunks']}")
            logger.info(f"Papers with chunks: {stats['papers_with_chunks']}")
            logger.info(
                f"Average chunks per paper: {stats['avg_chunks_per_paper']}"
            )
            logger.info("")
            logger.info("By strategy:")
            for strategy, count in stats["by_strategy"].items():
                logger.info(f"  {strategy}: {count}")
            logger.info("")
            logger.info("Chunk size distribution:")
            logger.info(f"  Small (< 500 chars): {stats['chunk_size_distribution']['small']}")
            logger.info(
                f"  Medium (500-2000 chars): {stats['chunk_size_distribution']['medium']}"
            )
            logger.info(
                f"  Large (> 2000 chars): {stats['chunk_size_distribution']['large']}"
            )
        else:
            # Process papers
            summary = chunker.process_papers(
                paper_id=args.paper_id,
                limit=args.limit,
                override_strategy=args.strategy,
            )

            # Print summary
            logger.info("=" * 60)
            logger.info("CHUNKING SUMMARY")
            logger.info("=" * 60)
            logger.info(f"Papers processed: {summary['papers_processed']}")
            logger.info(f"Failed: {summary['failed']}")
            logger.info(f"Total chunks created: {summary['chunks_created']}")
            logger.info("")
            logger.info("Chunks by strategy:")
            for strategy, count in summary["by_strategy"].items():
                logger.info(f"  {strategy}: {count}")
            logger.info("")

            # Show final statistics
            stats = chunker.get_chunk_stats()
            logger.info("=" * 60)
            logger.info("FINAL CHUNK STATISTICS")
            logger.info("=" * 60)
            logger.info(f"Total chunks in database: {stats['total_chunks']}")
            logger.info(f"Papers with chunks: {stats['papers_with_chunks']}")

    finally:
        chunker.close()
        logger.info("Paper chunking completed")


if __name__ == "__main__":
    main()