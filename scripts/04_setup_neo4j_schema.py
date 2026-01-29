#!/usr/bin/env python3
"""
Set up the Neo4j graph schema for the arXiv GraphRAG system.

This script creates node types, constraints, indexes, and relationships
for the research paper knowledge graph.
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import yaml
from neo4j import GraphDatabase

# Schema definition
SCHEMA_QUERIES = {
    # Drop existing schema (for clean setup)
    "drop_constraints": [
        "DROP CONSTRAINT paper_arxiv_id_unique IF EXISTS",
        "DROP CONSTRAINT author_name_unique IF EXISTS",
        "DROP CONSTRAINT category_code_unique IF EXISTS",
        "DROP CONSTRAINT venue_name_unique IF EXISTS",
        "DROP CONSTRAINT entity_id_unique IF EXISTS",
        "DROP CONSTRAINT chunk_id_unique IF EXISTS",
    ],

    "drop_indexes": [
        "DROP INDEX paper_title_fulltext IF EXISTS",
        "DROP INDEX paper_abstract_fulltext IF EXISTS",
        "DROP INDEX author_name_fulltext IF EXISTS",
        "DROP INDEX venue_name_fulltext IF EXISTS",
        "DROP INDEX paper_primary_category IF EXISTS",
        "DROP INDEX paper_year IF EXISTS",
        "DROP INDEX paper_submission_date IF EXISTS",
        "DROP INDEX entity_type_index IF EXISTS",
        "DROP INDEX chunk_paper_id_index IF EXISTS",
        "DROP INDEX paper_title_nomic_v2_index IF EXISTS",
        "DROP INDEX paper_abstract_nomic_v2_index IF EXISTS",
        "DROP INDEX paper_title_mxbai_large_index IF EXISTS",
        "DROP INDEX paper_abstract_mxbai_large_index IF EXISTS",
        "DROP INDEX paper_title_bge_m3_index IF EXISTS",
        "DROP INDEX paper_abstract_bge_m3_index IF EXISTS",
    ],

    "drop_nodes": [
        "MATCH (j:Job) DETACH DELETE j",
        "MATCH (p:Paper) DETACH DELETE p",
        "MATCH (a:Author) DETACH DELETE a",
        "MATCH (c:Category) DETACH DELETE c",
        "MATCH (v:Venue) DETACH DELETE v",
        "MATCH (e:Entity) DETACH DELETE e",
        "MATCH (ch:Chunk) DETACH DELETE ch",
    ],

    # Create unique constraints
    "create_constraints": [
        # Paper constraints
        "CREATE CONSTRAINT paper_arxiv_id_unique "
        "FOR (p:Paper) REQUIRE p.arxiv_id IS UNIQUE",

        # Author constraints
        "CREATE CONSTRAINT author_name_unique "
        "FOR (a:Author) REQUIRE a.name IS UNIQUE",

        # Category constraints
        "CREATE CONSTRAINT category_code_unique "
        "FOR (c:Category) REQUIRE c.code IS UNIQUE",

        # Venue constraints
        "CREATE CONSTRAINT venue_name_unique "
        "FOR (v:Venue) REQUIRE v.name IS UNIQUE",
    ],

    # Create standard indexes
    "create_indexes": [
        # Paper indexes
        "CREATE INDEX paper_primary_category "
        "FOR (p:Paper) ON (p.primary_category)",

        "CREATE INDEX paper_year "
        "FOR (p:Paper) ON (p.year)",

        "CREATE INDEX paper_submission_date "
        "FOR (p:Paper) ON (p.submission_date)",
    ],

    # Create fulltext search indexes
    # NOTE: Fulltext indexes require Java 17 or 21.
    "create_fulltext_indexes": [
        # Paper title fulltext
        "CREATE FULLTEXT INDEX paper_title_fulltext "
        "FOR (p:Paper) ON EACH [p.title]",

        # Paper abstract fulltext
        "CREATE FULLTEXT INDEX paper_abstract_fulltext "
        "FOR (p:Paper) ON EACH [p.abstract]",

        # Author name fulltext
        "CREATE FULLTEXT INDEX author_name_fulltext "
        "FOR (a:Author) ON EACH [a.name]",

        # Venue name fulltext
        "CREATE FULLTEXT INDEX venue_name_fulltext "
        "FOR (v:Venue) ON EACH [v.name]",
    ],
}

# Node type documentation
NODE_TYPES = """
=== Neo4j Graph Schema - Node Types ===

1. Paper (Research paper)
   Properties:
     - arxiv_id: string (unique) - arXiv identifier
     - title: string - Paper title
     - abstract: string - Paper abstract
     - submission_date: date - Original submission date
     - update_date: date - Last update date
     - doi: string - Digital Object Identifier
     - journal_ref: string - Journal reference
     - comments: string - Author comments
     - year: integer - Publication year
     - month: integer - Publication month
     - primary_category: string - Primary arXiv category
     - pdf_path: string - Path to PDF file
     - text_path: string - Path to extracted text

2. Author (Paper author)
   Properties:
     - name: string (unique) - Author name
     - paper_count: integer - Number of papers by this author

3. Category (arXiv category)
   Properties:
     - code: string (unique) - Category code (e.g., "cs.AI")
     - name: string - Human-readable name
     - description: string - Category description

4. Venue (Journal/Conference)
   Properties:
     - name: string (unique) - Venue name
     - type: string - "journal" or "conference"

5. Entity (Named entity)
   Properties:
     - entity_id: string (unique, composite: "{type}:{name}")
     - name: string - Entity name
     - type: string - Entity type (methods, datasets, metrics, concepts, tools)

6. Chunk (Paper text chunk)
   Properties:
     - chunk_id: string (unique, composite: "{arxiv_id}:chunk_{index}")
     - content: string - Chunk text content
     - index: integer - Chunk index within paper
     - paper_id: string - Parent paper arxiv_id
     - parent_strategy: string - Chunking strategy used
     - metadata: map - Additional chunk metadata
     - created_at: datetime - Chunk creation timestamp

7. Job (Pipeline job for tracking data processing)
   Properties:
     - job_id: string (unique) - Unique job identifier
     - status: string - Job status (running, completed, failed)
     - stage: string - Current pipeline stage
     - categories: list - List of arXiv categories being processed
     - total_papers: integer - Total number of papers to process
     - processed: integer - Number of papers processed
     - started_at: datetime - Job start timestamp
     - completed_at: datetime - Job completion timestamp
     - duration: float - Job duration in seconds
     - error_message: string - Error message if job failed
"""

# Relationship type documentation
RELATIONSHIP_TYPES = """
=== Neo4j Graph Schema - Relationship Types ===

1. :AUTHORED_BY (Paper) -> (Author)
   Properties:
     - order: integer - Position in author list
   Description: Paper written by author

2. :BELONGS_TO (Paper) -> (Category)
   Properties:
     - is_primary: boolean - True if this is the primary category
   Description: Paper belongs to arXiv category

3. :PUBLISHED_IN (Paper) -> (Venue)
   Properties:
     - year: integer - Publication year
     - volume: string - Volume number
     - issue: string - Issue number
     - pages: string - Page range
   Description: Paper published in venue

4. :CITES (Paper) -> (Paper)
   Properties: None
   Description: Paper cites another paper (populated in Phase 2)

5. :SIMILAR_TO (Paper) -> (Paper)
   Properties:
     - similarity_score: float - Similarity based on category overlap
   Description: Papers with similar categories

6. :MENTIONS (Paper) -> (Entity)
   Properties: None
   Description: Paper mentions a named entity

7. :HAS_CHUNK (Paper) -> (Chunk)
   Properties:
     - order: integer - Chunk order within paper
   Description: Paper has text chunk

8. :NEXT (Chunk) -> (Chunk)
   Properties: None
   Description: Sequential chunk order for navigation

9. :IN_JOB (Paper) -> (Job)
   Properties: None
   Description: Paper is being processed by a job
"""


def setup_logging(log_file: Path) -> logging.Logger:
    """
    Configure logging to both file and console.

    Args:
        log_file: Path to the log file.

    Returns:
        Configured logger instance.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("arxiv_neo4j_schema")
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


class Neo4jSchemaManager:
    """
    Manages Neo4j graph schema setup and operations.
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
            uri: Neo4j connection URI (e.g., "bolt://localhost:7687")
            username: Neo4j username
            password: Neo4j password
            database: Database name
            logger: Logger instance
        """
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database
        self.logger = logger
        self.driver = None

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
            self.logger.error(
                "Please ensure Neo4j is running and credentials are correct."
            )
            return False

    def close(self) -> None:
        """Close the Neo4j connection."""
        if self.driver:
            self.driver.close()
            self.logger.info("Neo4j connection closed")

    def execute_query(self, query: str) -> bool:
        """
        Execute a single Cypher query.

        Args:
            query: Cypher query to execute.

        Returns:
            True if successful, False otherwise.
        """
        try:
            with self.driver.session(database=self.database) as session:
                session.run(query)
            return True
        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            self.logger.debug(f"Query: {query}")
            return False

    def execute_queries(self, queries: list[str], description: str) -> int:
        """
        Execute multiple queries and count successes.

        Args:
            queries: List of Cypher queries to execute.
            description: Description of operation for logging.

        Returns:
            Number of successfully executed queries.
        """
        self.logger.info(f"Executing: {description}")
        success_count = 0

        for i, query in enumerate(queries):
            if self.execute_query(query):
                success_count += 1
            else:
                self.logger.warning(f"Query {i + 1} failed")

        self.logger.info(
            f"Completed {success_count}/{
                len(queries)} queries for {description}"
        )
        return success_count

    def drop_existing_schema(self) -> None:
        """Drop existing schema nodes, constraints, and indexes."""
        self.logger.info("Dropping existing schema...")

        # Drop nodes first (constraints depend on them)
        self.execute_queries(SCHEMA_QUERIES["drop_nodes"], "nodes")

        # Drop constraints
        self.execute_queries(SCHEMA_QUERIES["drop_constraints"], "constraints")

        # Drop indexes
        self.execute_queries(SCHEMA_QUERIES["drop_indexes"], "indexes")

    def create_constraints(self) -> None:
        """Create unique constraints for node properties."""
        self.execute_queries(
            SCHEMA_QUERIES["create_constraints"],
            "unique constraints"
        )

    def create_indexes(self) -> None:
        """Create standard and fulltext indexes."""
        self.execute_queries(
            SCHEMA_QUERIES["create_indexes"],
            "standard indexes"
        )

        # Create fulltext indexes
        self.execute_queries(
            SCHEMA_QUERIES["create_fulltext_indexes"],
            "fulltext indexes"
        )

    def verify_schema(self) -> Dict[str, Any]:
        """
        Verify the schema was created correctly.

        Returns:
            Dictionary with schema verification results.
        """
        results: Dict[str, Any] = {}

        # Check constraints
        with self.driver.session(database=self.database) as session:
            constraint_result = session.run("SHOW CONSTRAINTS")
            results["constraints"] = [
                record["name"] for record in constraint_result
            ]

        # Check indexes
        with self.driver.session(database=self.database) as session:
            index_result = session.run("SHOW INDEXES")
            results["indexes"] = [record["name"] for record in index_result]

        # Check node counts
        with self.driver.session(database=self.database) as session:
            results["node_counts"] = {}
            for label in ["Paper", "Author", "Category", "Venue", "Entity", "Chunk"]:
                count_result = session.run(
                    f"MATCH (n:{label}) RETURN count(n) as count"
                )
                count = count_result.single()["count"]
                results["node_counts"][label] = count

        return results

    def setup_full_schema(self, clean: bool = True) -> bool:
        """
        Set up the complete graph schema.

        Args:
            clean: If True, drop existing schema first.

        Returns:
            True if setup successful, False otherwise.
        """
        if clean:
            self.drop_existing_schema()

        self.create_constraints()
        self.create_indexes()

        return True


def print_schema_documentation(logger: logging.Logger) -> None:
    """Print schema documentation to console."""
    logger.info("")
    logger.info("=" * 60)
    logger.info("Neo4j Graph Schema Documentation")
    logger.info("=" * 60)
    logger.info(NODE_TYPES)
    logger.info(RELATIONSHIP_TYPES)
    logger.info("=" * 60)
    logger.info("")


def main() -> None:
    """Main entry point for the schema setup script."""
    parser = argparse.ArgumentParser(
        description=(
            "Set up the Neo4j graph schema for the arXiv GraphRAG system."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parent.parent / "config" / "settings.yaml",
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=(
            Path(__file__).parent.parent / "data" /
            "logs" / "setup_neo4j_schema.log"
        ),
        help="Path to log file.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Don't drop existing schema before setup.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing schema without making changes.",
    )

    args = parser.parse_args()

    # Setup
    logger = setup_logging(args.log)
    start_time = datetime.now()

    logger.info(f"Starting Neo4j schema setup at {start_time}")
    logger.info(f"Config file: {args.config}")

    # Print schema documentation
    print_schema_documentation(logger)

    # Load configuration
    try:
        config = load_config(args.config)
        neo4j_config = config["neo4j"]
        uri = neo4j_config["uri"]
        username = neo4j_config["username"]
        password = neo4j_config["password"]
        database = neo4j_config.get("database", "neo4j")
        logger.info(
            f"Neo4j config: uri={uri}, user={username}, database={database}"
        )
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return

    # Initialize schema manager
    schema_manager = Neo4jSchemaManager(
        uri=uri,
        username=username,
        password=password,
        database=database,
        logger=logger,
    )

    # Connect to Neo4j
    if not schema_manager.connect():
        return

    try:
        if args.verify_only:
            # Verify existing schema
            logger.info("Verifying existing schema...")
            results = schema_manager.verify_schema()

            logger.info("=" * 60)
            logger.info("SCHEMA VERIFICATION RESULTS")
            logger.info("=" * 60)
            logger.info(f"Constraints ({len(results['constraints'])}):")
            for constraint in results["constraints"]:
                logger.info(f"  - {constraint}")

            logger.info(f"Indexes ({len(results['indexes'])}):")
            for index in results["indexes"]:
                logger.info(f"  - {index}")

            logger.info("Node counts:")
            for label, count in results["node_counts"].items():
                logger.info(f"  {label}: {count}")
            logger.info("=" * 60)
        else:
            # Setup full schema
            clean = not args.no_clean
            if clean:
                logger.info("Clean mode: Will drop existing schema")
            else:
                logger.info("Append mode: Will not drop existing schema")

            success = schema_manager.setup_full_schema(clean=clean)

            if success:
                # Verify the setup
                results = schema_manager.verify_schema()

                logger.info("")
                logger.info("=" * 60)
                logger.info("SCHEMA SETUP VERIFICATION")
                logger.info("=" * 60)
                logger.info(
                    f"Created {len(results['constraints'])} constraints"
                )
                logger.info(f"Created {len(results['indexes'])} indexes")
                logger.info("")

                # Verify expected constraints
                expected_constraints = {
                    "paper_arxiv_id_unique",
                    "author_name_unique",
                    "category_code_unique",
                    "venue_name_unique",
                }

                actual_constraints = set(results["constraints"])
                missing = expected_constraints - actual_constraints

                if missing:
                    logger.warning(f"Missing constraints: {missing}")
                else:
                    logger.info(
                        "All expected constraints created successfully"
                    )

                logger.info("=" * 60)

        elapsed = datetime.now() - start_time
        logger.info(f"Setup completed in {elapsed}")

    finally:
        schema_manager.close()

    logger.info("Schema setup complete!")


if __name__ == "__main__":
    main()
